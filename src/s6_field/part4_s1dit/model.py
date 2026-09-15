"""Diffusion Transformer over flattened FC brain tokens (GenBrain-inspired).

Tokenization: the Fisher-z FC upper triangle (4950 edges for Schaefer-100) is
split into contiguous 1D patches; each patch is linearly embedded to a token.
A plain DiT denoiser (Peebles & Xie 2023 style, adaLN-Zero blocks) predicts
the clean vector x0 from the noised token sequence.

Conditioning (GenBrain-style attribute embeddings, summed into one cond vec):
  - timestep embedding (sinusoidal -> MLP),
  - SC structural embedding: own small encoder over the normalized SC upper
    triangle (v1's checkpoints/s1/encoder.pt is not synced to the training
    host, so part4 trains its own jointly with the DiT),
  - subject-index identity embedding (null token at inference for held-out
    subjects; no sex/age phenotypes are present in data/interim/s1).

Classifier-free guidance: SC embedding and subject embedding are independently
dropped during training; at inference x0 = x0_uncond + w * (x0_cond - x0_uncond),
and N_SAMPLES generations are averaged (multi-sample averaging boosts SNR).
"""
import numpy as np
import torch
import torch.nn as nn

D_MODEL = 256
DEPTH = 8
N_HEADS = 8
PATCH = 30            # edges per token -> 4950/30 = 165 tokens
D_SC = 128            # SC structural latent dim
T_STEPS = 300
N_SAMPLES = 8
GUIDANCE_W = 0.5  # sweep w in {0,0.5,1,1.5,2,3}: 0.5 maximizes fc & network corr
P_DROP_SC = 0.1       # CFG dropout on SC conditioning
P_DROP_SUBJ = 0.5     # subject identity dropped half the time


def upper_tri(mats: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(mats.shape[-1], k=1)
    return mats[:, i, j]


def time_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / half)
    ang = t.float()[:, None] * freqs[None, :]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class SCEncoder(nn.Module):
    """SC upper-triangle vector -> structural latent (train-set-normalized input)."""

    def __init__(self, d_edge: int, d_sc: int = D_SC):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_edge, 512), nn.SiLU(),
            nn.Linear(512, 256), nn.SiLU(),
            nn.Linear(256, d_sc))
        self.norm = nn.LayerNorm(d_sc)

    def forward(self, sc_ut: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(sc_ut))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """Pre-norm transformer block with adaLN-Zero conditioning."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), s1, sc1)
        h = self.attn(h, h, h, need_weights=False)[0]
        x = x + g1[:, None] * h
        h = modulate(self.norm2(x), s2, sc2)
        x = x + g2[:, None] * self.mlp(h)
        return x


class DiTDenoiser(nn.Module):
    """Predicts clean FC upper-triangle x0 from noised patch tokens."""

    def __init__(self, n_roi: int, n_subj: int, d: int = D_MODEL,
                 depth: int = DEPTH, heads: int = N_HEADS, patch: int = PATCH):
        super().__init__()
        self.d_edge = n_roi * (n_roi - 1) // 2
        assert self.d_edge % patch == 0
        self.patch = patch
        self.n_tok = self.d_edge // patch
        self.patch_in = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tok, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.sc_mlp = nn.Sequential(nn.Linear(D_SC, d), nn.SiLU(), nn.Linear(d, d))
        self.null_sc = nn.Parameter(torch.zeros(d))
        self.subj_emb = nn.Embedding(n_subj + 1, d)  # index n_subj = null token
        self.null_idx = n_subj
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(depth)])
        self.norm_f = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_f = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.ada_f.weight)
        nn.init.zeros_(self.ada_f.bias)
        self.patch_out = nn.Linear(d, patch)
        nn.init.zeros_(self.patch_out.weight)
        nn.init.zeros_(self.patch_out.bias)

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], self.n_tok, self.patch)

    def forward(self, x_t, t, sc_lat, subj_idx, drop_sc: torch.Tensor | None = None):
        B = x_t.shape[0]
        c = self.t_mlp(time_embedding(t)) + self.subj_emb(subj_idx)
        sc_c = self.sc_mlp(sc_lat)
        if drop_sc is not None:  # (B,) bool: True -> unconditional SC token
            null = self.null_sc.expand(B, -1)
            sc_c = torch.where(drop_sc[:, None], null, sc_c)
        c = c + sc_c
        h = self.patch_in(self._tokens(x_t)) + self.pos
        for blk in self.blocks:
            h = blk(h, c)
        sh, sc_ = self.ada_f(c).chunk(2, dim=-1)
        h = modulate(self.norm_f(h), sh, sc_)
        return self.patch_out(h).view(B, self.d_edge)


class DDPM:
    """Ancestral DDPM with x0-parameterization (same schedule as v1 S1)."""

    def __init__(self, device, T: int = T_STEPS):
        self.T = T
        betas = torch.linspace(1e-4, 0.02, T, device=device)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.ab = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, eps):
        ab = self.ab[t]
        return ab.sqrt()[:, None] * x0 + (1 - ab).sqrt()[:, None] * eps

    @torch.no_grad()
    def sample(self, den, sc_lat, n, d_edge, device, gen, w: float = GUIDANCE_W):
        x = torch.randn(n, d_edge, device=device, generator=gen)
        null_subj = torch.full((n,), den.null_idx, device=device, dtype=torch.long)
        drop_all = torch.ones(n, device=device, dtype=torch.bool)
        for ti in range(self.T - 1, -1, -1):
            t = torch.full((n,), ti, device=device, dtype=torch.long)
            x0_c = den(x, t, sc_lat, null_subj).clamp(-4, 4)
            x0_u = den(x, t, sc_lat, null_subj, drop_sc=drop_all).clamp(-4, 4)
            x0 = (x0_u + w * (x0_c - x0_u)).clamp(-4, 4)
            ab = self.ab[ti]
            ab_prev = self.ab[ti - 1] if ti > 0 else torch.tensor(1.0, device=device)
            coef_x0 = self.betas[ti] * ab_prev.sqrt() / (1 - ab)
            coef_xt = (1 - ab_prev) * self.alphas[ti].sqrt() / (1 - ab)
            x = coef_x0 * x0 + coef_xt * x
            if ti > 0:
                var = (1 - ab_prev) / (1 - ab) * self.betas[ti]
                x = x + var.sqrt() * torch.randn(x.shape, device=device, generator=gen)
        return x
