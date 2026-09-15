"""Small conditional 3D UNet DDPM for 32^3 cytoarchitecture patches.

Epsilon-prediction DDPM, linear beta schedule, classifier-free guidance via
a null class token. Conditioning: region-label embedding (8 MNI octants).
If checkpoints/s1/encoder.pt exists and exposes a compatible region-embedding
table it may be substituted; otherwise a learned table is used (standalone).

Optional external conditioning (v2, added by src/s6_field): UNet3D.forward,
DDPM.loss and DDPM.sample accept an `ext` (B, cond_dim) additive conditioning
vector (e.g. a projected S1 region embedding). Default ext=None reproduces
the v1 standalone behavior exactly; no parameters are added, so v1
checkpoints load unchanged.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T_STEPS = 1000
SCHED_TAG = "cosine_T1000"
N_REGIONS = 8
NULL_CLASS = N_REGIONS  # extra index for classifier-free dropout
COND_DIM = 64


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, cout)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond(c)[:, :, None, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttn(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv3d(ch, ch * 3, 1)
        self.proj = nn.Conv3d(ch, ch, 1)

    def forward(self, x):
        b, c, *sp = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).reshape(b, 3, c, -1).unbind(1)
        att = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.proj(att.transpose(1, 2).reshape(b, c, *sp))


class UNet3D(nn.Module):
    def __init__(self, base=32, cond_dim=COND_DIM):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim * 2), nn.SiLU(), nn.Linear(cond_dim * 2, cond_dim)
        )
        self.cls_emb = nn.Embedding(N_REGIONS + 1, cond_dim)
        self.inp = nn.Conv3d(1, base, 3, padding=1)
        self.d1 = ResBlock(base, base, cond_dim)
        self.down1 = nn.Conv3d(base, base * 2, 4, stride=2, padding=1)
        self.d2 = ResBlock(base * 2, base * 2, cond_dim)
        self.down2 = nn.Conv3d(base * 2, base * 4, 4, stride=2, padding=1)
        self.mid1 = ResBlock(base * 4, base * 4, cond_dim)
        self.attn = SelfAttn(base * 4)
        self.mid2 = ResBlock(base * 4, base * 4, cond_dim)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 4, stride=2, padding=1)
        self.u2 = ResBlock(base * 4, base * 2, cond_dim)
        self.up1 = nn.ConvTranspose3d(base * 2, base, 4, stride=2, padding=1)
        self.u1 = ResBlock(base * 2, base, cond_dim)
        self.out = nn.Conv3d(base, 1, 3, padding=1)

    def forward(self, x, t, labels, ext=None):
        c = sinusoidal(t, COND_DIM)
        c = self.time_mlp(c) + self.cls_emb(labels)
        if ext is not None:
            c = c + ext
        h1 = self.d1(self.inp(x), c)
        h2 = self.d2(self.down1(h1), c)
        h = self.mid2(self.attn(self.mid1(self.down2(h2), c)), c)
        h = self.u2(torch.cat([self.up2(h), h2], 1), c)
        h = self.u1(torch.cat([self.up1(h), h1], 1), c)
        return self.out(h)


class DDPM:
    def __init__(self, device, t_steps=T_STEPS):
        self.t_steps = t_steps
        # cosine schedule (Nichol & Dhariwal): terminal SNR ~ 0, so training
        # covers near-pure noise and matches the pure-noise sampling start
        t = torch.arange(t_steps + 1, device=device, dtype=torch.float64)
        s = 0.008
        f = torch.cos(((t / t_steps) + s) / (1 + s) * math.pi / 2) ** 2
        ab = f / f[0]
        betas = (1 - ab[1:] / ab[:-1]).clip(max=0.999).float()
        self.ab = torch.cumprod(1 - betas, 0)
        self.betas = betas

    def loss(self, model, x0, labels, cfg_drop=0.1, ext=None):
        b = x0.shape[0]
        dev = x0.device
        t = torch.randint(0, self.t_steps, (b,), device=dev)
        drop = torch.rand(b, device=dev) < cfg_drop
        labels = torch.where(drop, torch.full_like(labels, NULL_CLASS), labels)
        if ext is not None:
            ext = torch.where(drop[:, None], torch.zeros_like(ext), ext)
        ab = self.ab[t][:, None, None, None, None]
        eps = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(model(xt, t, labels, ext=ext), eps)

    @torch.no_grad()
    def sample(self, model, labels, guidance=2.0, ext=None):
        dev = next(model.parameters()).device
        b = labels.shape[0]
        x = torch.randn(b, 1, 32, 32, 32, device=dev)
        null = torch.full_like(labels, NULL_CLASS)
        ext_null = torch.zeros_like(ext) if ext is not None else None
        one = torch.tensor(1.0, device=dev)
        for t in reversed(range(self.t_steps)):
            tt = torch.full((b,), t, device=dev, dtype=torch.long)
            e_c = model(x, tt, labels, ext=ext)
            e_u = model(x, tt, null, ext=ext_null)
            e = e_u + guidance * (e_c - e_u)
            ab = self.ab[t]
            ab_prev = self.ab[t - 1] if t > 0 else one
            alpha_t = ab / ab_prev
            beta_t = 1 - alpha_t
            x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(0, 1)
            mean = (ab_prev.sqrt() * beta_t / (1 - ab)) * x0 \
                + (alpha_t.sqrt() * (1 - ab_prev) / (1 - ab)) * x
            if t > 0:
                sigma = (beta_t * (1 - ab_prev) / (1 - ab)).sqrt()
                x = mean + sigma * torch.randn_like(x)
            else:
                x = mean
        return x[:, 0]
