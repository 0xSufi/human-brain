"""S1 macro: conditional latent diffusion from structural to functional connectivity.

Encoder embeds a subject's structural connectome (per-region connectivity rows +
learned region-index conditioning, mean-pooled) into a latent c. A DDPM denoiser
generates the FC upper-triangle vector from Gaussian noise conditioned on c.

Split: 40 train / 10 test, subject-level, seed from configs/pipeline.yaml.
Metric: edge-wise Pearson r between predicted (posterior mean over samples) and
held-out FC upper triangles, averaged over the 10 test subjects.

Run:  python3 src/s1_macro/run.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.io import pipeline_cfg, thresholds, write_metrics, exit_for

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "s1"
CKPT = ROOT / "checkpoints" / "s1"
PROVENANCE = (
    "MICA-MICs processed connectomes (CC-BY), OSF node https://osf.io/j532r/, "
    "file micapipe_MICs_v1.1.zip (micapipe v1.1 derivatives); per-subject SC "
    "(iFOD2-40M SIFT2, dwi space) and FC (resting-state fMRI) full connectomes, "
    "schaefer-100 parcellation; extracted to data/interim/s1/{sc,fc}.npy."
)

D_LAT = 128
T_STEPS = 300
TRAIN_STEPS = 30000
N_SAMPLES = 8
BATCH = 40


def upper_tri(mats: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(mats.shape[-1], k=1)
    return mats[:, i, j]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(seed: int):
    if not (INTERIM / "sc.npy").exists():
        from src.s1_macro import prepare_data
        prepare_data.main()
    sc = np.load(INTERIM / "sc.npy")
    fc = np.load(INTERIM / "fc.npy")
    subs = (INTERIM / "subjects.txt").read_text().split()
    order = np.random.RandomState(seed).permutation(len(subs))
    n_train = thresholds()["s1_macro"]["n_subjects_train"]
    tr, te = order[:n_train], order[n_train:]
    return sc, fc, subs, tr, te


class Encoder(nn.Module):
    """SC -> latent. Per-region MLP over SC rows + region-index embedding,
    mean-pooled to a subject latent."""

    def __init__(self, n_roi: int, d_lat: int = D_LAT, d_reg: int = 32):
        super().__init__()
        self.reg_emb = nn.Embedding(n_roi, 16)
        self.row_mlp = nn.Sequential(
            nn.Linear(n_roi + 16, 128), nn.SiLU(), nn.Linear(128, d_reg))
        self.head = nn.Sequential(
            nn.Linear(d_reg, d_lat), nn.SiLU(), nn.Linear(d_lat, d_lat))
        self.norm = nn.LayerNorm(d_lat)

    def forward(self, sc_rows: torch.Tensor) -> torch.Tensor:
        # sc_rows: (B, n_roi, n_roi)
        n_roi = sc_rows.shape[1]
        idx = torch.arange(n_roi, device=sc_rows.device)
        h = torch.cat([sc_rows, self.reg_emb(idx).expand(sc_rows.shape[0], -1, -1)], dim=-1)
        z = self.row_mlp(h).mean(dim=1)  # (B, d_reg)
        return self.norm(self.head(z))


def time_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / half)
    ang = t.float()[:, None] * freqs[None, :]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class Denoiser(nn.Module):
    def __init__(self, d_edge: int, d_lat: int = D_LAT, hid: int = 1024):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.inp = nn.Linear(d_edge + d_lat + 128, hid)
        self.hid = nn.Sequential(
            nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.1))
        self.out = nn.Linear(hid, d_edge)

    def forward(self, x_t, t, c):
        h = torch.cat([x_t, self.t_mlp(time_embedding(t)), c], dim=-1)
        return self.out(self.hid(self.inp(h)))


class DDPM:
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
    def sample(self, den, c, n, d_edge, device, gen):
        """Ancestral DDPM sampling with x0-parameterization: the denoiser
        predicts the clean FC vector; the q(x_{t-1}|x_t, x0) posterior gives
        the reverse step."""
        x = torch.randn(n, d_edge, device=device, generator=gen)
        for ti in range(self.T - 1, -1, -1):
            t = torch.full((n,), ti, device=device, dtype=torch.long)
            x0 = den(x, t, c).clamp(-4, 4)
            ab = self.ab[ti]
            ab_prev = self.ab[ti - 1] if ti > 0 else torch.tensor(1.0, device=device)
            coef_x0 = self.betas[ti] * ab_prev.sqrt() / (1 - ab)
            coef_xt = (1 - ab_prev) * self.alphas[ti].sqrt() / (1 - ab)
            x = coef_x0 * x0 + coef_xt * x
            if ti > 0:
                var = (1 - ab_prev) / (1 - ab) * self.betas[ti]
                x = x + var.sqrt() * torch.randn(x.shape, device=device, generator=gen)
        return x


def main() -> None:
    cfg = pipeline_cfg()
    seed = int(cfg["seed"])
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    CKPT.mkdir(parents=True, exist_ok=True)

    sc, fc, subs, tr, te = load_data(seed)
    n_roi = sc.shape[-1]
    d_edge = n_roi * (n_roi - 1) // 2

    # --- preprocessing (train-set statistics only) ---
    sc_ut = np.log1p(np.clip(sc, 0, None).astype(np.float64))
    sc_ut = upper_tri(sc_ut)
    fc_z = np.arctanh(np.clip(fc, -0.999, 0.999).astype(np.float64))
    fc_ut = upper_tri(fc_z)

    sc_mu, sc_sd = sc_ut[tr].mean(0), sc_ut[tr].std(0) + 1e-6
    fc_mu, fc_sd = fc_ut[tr].mean(0), fc_ut[tr].std(0) + 1e-6
    sc_n = torch.tensor((sc_ut - sc_mu) / sc_sd, dtype=torch.float32, device=device)
    fc_n = torch.tensor((fc_ut - fc_mu) / fc_sd, dtype=torch.float32, device=device)

    def sc_rows(idx):  # rebuild (B, n_roi, n_roi) rows from normed upper triangles
        out = torch.zeros(len(idx), n_roi, n_roi, device=device)
        i, j = np.triu_indices(n_roi, k=1)
        out[:, i, j] = sc_n[idx]
        out[:, j, i] = sc_n[idx]
        return out

    model_path = CKPT / "model.pt"
    enc = Encoder(n_roi).to(device)
    den = Denoiser(d_edge).to(device)
    ddpm = DDPM(device)

    tr_t = torch.tensor(tr, device=device)
    t0 = time.time()
    if model_path.exists():
        ck = torch.load(model_path, map_location=device, weights_only=True)
        enc.load_state_dict(ck["enc"])
        den.load_state_dict(ck["den"])
        print(f"[s1_macro] loaded checkpoint {model_path}")
    else:
        opt = torch.optim.AdamW(list(enc.parameters()) + list(den.parameters()),
                                lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN_STEPS)
        g = torch.Generator(device=device).manual_seed(seed)
        for step in range(TRAIN_STEPS):
            b = tr_t[torch.randint(len(tr_t), (min(BATCH, len(tr_t)),),
                                   device=device, generator=g)]
            x0 = fc_n[b]
            t = torch.randint(0, T_STEPS, (len(b),), device=device, generator=g)
            eps = torch.randn(x0.shape, device=device, generator=g)
            loss = nn.functional.mse_loss(den(ddpm.q_sample(x0, t, eps), t,
                                              enc(sc_rows(b))), x0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) % 1000 == 0:
                print(f"  step {step+1}/{TRAIN_STEPS} loss={loss.item():.4f}")
        torch.save({"enc": enc.state_dict(), "den": den.state_dict(),
                    "n_roi": n_roi, "d_lat": D_LAT,
                    "fc_mu": torch.tensor(fc_mu), "fc_sd": torch.tensor(fc_sd),
                    "sc_mu": torch.tensor(sc_mu), "sc_sd": torch.tensor(sc_sd)},
                   model_path)
        torch.save({"state_dict": enc.state_dict(), "n_roi": n_roi,
                    "d_lat": D_LAT, "d_reg": 32,
                    "note": "SC encoder: per-region MLP over SC rows + region-index "
                            "embedding, mean-pooled to latent"}, CKPT / "encoder.pt")
        print(f"[s1_macro] trained in {time.time()-t0:.0f}s on {device}; "
              f"saved {model_path} and encoder.pt")
    train_time = time.time() - t0

    # --- evaluation: posterior mean over N_SAMPLES DDPM samples per test subject ---
    enc.eval(); den.eval()
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    iu, ju = np.triu_indices(n_roi, k=1)
    fc_raw_ut = upper_tri(fc.astype(np.float64))
    rs = []
    for si in te:
        c = enc(sc_rows(torch.tensor([si], device=device))).expand(N_SAMPLES, -1)
        samp = ddpm.sample(den, c, N_SAMPLES, d_edge, device, gen).mean(0)
        pred = (samp.cpu().numpy() * fc_sd + fc_mu)  # back to Fisher-z space
        pred = np.tanh(pred)  # back to raw correlation units
        r = np.corrcoef(pred, fc_raw_ut[si])[0, 1]
        rs.append(r)
        print(f"  test {subs[si]}: r={r:.3f}")
    fc_corr = float(np.mean(rs))

    thr = thresholds()["s1_macro"]["fc_prediction_min_corr"]
    passed = fc_corr >= thr
    metrics = {"fc_prediction_corr": fc_corr,
               "per_subject_corr": [round(float(r), 4) for r in rs],
               "n_train": len(tr), "n_test": len(te),
               "n_roi": int(n_roi), "n_edges": int(d_edge),
               "train_seconds": round(train_time, 1), "device": device}
    write_metrics("s1_macro", metrics, passed, PROVENANCE)
    exit_for(passed)


if __name__ == "__main__":
    main()
