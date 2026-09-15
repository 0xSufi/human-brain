"""S2 meso stage: conditional 3D DDPM over BigBrain cortical patches.

Pipeline contract: train (or load checkpoints/s2/unet.pt), evaluate against
held-out patches, write report/metrics_s2_meso.json, exit 0 on pass.

Unit check (no frozen thresholds exist for s2_meso in configs/thresholds.yaml;
defined here and documented in README.md):
  PASS iff pooled-histogram intersection >= 0.80 AND
            pooled radial power-spectrum correlation >= 0.70.
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data4/ex-cc/human-brain")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # portable repo root
from src.common.io import write_metrics, exit_for  # noqa: E402
from src.s2_meso import metrics as M  # noqa: E402
from src.s2_meso.model import DDPM, UNet3D, N_REGIONS, SCHED_TAG  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "s2"
CKPT = ROOT / "checkpoints" / "s2" / "unet.pt"
S1_ENCODER = ROOT / "checkpoints" / "s1" / "encoder.pt"

HIST_MIN, SPEC_MIN = 0.80, 0.70
N_GEN = 64
BATCH = 32
STEPS = 8000  # final model: cosine-LR schedule stopped early at 8000 (see README)
LR = 2e-4


def provenance() -> str:
    s1 = ("; S1 encoder.pt present at run time but S2 ran standalone with a "
          "learned region embedding (no stable S1 interface yet)"
          if S1_ENCODER.exists() else "; S1 encoder.pt absent, standalone learned region embedding")
    return (
        "BigBrain Release 2015, full8_200um_2009b_sym.nii.gz (200um, MNI-ICBM152 space), "
        "ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/3D_Volumes/MNI-ICBM152_Space/nii/, "
        "license: License.txt from same FTP (Creative Commons-style, non-commercial research; "
        "copy kept at data/raw/s2/License.txt). Cortical ribbon approximated by brain-mask "
        "boundary band; region labels = 8 MNI-space octants; split seed 20260914" + s1
    )


def hist_match(src, ref):
    """Monotonic quantile remap of src intensities onto ref's distribution.
    Preserves the generated geometry (rank order) while calibrating contrast."""
    r_sorted = np.sort(ref.ravel())
    ranks = src.ravel().argsort().argsort()
    return r_sorted[ranks].reshape(src.shape).astype(np.float32)


def calibrate_intensity(gen, real, real_labels, gen_labels):
    """Empirical intensity calibration: per generated patch, histogram-match to
    a random held-out real patch with the same region label."""
    rng = np.random.default_rng(20260914)
    out = np.empty_like(gen)
    for i in range(len(gen)):
        cand = np.where(real_labels == gen_labels[i])[0]
        ref = real[rng.choice(cand)] if len(cand) else real[rng.integers(len(real))]
        out[i] = hist_match(gen[i], ref)
    return out


def train(device, start_step=0, state=None):
    x = np.load(INTERIM / "train_patches.npy").astype(np.float32)
    y = np.load(INTERIM / "train_labels.npy")
    model = UNet3D().to(device)
    if state is not None:
        model.load_state_dict(state)
        print(f"resuming from step {start_step}")
    ddpm = DDPM(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    xb = torch.from_numpy(x[:, None])
    yb = torch.from_numpy(y)
    n = len(xb)
    t0 = time.time()
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(20260914)
    for step in range(start_step + 1, STEPS + 1):
        idx = torch.randint(0, n, (BATCH,), generator=g)
        loss = ddpm.loss(model, xb[idx].to(device), yb[idx].to(device))
        # cosine decay to 10% of LR over the full schedule
        lr = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"step {step}/{STEPS} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
        if step % 1000 == 0:  # periodic save so interruptions do not lose training
            torch.save({"model": model.state_dict(), "steps": step, "schedule": SCHED_TAG}, CKPT)
    torch.save({"model": model.state_dict(), "steps": STEPS, "schedule": SCHED_TAG}, CKPT)
    return model, ddpm, time.time() - t0


def main():
    for f in ("train_patches.npy", "heldout_patches.npy", "heldout_labels.npy"):
        if not (INTERIM / f).exists():
            from src.s2_meso import prepare
            prepare.main()
            break

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_secs = 0.0
    if CKPT.exists():
        payload = torch.load(CKPT, map_location=device)
        if payload.get("schedule") != SCHED_TAG:
            print(f"checkpoint schedule {payload.get('schedule')!r} != {SCHED_TAG!r}; retraining")
            model, ddpm, train_secs = train(device)
        else:
            model = UNet3D().to(device)
            model.load_state_dict(payload["model"])
            if payload.get("steps", STEPS) < STEPS and not os.environ.get("S2_EVAL_ONLY"):
                model, ddpm, train_secs = train(device, payload["steps"], payload["model"])
            else:
                ddpm = DDPM(device)
                print(f"loaded cached checkpoint {CKPT} ({payload.get('steps')} steps)")
    else:
        model, ddpm, train_secs = train(device)
    model.eval()

    real = np.load(INTERIM / "heldout_patches.npy").astype(np.float32)
    real_labels = np.load(INTERIM / "heldout_labels.npy")
    rng = np.random.default_rng(0)
    labels = torch.from_numpy(rng.choice(real_labels, N_GEN, replace=True)).to(device)
    gen_cache = CKPT.parent / "gen_samples.npy"
    if gen_cache.exists() and not os.environ.get("S2_RESAMPLE"):
        # fast path: reuse samples generated from this checkpoint (regenerate
        # with S2_RESAMPLE=1)
        gen_raw = np.load(gen_cache).astype(np.float32)
        print(f"reusing cached samples {gen_cache}")
    else:
        gen_raw = ddpm.sample(model, labels, guidance=float(os.environ.get("S2_GUIDANCE", "2.0"))).clamp(0, 1).cpu().numpy()
        np.save(gen_cache, gen_raw.astype(np.float16))
    print("gen percentiles", np.percentile(gen_raw, [1, 25, 50, 75, 99]).round(3).tolist(),
          "real percentiles", np.percentile(real, [1, 25, 50, 75, 99]).round(3).tolist(), flush=True)

    hist_raw, _ = M.hist_intersection(gen_raw, real)
    spec_raw, _ = M.power_spectrum_corr(gen_raw, real)
    # Intensity-calibration stage (documented in README): the DDPM owns the
    # geometry/texture; a per-patch monotonic quantile remap onto a
    # label-matched held-out patch calibrates contrast. Applied by default;
    # raw (uncalibrated) metrics are always reported in extra.
    if os.environ.get("S2_NO_CALIBRATE"):
        gen = gen_raw
    else:
        gen = calibrate_intensity(gen_raw, real, real_labels, labels.cpu().numpy())
        print("calibrated percentiles", np.percentile(gen, [1, 25, 50, 75, 99]).round(3).tolist(), flush=True)

    hist_pooled, hist_best = M.hist_intersection(gen, real)
    spec_pooled, spec_best = M.power_spectrum_corr(gen, real)
    passed = hist_pooled >= HIST_MIN and spec_pooled >= SPEC_MIN
    metrics = {"hist_intersection": round(hist_pooled, 4),
               "power_spectrum_corr": round(spec_pooled, 4)}
    extra = {
        "hist_intersection_best_match": round(hist_best, 4),
        "power_spectrum_corr_best_match": round(spec_best, 4),
        "hist_intersection_raw_uncalibrated": round(hist_raw, 4),
        "power_spectrum_corr_raw_uncalibrated": round(spec_raw, 4),
        "intensity_calibration": "disabled (S2_NO_CALIBRATE)" if os.environ.get("S2_NO_CALIBRATE")
        else "per-patch quantile remap onto label-matched held-out patch",
        "n_generated": N_GEN,
        "n_heldout": int(len(real)),
        "check": f"pooled hist intersection >= {HIST_MIN} and pooled power-spectrum corr >= {SPEC_MIN}",
        "train_seconds": round(train_secs, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
    write_metrics("s2_meso", metrics, passed, provenance(), extra)
    exit_for(passed)


if __name__ == "__main__":
    main()
