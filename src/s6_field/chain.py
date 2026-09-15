"""End-to-end conditioning chain (v2 part 2):

    Schaefer-100 ROI index -> S1 region embedding -> S2 (s2cond) BigBrain
    cytoarchitecture patch -> S3 microcircuit with patch-derived cell density.

Usage:
    python3 src/s6_field/chain.py --roi 42 [--seed 20260914] [--out report/chain]

One command, no hand-editing. Outputs report/chain/roi_XXXX/{patch.npy,
circuit.npz, meta.json}. S3 is only touched through src/s6_field/s3_glue.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.s6_field import cond as C  # noqa: E402
from src.s6_field import s3_glue as G  # noqa: E402

S2_INTERIM = ROOT / "data" / "interim" / "s2"
GUIDANCE = 2.0


def run(roi: int, out_root: Path = ROOT / "report" / "chain",
        seed: int = 20260914, device: str | None = None) -> dict:
    assert 0 <= roi < 100, f"roi must be in [0, 99], got {roi}"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    out = out_root / f"roi_{roi:03d}"
    out.mkdir(parents=True, exist_ok=True)

    # --- S1 embedding -> S2 patch ---
    unet, proj, ddpm, _ = C.load_s2cond(device)
    label, emb = C.roi_inputs(roi)
    torch.manual_seed(seed + roi)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed + roi)
    with torch.no_grad():
        ext = proj(torch.tensor(emb[None], dtype=torch.float32,
                                device=device))
        lab = torch.tensor([label], dtype=torch.long, device=device)
        patch = ddpm.sample(unet, lab, guidance=GUIDANCE,
                            ext=ext).clamp(0, 1)[0].cpu().numpy()
    # intensity calibration as in v1 S2 eval (label-matched quantile remap)
    from src.s2_meso.run import calibrate_intensity
    real = np.load(S2_INTERIM / "heldout_patches.npy").astype(np.float32)
    real_labels = np.load(S2_INTERIM / "heldout_labels.npy")
    patch_cal = calibrate_intensity(patch[None], real, real_labels,
                                    np.array([label]))[0]

    # --- S2 patch -> S3 circuit ---
    gen, s3_src = G.load_generator(device)
    real_means = real.reshape(len(real), -1).mean(1)
    cond_vec = None
    if s3_src == "s3loc":
        # part-1 bridge: parcel conditioning vector from the BigBrain
        # regional table drives composition incl. cell density
        conds, h01_targets = gen.parcel_conds()
        cond_vec = conds[roi]
        target = float(h01_targets[roi])
    else:
        # v1 fallback: raw patch mean carries the ROI-conditioned intensity
        # signal (the calibrated copy is saved for inspection; its
        # fixed-seed reference patch would override that signal)
        target = G.patch_intensity_to_density(float(patch.mean()),
                                              real_means, gen)
    rng = np.random.default_rng(seed + 1000 + roi)
    circuit = G.generate_circuit(gen, rng, target_density=None
                                 if cond_vec is not None else target,
                                 cond_vec=cond_vec)

    np.save(out / "patch.npy", patch_cal.astype(np.float16))
    np.save(out / "patch_raw.npy", patch.astype(np.float16))
    np.savez(out / "circuit.npz",
             node_pos=circuit["node_pos"], pre=circuit["pre"],
             post=circuit["post"], etype=circuit["etype"],
             size=circuit["size"], bg_etype=circuit["bg_etype"],
             bg_size=circuit["bg_size"], volume=circuit["volume"],
             box=circuit["box"])
    meta = {
        "roi": roi, "octant_label": label, "seed": seed,
        "s2cond_checkpoint": str(C.CKPT_DIR / "unet.pt"),
        "s3_source": s3_src,
        "patch_mean_intensity": float(patch.mean()),
        "patch_mean_intensity_calibrated": float(patch_cal.mean()),
        "target_cell_density": float(target),
        "n_cells": int(len(circuit["node_pos"])),
        "n_synapses": int(len(circuit["pre"])),
        "cell_density": float(circuit["cell_density"]),
        "volume_um3": float(circuit["volume"]),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[chain] roi={roi} -> {out}  cells={meta['n_cells']} "
          f"density={meta['cell_density']:.5f}/um^3 "
          f"synapses={meta['n_synapses']} ({meta['seconds']}s, {device})")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roi", type=int, required=True,
                    help="Schaefer-100 ROI index, 0-99")
    ap.add_argument("--seed", type=int, default=20260914)
    ap.add_argument("--out", type=Path, default=ROOT / "report" / "chain")
    a = ap.parse_args()
    run(a.roi, a.out, a.seed)


if __name__ == "__main__":
    main()
