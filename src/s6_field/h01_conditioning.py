"""Location-conditioning vectors for H01 microcircuit crops (v2 part1).

Each 60-um crop gets a conditioning vector derived from the official H01
soma table (data/raw/s3/somas.csv — 49k somas with cortical-layer labels,
x/y/z in the 8nm/8nm/33nm export voxel grid):

  cond = [layer_onehot(6), z_log10_soma_density(1), laminar_profile(6)]

- laminar_profile: fraction of cortical somas in layers 1..6, kernel-smoothed
  over the K nearest crops (individual crops contain only ~5 somas, so the
  raw per-crop histogram is too noisy to condition on).
- soma_density: cortical somas per mm^3, smoothed the same way; z-scored
  with statistics fitted on TRAIN crops only.
- layer_onehot: argmax of the smoothed profile.

Output: data/interim/s6/crop_cond.npz with per-crop arrays aligned with the
train/val crop order of data/interim/s3/crops.npz.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

Somas = ROOT / "data" / "raw" / "s3" / "somas.csv"
OUT = ROOT / "data" / "interim" / "s6" / "crop_cond.npz"

NM_PER_VOX = np.array([8e-3, 8e-3, 33e-3])  # -> um
LAYER_NAMES = [f"Layer {i}" for i in range(1, 7)]
K_SMOOTH = 31
SMOOTH_SCALE_UM = 25.0
COND_DIM = 13  # 6 onehot + 1 z-density + 6 profile


def load_somas(path=Somas):
    """Return cortical soma positions (um) and layer indices (0..5)."""
    pos, layer = [], []
    lut = {name: i for i, name in enumerate(LAYER_NAMES)}
    with open(path) as f:
        for row in csv.DictReader(f):
            li = lut.get(row["layer"])
            if li is None:  # White matter / unclassified / NULL
                continue
            pos.append([float(row["x"]), float(row["y"]), float(row["z"])])
            layer.append(li)
    pos = np.array(pos, np.float32) * NM_PER_VOX
    return pos, np.array(layer, np.int64)


def crop_soma_counts(crops, soma_pos, soma_layer):
    """Raw per-crop soma counts per layer (6,)."""
    counts = np.zeros((len(crops), 6), np.float64)
    origins = np.stack([c["origin"] for c in crops])
    boxes = np.stack([c["box"] for c in crops])
    for c in range(len(crops)):
        lo, hi = origins[c], origins[c] + boxes[c]
        m = np.all((soma_pos >= lo) & (soma_pos < hi), axis=1)
        if m.any():
            counts[c] = np.bincount(soma_layer[m], minlength=6)
    return counts


def smooth_counts(crops, counts, k=K_SMOOTH, scale=SMOOTH_SCALE_UM):
    """Kernel-smooth per-crop layer counts over the k nearest crops."""
    origins = np.stack([c["origin"] for c in crops])
    d = np.linalg.norm(origins[None, :, :] - origins[:, None, :], axis=-1)
    nn = np.argpartition(d, k, axis=1)[:, :k]
    out = np.zeros_like(counts)
    for i in range(len(crops)):
        w = 1.0 / (d[i, nn[i]] + scale)
        out[i] = (counts[nn[i]] * w[:, None]).sum(0) / w.sum()
    return out


def build(crops, out_path=OUT):
    """crops: {"train": [...], "val": [...]} from prepare_data.load_crops()."""
    soma_pos, soma_layer = load_somas()
    print(f"[cond] {len(soma_pos)} cortical somas", flush=True)
    res = {}
    # z-statistics from the train split only
    logdens = {}
    for split in ("train", "val"):
        cs = list(crops[split])
        counts = crop_soma_counts(cs, soma_pos, soma_layer)
        sm = smooth_counts(cs, counts)
        tot = sm.sum(1)
        profile = sm / np.maximum(tot, 1e-9)[:, None]
        vol_mm3 = np.array([c["volume"] for c in cs]) / 1e9
        dens = tot / vol_mm3  # cortical somas per mm^3
        logdens[split] = np.log10(np.maximum(dens, 1.0))
        res[split] = dict(counts=counts, smooth=sm, profile=profile,
                          density=dens)
    mu, sd = logdens["train"].mean(), logdens["train"].std() + 1e-9
    for split in ("train", "val"):
        r = res[split]
        z = (logdens[split] - mu) / sd
        onehot = np.zeros((len(z), 6), np.float32)
        onehot[np.arange(len(z)), r["profile"].argmax(1)] = 1.0
        r["cond"] = np.concatenate([onehot, z[:, None].astype(np.float32),
                                    r["profile"].astype(np.float32)], axis=1)
        r["z_density"] = z.astype(np.float32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path,
             train_cond=res["train"]["cond"], val_cond=res["val"]["cond"],
             train_profile=res["train"]["profile"],
             val_profile=res["val"]["profile"],
             train_density=res["train"]["density"],
             val_density=res["val"]["density"],
             train_counts=res["train"]["counts"], val_counts=res["val"]["counts"],
             dens_mu=mu, dens_sd=sd)
    print(f"[cond] wrote {out_path} (dens mu={mu:.3f} sd={sd:.3f} log10/mm^3)",
          flush=True)
    return res


def load(crops=None):
    if OUT.exists():
        d = np.load(OUT)
        return {k: d[k] for k in d.files}
    if crops is None:
        from src.s3_micro import prepare_data
        crops = prepare_data.load_crops()
    build(crops)
    d = np.load(OUT)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    from src.s3_micro import prepare_data
    crops = prepare_data.load_crops()
    res = build(crops)
    for split in ("train", "val"):
        p = res[split]["profile"]
        dom = np.bincount(p.argmax(1), minlength=6)
        print(f"[cond] {split}: dominant-layer histogram {dom}; "
              f"density median {np.median(res[split]['density']):.0f}/mm^3")
