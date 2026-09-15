"""Diagnostic 4: train vs val pooled metrics (E/I, density, counts)."""
import sys
sys.path.insert(0, "/workspace")
import numpy as np

d = np.load("data/interim/s3/crops.npz", allow_pickle=True)
for name in ("train", "val"):
    cs = d[name]
    e = np.concatenate([np.concatenate([c["etype"], c["bg_etype"]]) for c in cs])
    dens = np.array([(len(c["etype"]) + len(c["bg_etype"])) / c["volume"]
                     for c in cs])
    ei = (e == 1).sum() / (e == 0).sum()
    print(f"{name}: n={len(cs)} pooled E/I={ei:.4f} Efrac={ (e==1).mean():.4f} "
          f"density mean={dens.mean():.5f} std={dens.std():.5f}")
    pc = np.array([(c["etype"] == 1).mean() if len(c["etype"]) else np.nan
                   for c in cs])
    pcb = np.array([(c["bg_etype"] == 1).mean() if len(c["bg_etype"]) else np.nan
                    for c in cs])
    print(f"   per-crop graph Efrac mean={np.nanmean(pc):.4f} "
          f"bg Efrac mean={np.nanmean(pcb):.4f}")
