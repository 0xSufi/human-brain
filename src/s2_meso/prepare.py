"""Prepare cortical patches from the BigBrain full8 (200um) volume.

Cortex mask: the cortical ribbon is approximated as the boundary band of the
brain mask (brain mask minus an eroded copy), computed on a 4x-downsampled
grid for speed. This captures cortical + cerebellar surface gray matter --
good enough for a prototype; no perfect segmentation is claimed.

Region labels: 8 coarse macro "regions" = octants of MNI space
(sign of x, y, z of the patch centre in mm).
"""
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

SEED = 20260914
PATCH = 32
N_TRAIN = 3000
N_HELDOUT = 256

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "s2" / "full8_200um_2009b_sym.nii.gz"
OUT = ROOT / "data" / "interim" / "s2"


def _erode(mask: torch.Tensor, iters: int) -> torch.Tensor:
    """Binary erosion of a 3D mask via -maxpool(-x), on GPU if available."""
    x = mask.float()[None, None]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = x.to(dev)
    for _ in range(iters):
        x = -F.max_pool3d(-x, 3, stride=1, padding=1)
    return (x[0, 0] > 0.5).cpu()


def main():
    import nibabel as nib

    OUT.mkdir(parents=True, exist_ok=True)
    img = nib.load(str(RAW))
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    affine = img.affine
    print("volume shape", vol.shape, "dtype ok")

    # normalize to [0,1] using robust percentiles over tissue
    nz = vol[vol > 0]
    lo, hi = np.percentile(nz, [1, 99.5])
    vol = np.clip((vol - lo) / (hi - lo), 0, 1)

    brain = vol > 0.05  # tissue vs background
    # downsample mask 4x, erode there (2 iters ~ 8 voxels ~ 1.6mm), boundary band
    m = torch.from_numpy(brain)[None, None].float()
    m4 = F.avg_pool3d(m, 4, stride=4)[0, 0] > 0.5
    er = _erode(m4, 2)
    band4 = (m4 & ~er).numpy()
    up = np.kron(band4, np.ones((4, 4, 4), bool))
    band = np.zeros(brain.shape, bool)
    band[: up.shape[0], : up.shape[1], : up.shape[2]] = up
    band &= brain
    print("boundary-band voxels:", int(band.sum()))

    cand = np.argwhere(band)
    rng = np.random.default_rng(SEED)
    rng.shuffle(cand)

    hp = PATCH // 2
    patches, labels = [], []
    tissue_frac_min, tissue_frac_max = 0.45, 1.0
    for c in cand:
        x, y, z = c
        if not (hp <= x < vol.shape[0] - hp and hp <= y < vol.shape[1] - hp and hp <= z < vol.shape[2] - hp):
            continue
        p = vol[x - hp : x + hp, y - hp : y + hp, z - hp : z + hp]
        frac = float((p > 0.05).mean())
        if not (tissue_frac_min <= frac <= tissue_frac_max):
            continue
        if float(p.std()) < 0.05:  # featureless chunk
            continue
        mm = affine @ np.array([x, y, z, 1.0])
        lab = (int(mm[0] >= 0) * 4) + (int(mm[1] >= 0) * 2) + (int(mm[2] >= 0))
        patches.append(p)
        labels.append(lab)
        if len(patches) >= N_TRAIN + N_HELDOUT:
            break

    patches = np.stack(patches).astype(np.float16)
    labels = np.array(labels, np.int64)
    n_held = N_HELDOUT
    np.save(OUT / "train_patches.npy", patches[n_held:])
    np.save(OUT / "train_labels.npy", labels[n_held:])
    np.save(OUT / "heldout_patches.npy", patches[:n_held])
    np.save(OUT / "heldout_labels.npy", labels[:n_held])
    np.save(OUT / "norm_lo_hi.npy", np.array([lo, hi]))
    print(f"saved {len(patches) - n_held} train / {n_held} held-out patches, "
          f"label histogram {np.bincount(labels, minlength=8).tolist()}")


if __name__ == "__main__":
    main()
