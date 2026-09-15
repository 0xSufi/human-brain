"""V2-Part2 prep: derived conditioning assets (all deterministic, cached).

Builds into data/interim/s6field/ (this stage's own dir; data/interim/s6/
belongs to the part-1 agent and is never touched):

  s1_region_emb.npy    (100, 128) float32 — per-region S1 embeddings:
                       encoder row-MLP output per region (before mean-pool),
                       pushed through head+norm, averaged over all subjects.
  train_rois.npy       (3000,) int64 — Schaefer-100 ROI (0-99) of each S2
                       training patch (nearest centroid to the patch centre,
                       recovered by replaying src/s2_meso/prepare.py's
                       deterministic candidate loop).
  heldout_rois.npy     (256,) int64 — same for held-out patches.
  regional_table.npy   (100,) float32 — real BigBrain regional density proxy:
                       mean normalized intensity of cortical boundary-band
                       voxels assigned to each Schaefer region (monotone in
                       cell-body staining; only ranks are used downstream).
  regional_table_meta.json — per-region voxel counts.

Schaefer centroids: schaefer100_centroids_ras.csv in this dir (official CBIG
Schaefer2018 100-parcel 7-network FSLMNI152 2mm centroid table). BigBrain
full8_200um is in ICBM152 2009b symmetric space; at parcel granularity the
two MNI152 variants are treated as aligned (same prototype approximation
level as the S2 octant labels).

Run:  python3 src/s6_field/prep_cond.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "interim" / "s6field"
CENTROIDS_CSV = OUT / "schaefer100_centroids_ras.csv"
RAW = ROOT / "data" / "raw" / "s2" / "full8_200um_2009b_sym.nii.gz"
S2_INTERIM = ROOT / "data" / "interim" / "s2"
S1_INTERIM = ROOT / "data" / "interim" / "s1"
S1_CKPT = ROOT / "checkpoints" / "s1" / "model.pt"


def load_centroids() -> np.ndarray:
    """(100, 3) RAS mm coordinates, row i = ROI index i (0-based)."""
    rows = CENTROIDS_CSV.read_text().strip().splitlines()[1:]
    pts = np.array([[float(v) for v in r.split(",")[2:]] for r in rows],
                   np.float32)
    assert pts.shape == (100, 3), pts.shape
    return pts


def octant_of(mm: np.ndarray) -> np.ndarray:
    """S2 label convention: (x>=0)*4 + (y>=0)*2 + (z>=0)."""
    mm = np.atleast_2d(mm)
    return ((mm[:, 0] >= 0).astype(np.int64) * 4
            + (mm[:, 1] >= 0).astype(np.int64) * 2
            + (mm[:, 2] >= 0).astype(np.int64))


def build_s1_region_embeddings() -> np.ndarray:
    import torch
    from src.s1_macro.run import Encoder, upper_tri

    ck = torch.load(S1_CKPT, map_location="cpu", weights_only=True)
    n_roi, d_lat = int(ck["n_roi"]), int(ck["d_lat"])
    enc = Encoder(n_roi, d_lat)
    enc.load_state_dict(ck["enc"])
    enc.eval()

    sc = np.load(S1_INTERIM / "sc.npy").astype(np.float64)
    sc_ut = upper_tri(np.log1p(np.clip(sc, 0, None)))
    sc_n = (sc_ut - ck["sc_mu"].numpy()) / ck["sc_sd"].numpy()
    i, j = np.triu_indices(n_roi, k=1)
    rows = torch.zeros(len(sc_n), n_roi, n_roi)
    rows[:, i, j] = torch.tensor(sc_n, dtype=torch.float32)
    rows[:, j, i] = torch.tensor(sc_n, dtype=torch.float32)

    with torch.no_grad():
        idx = torch.arange(n_roi)
        h = torch.cat([rows, enc.reg_emb(idx).expand(len(rows), -1, -1)], -1)
        z = enc.row_mlp(h)                    # (subjects, roi, d_reg)
        emb = enc.norm(enc.head(z))           # (subjects, roi, d_lat)
    region_emb = emb.mean(0).numpy().astype(np.float32)  # (100, d_lat)
    np.save(OUT / "s1_region_emb.npy", region_emb)
    print(f"[prep] s1_region_emb {region_emb.shape} -> {OUT/'s1_region_emb.npy'}")
    return region_emb


def _normalized_volume():
    import nibabel as nib
    img = nib.load(str(RAW))
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    lo, hi = np.load(S2_INTERIM / "norm_lo_hi.npy")
    vol = np.clip((vol - lo) / (hi - lo), 0, 1)
    return vol, img.affine


def _band_mask(vol):
    """Reproduce src/s2_meso/prepare.py's cortical boundary-band mask."""
    import torch
    import torch.nn.functional as F
    from src.s2_meso.prepare import _erode

    brain = vol > 0.05
    m = torch.from_numpy(brain)[None, None].float()
    m4 = F.avg_pool3d(m, 4, stride=4)[0, 0] > 0.5
    band4 = (m4 & ~_erode(m4, 2)).numpy()
    up = np.kron(band4, np.ones((4, 4, 4), bool))
    band = np.zeros(brain.shape, bool)
    band[:up.shape[0], :up.shape[1], :up.shape[2]] = up
    return band & brain


def _patch_centers(vol, affine):
    """Replay prepare.py's deterministic candidate loop, returning the MNI-mm
    centre of every accepted patch, in storage order (heldout first)."""
    from src.s2_meso.prepare import SEED, PATCH, N_TRAIN, N_HELDOUT

    band = _band_mask(vol)
    cand = np.argwhere(band)
    rng = np.random.default_rng(SEED)
    rng.shuffle(cand)
    hp = PATCH // 2
    centers = []
    for c in cand:
        x, y, z = c
        if not (hp <= x < vol.shape[0] - hp and hp <= y < vol.shape[1] - hp
                and hp <= z < vol.shape[2] - hp):
            continue
        p = vol[x - hp:x + hp, y - hp:y + hp, z - hp:z + hp]
        frac = float((p > 0.05).mean())
        if not (0.45 <= frac <= 1.0) or float(p.std()) < 0.05:
            continue
        centers.append(affine @ np.array([x, y, z, 1.0]))
        if len(centers) >= N_TRAIN + N_HELDOUT:
            break
    return np.array(centers, np.float32)[:, :3]


def build_patch_rois(vol, affine, cents) -> None:
    centers = _patch_centers(vol, affine)
    n_held = len(np.load(S2_INTERIM / "heldout_labels.npy"))
    n_train = len(np.load(S2_INTERIM / "train_labels.npy"))
    assert len(centers) == n_held + n_train, (len(centers), n_held + n_train)
    # nearest Schaefer centroid per patch centre (chunked)
    rois = np.empty(len(centers), np.int64)
    for s in range(0, len(centers), 512):
        d = ((centers[s:s + 512, None, :] - cents[None]) ** 2).sum(-1)
        rois[s:s + 512] = d.argmin(1)
    np.save(OUT / "train_rois.npy", rois[n_held:])
    np.save(OUT / "heldout_rois.npy", rois[:n_held])
    # consistency: ROI centroid octant should usually equal the stored label
    lab = np.concatenate([np.load(S2_INTERIM / "heldout_labels.npy"),
                          np.load(S2_INTERIM / "train_labels.npy")])
    agree = (octant_of(cents[rois]) == lab).mean()
    print(f"[prep] patch rois saved; centroid-octant vs stored-label "
          f"agreement {agree:.3f}; roi histogram "
          f"{np.bincount(rois, minlength=100).tolist()}")


def build_regional_table(vol, affine, cents) -> np.ndarray:
    band = _band_mask(vol)
    coords = np.argwhere(band).astype(np.float32)
    vals = vol[band]
    sums = np.zeros(100, np.float64)
    cnts = np.zeros(100, np.int64)
    for s in range(0, len(coords), 200_000):
        mm = coords[s:s + 200_000] @ affine[:3, :3].T + affine[:3, 3]
        d = ((mm[:, None, :] - cents[None]) ** 2).sum(-1)
        a = d.argmin(1)
        np.add.at(sums, a, vals[s:s + 200_000])
        np.add.at(cnts, a, 1)
    table = (sums / np.maximum(cnts, 1)).astype(np.float32)
    np.save(OUT / "regional_table.npy", table)
    (OUT / "regional_table_meta.json").write_text(json.dumps({
        "definition": "mean normalized BigBrain intensity of cortical "
                      "boundary-band voxels per Schaefer-100 region "
                      "(nearest-centroid assignment); monotone proxy for "
                      "regional cell density, used rank-wise (Spearman)",
        "voxel_counts": cnts.tolist(),
        "n_band_voxels": int(len(coords)),
    }, indent=2))
    print(f"[prep] regional_table: {int((cnts > 0).sum())}/100 regions covered, "
          f"median voxels/region {int(np.median(cnts))}")
    return table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cents = load_centroids()
    need_emb = not (OUT / "s1_region_emb.npy").exists()
    need_rois = not (OUT / "train_rois.npy").exists()
    need_table = not (OUT / "regional_table.npy").exists()
    if need_emb:
        build_s1_region_embeddings()
    if not (need_rois or need_table):
        print("[prep] all assets cached, done")
        return
    vol, affine = _normalized_volume()
    if need_rois:
        build_patch_rois(vol, affine, cents)
    if need_table:
        build_regional_table(vol, affine, cents)
    print("[prep] done")


if __name__ == "__main__":
    main()
