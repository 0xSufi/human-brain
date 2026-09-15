"""BigBrain regional table for v2 part1 (query-time conditioning source).

Downloads (cached in data/raw/s6/):
- BigBrainRelease.2015 3D classified volume, MNI-ICBM152 space, 400 um
  (full_cls_400um_2009b_sym.nii.gz, 4.2 MB). Label semantics, verified
  empirically: 1 = BACKGROUND (bounding-box corners outside the brain are
  all 1; there are no zero voxels; label 1 dominates the global histogram),
  2 = cell bodies / grey matter (label 2 dominates at Schaefer-100 cortical
  centroids). Density = P(label==2 | tissue), tissue = voxels > 1.
- Schaefer-100 (7 networks) MNI152 2 mm parcellation + parcel names
  (ThomasYeoLab/CBIG GitHub, CC-BY-4.0).

For each Schaefer parcel: cell-body voxel fraction (density proxy) over the
parcel's voxels in the classified volume (nearest-neighbor resample of the
atlas into the cls grid via the affines).

Laminar profile substitution (documented): neither the BigBrain classified
volume nor any openly downloadable (no-EBRAINS-login) Julich-Brain product
provides per-region cortical-layer density labels, so each region's laminar
profile is substituted with the canonical H01 laminar profile (mean smoothed
profile over H01 train crops), scaled by the region's density. The Wagstyl
2020 BigBrain layer surfaces (Layer_Segmentation/3D_Surfaces/PLoSBiology2020)
are a possible future upgrade.

Output: data/interim/s6/regional_table.npy + regional_table.json.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw" / "s6"
OUT_NPY = ROOT / "data" / "interim" / "s6" / "regional_table.npy"
OUT_JSON = ROOT / "data" / "interim" / "s6" / "regional_table.json"

CLS_URL = ("https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/"
           "3D_Classified_Volumes/MNI-ICBM152_Space/nii/"
           "full_cls_400um_2009b_sym.nii.gz")
ATL_BASE = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
            "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
            "Parcellations/MNI/")
ATL_URL = ATL_BASE + "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
NAMES_URL = (ATL_BASE + "Centroid_coordinates/"
             "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm."
             "Centroid_RAS.csv")

CELL_LABEL = 2   # empirically verified: 1 = background, 2 = cell bodies
TISSUE_MIN = 2   # tissue = voxels with label > 1 (i.e. not background)
TABLE_VERSION = 2  # v1 (buggy): label 1 used as cell bodies
MIN_PARCEL_VOX = 20


def _download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    print(f"[bb] downloading {url}", flush=True)
    urllib.request.urlretrieve(url, path)
    return path


def parcel_names(path):
    names = {}
    with open(path) as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) >= 2 and parts[0].strip().isdigit():
                names[int(parts[0])] = parts[1].strip()
    return names


def build():
    import nibabel as nib
    cls_path = _download(CLS_URL, RAW / "full_cls_400um_2009b_sym.nii.gz")
    atl_path = _download(ATL_URL, RAW / "schaefer100_7net_2mm.nii.gz")
    names_path = _download(NAMES_URL, RAW / "schaefer100_names.csv")

    cls_img = nib.load(str(cls_path))
    cls = np.asanyarray(cls_img.dataobj)
    labels, lcounts = np.unique(cls, return_counts=True)
    print(f"[bb] cls shape={cls.shape} labels="
          f"{dict(zip(labels.tolist(), lcounts.tolist()))}", flush=True)
    atl_img = nib.load(str(atl_path))
    atl = np.asanyarray(atl_img.dataobj).astype(np.int32)
    print(f"[bb] atlas shape={atl.shape} max={atl.max()}", flush=True)

    # resample atlas (2mm grid) into the cls grid, nearest neighbor, world mm
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in cls.shape], indexing="ij")
    vox = np.stack([ii.ravel(), jj.ravel(), kk.ravel(),
                    np.ones(ii.size)], axis=0)
    world = cls_img.affine @ vox                      # cls voxel -> world
    atl_vox = np.linalg.inv(atl_img.affine) @ world   # world -> atlas voxel
    atl_idx = np.round(atl_vox[:3]).astype(np.int32)
    valid = np.all((atl_idx >= 0) &
                   (atl_idx < np.array(atl.shape)[:, None]), axis=0)
    lab = np.zeros(ii.size, np.int32)
    lab[valid] = atl[atl_idx[0, valid], atl_idx[1, valid], atl_idx[2, valid]]
    lab = lab.reshape(cls.shape)

    names = parcel_names(names_path)
    rows = []
    for pid in range(1, int(atl.max()) + 1):
        m = lab == pid
        nvox = int(m.sum())
        if nvox < MIN_PARCEL_VOX:
            continue
        v = cls[m]
        tissue = v >= TISSUE_MIN
        frac = float((v[tissue] == CELL_LABEL).mean()) if tissue.any() \
            else 0.0
        rows.append(dict(parcel_id=pid,
                         name=names.get(pid, f"parcel_{pid:03d}"),
                         n_vox=nvox, cell_fraction=frac,
                         tissue_fraction=float(tissue.mean())))
    print(f"[bb] {len(rows)} parcels with >= {MIN_PARCEL_VOX} vox", flush=True)
    fracs = np.array([r["cell_fraction"] for r in rows])
    print(f"[bb] cell fraction: min={fracs.min():.3f} med="
          f"{np.median(fracs):.3f} max={fracs.max():.3f}", flush=True)

    OUT_NPY.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array([(r["parcel_id"], r["cell_fraction"], r["tissue_fraction"])
                    for r in rows],
                   dtype=[("parcel_id", "<i4"), ("cell_fraction", "<f8"),
                          ("tissue_fraction", "<f8")])
    np.save(OUT_NPY, arr)
    payload = {
        "source": {
            "classified_volume": CLS_URL,
            "atlas": ATL_URL,
            "parcel_names": NAMES_URL,
            "labels": "1=background, 2=cell bodies; source: empirical "
                      "verification (bbox corners outside brain are all "
                      "label 1, no zero voxels, label 1 dominates the "
                      "global histogram; label 2 dominates at Schaefer-100 "
                      "cortical centroids)",
            "cell_label": CELL_LABEL,
            "tissue_min_label": TISSUE_MIN,
            "table_version": TABLE_VERSION,
            "cell_fraction_def": "P(label==2 | tissue), tissue = label > 1",
            "label_histogram": {int(l): int(c)
                                for l, c in zip(labels, lcounts)},
        },
        "laminar_profile": "substituted: canonical H01 6-layer profile "
                           "(no open layer labels for BigBrain without "
                           "EBRAINS login); applied in run_part1.py",
        "regions": [{**r, "laminar_profile": None} for r in rows],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[bb] wrote {OUT_NPY} + {OUT_JSON}", flush=True)
    return rows


def load():
    if OUT_NPY.exists() and OUT_JSON.exists():
        meta = json.loads(OUT_JSON.read_text())
        if meta.get("source", {}).get("table_version") == TABLE_VERSION:
            return np.load(OUT_NPY), meta
        print("[bb] stale regional table (label-semantics fix) — rebuilding",
              flush=True)
    build()
    arr = np.load(OUT_NPY)
    meta = json.loads(OUT_JSON.read_text())
    return arr, meta


if __name__ == "__main__":
    build()
