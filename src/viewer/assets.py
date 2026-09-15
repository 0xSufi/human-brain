"""Asset builders for the unified neuroglancer connectome viewer.

Everything is mapped into ONE coordinate space: the voxel grid of the
BigBrain 400 µm classified volume (data/raw/s6/full_cls_400um_2009b_sym.nii.gz,
493x583x473 voxels, 0.4 mm isotropic, ICBM152 2009b symmetric, RAS).
Its affine is a pure positive diagonal (x->R, y->A, z->S), so the mapping

    voxel = (mni_mm - VOX0_MM) / 0.4        VOX0_MM = [-98.05, -134.05, -72.05]

introduces no mirroring: neuroglancer treats x/y/z with the same handedness
as the NIfTI affine. The 200 µm full8 intensity volume downsamples exactly
2x onto this grid (985->493, 1165->583, 945->473, and its voxel-0 centre at
-98.15 mm averages with voxel 1 to -98.05 mm = the cls grid origin), so the
anatomy backdrop and all annotations share one grid.

Note on conventions: neuroglancer places voxel i's centre at coordinate
i+0.5 while the NIfTI affine addresses voxel centres at integer i; all
annotations therefore sit 0.5 voxel (0.2 mm) from the nominal NIfTI centre
convention. This uniform offset is invisible at every relevant zoom level.

All geometry is produced in MNI mm first and converted to voxel coordinates
with mm_to_vox() at layer-construction time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VIZ = ROOT / "report" / "viz"
CLS_VOL = ROOT / "data" / "raw" / "s6" / "full_cls_400um_2009b_sym.nii.gz"
S2_VOL = ROOT / "data" / "raw" / "s2" / "full8_200um_2009b_sym.nii.gz"
SC_NPY = ROOT / "data" / "interim" / "s1" / "sc.npy"
NETWORKS_TXT = ROOT / "data" / "interim" / "s1" / "schaefer100_7networks.txt"
CIRCUIT_NPZ = ROOT / "report" / "chain" / "roi_058" / "circuit.npz"
S5_FIELD = ROOT / "data" / "interim" / "s5" / "serotonin_field.npy"
MACRO_CACHE = VIZ / "macro_edges.json"

VOX0_MM = np.array([-98.05, -134.05, -72.05])  # cls-volume affine translation
VOX_SIZE_MM = 0.4
GRID_SHAPE = (493, 583, 473)
ROI_CIRCUIT = 58

# Yeo 7-network canonical RGB palette
YEO7_COLORS = {
    "Vis": "#781286",
    "SomMot": "#4682b4",
    "DorsAttn": "#00760e",
    "SalVentAttn": "#c43afa",
    "Limbic": "#dcf8a4",
    "Cont": "#e69422",
    "Default": "#cd3e4e",
}
YEO7_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont",
              "Default"]


def mm_to_vox(mm: np.ndarray) -> np.ndarray:
    return (np.asarray(mm, np.float64) - VOX0_MM) / VOX_SIZE_MM


# ------------------------------------------------------------------- anatomy
ANATOMY_CACHE = ROOT / "data" / "interim" / "viewer" / "anatomy_400um.npy"


def load_anatomy() -> np.ndarray:
    """uint8 (493,583,473) grayscale anatomy: full8_200um normalized with the
    S2 pipeline's norm_lo_hi and mean-pooled 2x onto the 400um cls grid.
    Cached to data/interim/viewer/ (rebuild: delete the .npy)."""
    if ANATOMY_CACHE.exists():
        return np.load(ANATOMY_CACHE)
    import nibabel as nib

    lo, hi = np.load(ROOT / "data" / "interim" / "s2" / "norm_lo_hi.npy")
    vol = np.asanyarray(nib.load(str(S2_VOL)).dataobj)
    vol = np.clip((vol.astype(np.float32) - lo) / (hi - lo), 0, 1)
    pad = tuple((0, s % 2) for s in vol.shape)
    vol = np.pad(vol, pad)
    pooled = vol.reshape(vol.shape[0] // 2, 2, vol.shape[1] // 2, 2,
                         vol.shape[2] // 2, 2).mean(axis=(1, 3, 5))
    assert pooled.shape == GRID_SHAPE, pooled.shape
    arr = (pooled * 255).astype(np.uint8)
    ANATOMY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(ANATOMY_CACHE, arr)
    return arr


def pool3d(arr: np.ndarray, factor: int) -> np.ndarray:
    """Mean-pool a 3D array by an integer factor (pad with edge values)."""
    pad = tuple((0, (-s) % factor) for s in arr.shape)
    a = np.pad(arr.astype(np.float32), pad, mode="edge")
    out = a.reshape(a.shape[0] // factor, factor, a.shape[1] // factor,
                    factor, a.shape[2] // factor, factor).mean(axis=(1, 3, 5))
    return out.astype(arr.dtype)


# ------------------------------------------------------------------- parcels
def load_parcels():
    """Returns (cents_mm (100,3), names list[str], networks list[str])."""
    from src.s6_field.cond import prep_centroids

    cents = prep_centroids().astype(np.float64)
    lines = NETWORKS_TXT.read_text().strip().splitlines()
    names = [r.split("\t")[1].strip() for r in lines]
    assert len(names) == 100

    def network_of(name: str) -> str:
        tok = name.split("_")[2]
        for net in sorted(YEO7_COLORS, key=len, reverse=True):
            if tok.startswith(net):
                return net
        return tok

    networks = [network_of(n) for n in names]
    return cents, names, networks


def load_serotonin(networks: list[str]) -> np.ndarray:
    """Per-parcel 5-HT1a (normalized BP, [0,1]) for the Schaefer-100 parcels.

    The S5 map is parcellated on Schaefer-200; the 200 names share the same
    Yeo-7 network tokens, so each 100-parcel gets the network mean of the
    200-parcel map (documented approximation — the two resolutions do not
    nest by name).
    """
    vals = np.load(S5_FIELD)[:, 0]  # column 0 = ht1a_cumi101_bp
    meta_names = json.loads(
        (S5_FIELD.parent / "serotonin_field.json").read_text())["parcel_names"]
    by_net: dict[str, list[float]] = {}
    for nm, v in zip(meta_names, vals):
        tok = nm.split("_")[2]
        for net in sorted(YEO7_COLORS, key=len, reverse=True):
            if tok.startswith(net):
                by_net.setdefault(net, []).append(float(v))
                break
    means = {k: float(np.mean(v)) for k, v in by_net.items()}
    return np.array([means[n] for n in networks])


# ------------------------------------------------------------ macro edges
def build_macro_cache() -> dict:
    """Route the top-200 measured-SC edges on HCP-842 streamlines (reusing
    src/s6_field/visualize_fibers.py) and cache polylines (MNI mm) to JSON."""
    from src.s6_field import visualize_fibers as vf

    cents, _, _ = load_parcels()
    sc = np.load(SC_NPY)
    M = np.log1p(sc[:40].mean(0))
    ii, jj, w = vf.top_edges(M)
    edges = np.column_stack((ii, jj))

    print("[viewer] loading HCP-842 atlas for edge routing ...", flush=True)
    pts, sid, pos, streams = vf.load_atlas()
    print(f"[viewer] {len(streams)} streamlines", flush=True)

    # pass 1: estimate 2009a(asym) -> 2009b(sym) translation, as in vf.main
    shift = np.zeros(3)
    m0, _ = vf.route_edges(cents, edges, pts, sid, pos)
    if (m0 >= 0).any():
        offs = []
        for e, (a, b) in enumerate(edges):
            if m0[e] < 0:
                continue
            sl = streams[m0[e]]
            ia = int(np.argmin(np.linalg.norm(sl - cents[a], axis=1)))
            ib = int(np.argmin(np.linalg.norm(sl - cents[b], axis=1)))
            offs += [cents[a] - sl[ia], cents[b] - sl[ib]]
        est = np.mean(offs, axis=0)
        if np.linalg.norm(est) > 0.5:
            shift = est
        print(f"[viewer] atlas->2009b shift [{est[0]:+.2f}, {est[1]:+.2f}, "
              f"{est[2]:+.2f}] mm ({'applied' if shift.any() else 'ignored'})",
              flush=True)

    match, dist = vf.route_edges(cents, edges, pts + shift.astype(np.float32),
                                 sid, pos)
    geoms = vf.edge_geometries(cents, edges, match, streams, shift)
    n_ok = int((match >= 0).sum())
    print(f"[viewer] routed {n_ok}/{len(edges)} edges on real streamlines; "
          f"mean endpoint distance {float(np.nanmean(dist)):.2f} mm",
          flush=True)

    payload = {
        "edges": edges.tolist(),
        "weights": [float(x) for x in w],
        "matched": [bool(m >= 0) for m in match],
        "shift_mm": [float(x) for x in shift],
        "polylines_mm": [g.astype(float).tolist() for g in geoms],
    }
    VIZ.mkdir(parents=True, exist_ok=True)
    MACRO_CACHE.write_text(json.dumps(payload))
    print(f"[viewer] cached routed edges -> {MACRO_CACHE}", flush=True)
    return payload


def load_macro_edges() -> dict:
    if not MACRO_CACHE.exists():
        return build_macro_cache()
    return json.loads(MACRO_CACHE.read_text())


# -------------------------------------------------------------- microcircuit
def load_circuit() -> dict:
    """circuit.npz plus per-cell E/I class (majority of outgoing etype, same
    rule as src/s6_field/skin_morphologies.py::cell_classes)."""
    from src.s6_field.skin_morphologies import cell_classes

    c = dict(np.load(CIRCUIT_NPZ))
    c["is_exc"] = cell_classes(c)
    return c


def circuit_to_mm(c: dict, cents_mm: np.ndarray) -> np.ndarray:
    """True-scale placement: circuit box centred on the ROI_CIRCUIT parcel
    centroid, µm -> mm."""
    origin = cents_mm[ROI_CIRCUIT] - c["box"] * 1e-3 / 2.0
    return origin  # pos_mm = origin + pos_um * 1e-3


def load_morph_segments(c: dict, n_cells: int = 150,
                        display_nodes: int = 200, seed: int = 20260914):
    """Skin ~n_cells of the circuit with H01 morphologies (reusing
    skin_morphologies loaders) and return per-class segment endpoint pairs
    in circuit-µm coordinates.

    Returns list of (segments (M,2,3) float32, excitatory bool).
    """
    from src.s6_field import skin_morphologies as sm

    rng = np.random.default_rng(seed)
    morphs, _ = sm.load_morphologies()
    cls = {cid: ("E" if m["label"] in sm.EXC_LABELS else
                 "I" if m["label"] in sm.INH_LABELS else "?")
           for cid, m in morphs.items()}

    is_exc = c["is_exc"]
    exc_ids, inh_ids = np.where(is_exc)[0], np.where(~is_exc)[0]
    n_exc = min(len(exc_ids), round(n_cells * len(exc_ids) / len(is_exc)))
    ids = np.sort(np.concatenate([
        rng.choice(exc_ids, n_exc, replace=False),
        rng.choice(inh_ids, n_cells - n_exc, replace=False)]))
    skinned = sm.skin_circuit(c, morphs, cls, ids, rng, display_nodes)

    out = []
    for i, s in skinned.items():
        P = s["disp"]
        segs = np.stack([P[s["segs"][:, 0]], P[s["segs"][:, 1]]], axis=1)
        out.append((segs.astype(np.float32), bool(s["exc"])))
    return out
