"""Parse H01 c3 synapse export Avro shards into a compact synapse table,
then build microcircuit crops (node/edge graphs) with a fixed train/val split.

Data notes (documented choices):
- The export's `neuron_id` fields are the agglomerated c3 cell ids (verified:
  the 104 proofread-neuron root ids appear in these fields).
- Synapse `location` is in the c3 voxel grid: x,y at 8 nm, z at 33 nm
  (per the precomputed layer info). Converted to micrometres here.
- `contact_area` is null throughout the export, so the per-synapse weight
  proxy is the synapse bounding-box volume in um^3 (scales with PSD area).
- The export shards are spatially shuffled samples of the whole volume, so
  complete local microcircuits require parsing ALL shards.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data" / "raw" / "s3"
INTERIM = ROOT / "data" / "interim" / "s3"

NM_PER_VOX = np.array([8.0, 8.0, 33.0])  # x, y, z

SYN_DTYPE = np.dtype([
    ("pre", "<u8"), ("post", "<u8"),
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),   # um
    ("type", "u1"),                              # raw export type (1/2)
    ("size", "<f4"),                             # bbox volume, um^3
    ("conf", "<f4"),
])


def parse_shard(path: Path) -> np.ndarray:
    from fastavro import reader
    rows = []
    with open(path, "rb") as f:
        for rec in reader(f):
            pre = rec["pre_synaptic_site"].get("neuron_id")
            post = rec["post_synaptic_partner"].get("neuron_id")
            if pre is None or post is None:
                continue
            loc = rec["location"]
            bb = rec.get("bounding_box") or {}
            size = bb.get("size") or {}
            sx, sy, sz = size.get("x"), size.get("y"), size.get("z")
            vol = (sx or 0) * (sy or 0) * (sz or 0) * np.prod(NM_PER_VOX) / 1e9
            rows.append((pre, post,
                         loc["x"] * 8e-3, loc["y"] * 8e-3, loc["z"] * 33e-3,
                         rec["type"], vol, rec.get("confidence") or 0.0))
    return np.array(rows, dtype=SYN_DTYPE)


def parse_all(out_path: Path, max_workers: int = 16) -> np.ndarray:
    from concurrent.futures import ProcessPoolExecutor
    shards = sorted(p for p in RAW.glob("export*")
                    if not p.name.endswith((".json", ".part")))
    assert shards, "no export shards found in data/raw/s3"
    parts = [None] * len(shards)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for i, arr in zip(range(len(shards)),
                          ex.map(parse_shard, shards, chunksize=1)):
            parts[i] = arr
            print(f"  parsed {shards[i].name}: {len(arr)} synapses", flush=True)
    syn = np.concatenate(parts)
    syn = syn[syn["pre"] > 0]
    syn = syn[syn["post"] > 0]
    INTERIM.mkdir(parents=True, exist_ok=True)
    np.save(out_path, syn)
    return syn


def load_synapses() -> np.ndarray:
    out = INTERIM / "synapses.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    return parse_all(out)


# ---------------------------------------------------------------- crops ----

CROP_SIDE_UM = 60.0
MIN_CELLS = 20
MIN_SYN = 2000
MIN_CELL_SYN = 5   # cells with >=5 in-crop synapses become graph nodes
SEED = 20260914


def build_crops(syn: np.ndarray, out_path: Path,
                side: float = CROP_SIDE_UM):
    """Grid the volume into `side`-um cubes (2 slabs across the 170um z),
    keep crops inside well-sampled tissue, split train/val with SEED."""
    # Resolve the E/I mapping of the raw export "type" field: the paper
    # (Shapson-Coe et al. 2024) reports 74.2% excitatory synapses, so the raw
    # type whose global fraction is closest to 0.742 is excitatory.
    t1_frac = float((syn["type"] == 1).mean())
    exc_type = 1 if abs(t1_frac - 0.742) < abs((1 - t1_frac) - 0.742) else 2
    print(f"  raw type fractions: type1={t1_frac:.3f} -> excitatory=type{exc_type}")

    x, y, z = syn["x"], syn["y"], syn["z"]
    # tissue occupancy on a coarse x-y grid
    occ_res = 20.0
    ox = np.floor(x / occ_res).astype(np.int64)
    oy = np.floor(y / occ_res).astype(np.int64)
    okey = ox * 100_003 + oy
    ukey, ucnt = np.unique(okey, return_counts=True)
    med = np.median(ucnt)
    occ_arr = np.isin(okey, ukey[ucnt > 0.25 * med])

    x0, y0 = np.floor(x.min() / side) * side, np.floor(y.min() / side) * side
    z_lo, z_hi = z.min(), z.max()
    nz_slabs = max(1, int(round((z_hi - z_lo) / side)))
    z_edges = np.linspace(z_lo, z_hi, nz_slabs + 1)
    nx = int(np.ceil((x.max() - x0) / side))
    ny = int(np.ceil((y.max() - y0) / side))

    cx = np.floor((x - x0) / side).astype(np.int64)
    cy = np.floor((y - y0) / side).astype(np.int64)
    czi = np.clip(np.searchsorted(z_edges, z, side="right") - 1, 0, nz_slabs - 1)
    crop_id = (cx * ny + cy) * nz_slabs + czi
    n_crops = nx * ny * nz_slabs

    # per-crop occupancy: fraction of 20um x-y columns occupied
    crops = {}
    order = np.argsort(crop_id, kind="stable")
    cid_sorted = crop_id[order]
    bounds = np.searchsorted(cid_sorted, np.arange(n_crops + 1))

    for cid in range(n_crops):
        lo, hi = bounds[cid], bounds[cid + 1]
        if hi - lo < MIN_SYN:
            continue
        idx = order[lo:hi]
        if occ_arr[idx].mean() < 0.9:
            continue
        crops[cid] = idx

    keys = sorted(crops)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(keys))
    n_val = max(1, int(round(0.17 * len(keys))))
    val_set = set(perm[:n_val].tolist())

    tables = {"train": [], "val": []}
    slab_h = float((z_hi - z_lo) / nz_slabs)
    for rank, cid in enumerate(keys):
        split = "val" if rank in val_set else "train"
        tab = build_crop_table(syn, crops[cid], cid, side, slab_h)
        if len(tab["node_pos"]) < MIN_CELLS:
            continue
        czi = cid % nz_slabs
        cy = (cid // nz_slabs) % ny
        cx = cid // (nz_slabs * ny)
        tab["origin"] = np.array([x0 + cx * side, y0 + cy * side,
                                  z_edges[czi]], dtype=np.float32)
        tab["etype"] = (tab["etype"] == exc_type).astype(np.uint8)  # 1=E, 0=I
        tab["bg_etype"] = (tab["bg_etype"] == exc_type).astype(np.uint8)
        tables[split].append(tab)
    np.savez(out_path,
             train=np.array(tables["train"], dtype=object),
             val=np.array(tables["val"], dtype=object),
             side=side, exc_type=exc_type,
             box=np.array([side, side, slab_h], dtype=np.float32))
    return tables


def build_crop_table(syn, idx, cid, side, slab_h):
    """One crop -> node/edge graph + background synapse pool.

    Nodes are cells with >= MIN_CELL_SYN synapses inside the crop (the c3
    segmentation is deliberately over-split, so most fragments carry a single
    in-crop synapse and are not identifiable cells). Synapses between two
    nodes form the circuit graph; synapses touching at least one non-node
    fragment form the "background" pool (passing fibers of passage), which is
    still counted for density / E/I / weight metrics. Generated crops follow
    exactly the same convention.
    """
    vol = float(side * side * slab_h)
    box = np.array([side, side, slab_h], dtype=np.float32)
    empty = {"cid": cid, "node_pos": np.zeros((0, 3), np.float32),
             "pre": np.zeros(0, np.int32), "post": np.zeros(0, np.int32),
             "etype": np.zeros(0, np.uint8), "size": np.zeros(0, np.float32),
             "bg_etype": np.zeros(0, np.uint8), "bg_size": np.zeros(0, np.float32),
             "volume": vol, "box": box}
    s = syn[idx]
    both = np.concatenate([s["pre"], s["post"]])
    cells, cnt_all = np.unique(both, return_counts=True)
    keep_cells = cells[cnt_all >= MIN_CELL_SYN]
    if len(keep_cells) < MIN_CELLS:
        return empty
    mpre = np.isin(s["pre"], keep_cells)
    mpost = np.isin(s["post"], keep_cells)
    g = mpre & mpost
    sg, sb = s[g], s[~g]
    # node positions: centroid of all in-crop synapses of each kept cell
    kc, inv_all = np.unique(both, return_inverse=True)
    P = np.stack([s["x"], s["y"], s["z"]], axis=1)
    pos_sum = np.zeros((len(kc), 3))
    np.add.at(pos_sum, inv_all[:len(s)], P)
    np.add.at(pos_sum, inv_all[len(s):], P)
    cntc = np.bincount(inv_all, minlength=len(kc)).astype(np.float32)
    keep_mask = np.isin(kc, keep_cells)
    kept = kc[keep_mask]
    pos_all = pos_sum / np.maximum(cntc, 1)[:, None]
    pos_kept = pos_all[keep_mask]
    # remap graph synapses to local node indices (kept is sorted)
    loc_pre = np.searchsorted(kept, sg["pre"])
    loc_post = np.searchsorted(kept, sg["post"])
    return {
        "cid": cid,
        "node_pos": pos_kept.astype(np.float32),
        "pre": loc_pre.astype(np.int32),
        "post": loc_post.astype(np.int32),
        "etype": sg["type"].astype(np.uint8),
        "size": sg["size"].astype(np.float32),
        "bg_etype": sb["type"].astype(np.uint8),
        "bg_size": sb["size"].astype(np.float32),
        "volume": vol,
        "box": box,
    }


def load_crops():
    out = INTERIM / "crops.npz"
    if out.exists():
        d = np.load(out, allow_pickle=True)
        return {"train": d["train"], "val": d["val"], "side": float(d["side"]),
                "box": d["box"]}
    syn = load_synapses()
    tables = build_crops(syn, out)
    d = np.load(out, allow_pickle=True)
    return {"train": d["train"], "val": d["val"], "side": float(d["side"]),
            "box": d["box"]}


if __name__ == "__main__":
    crops = load_crops()
    ntr, nva = len(crops["train"]), len(crops["val"])
    nsyn_tr = sum(len(c["etype"]) for c in crops["train"])
    nsyn_va = sum(len(c["etype"]) for c in crops["val"])
    print(f"crops: {ntr} train / {nva} val; synapses {nsyn_tr} / {nsyn_va}")
