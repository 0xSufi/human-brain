"""Dataset construction for S4 dynamics.

Sources (both open, no auth):
  1. MICrONS functional-connectomics release (Ding et al. 2025, Nature,
     doi:10.1038/s41586-025-08840-3), public bossdb-open-data S3:
     node_data_v1.pkl — per-unit rows; `in_vivo_mean_resp` is the
     trial-averaged in vivo two-photon calcium response to 120
     natural-movie clips for each EM-coregistered functional unit.
  2. Zenodo 16744240 — connectome of the MICrONS mm3 volume (v1412):
     microns_mm3_connectome_v1412.h5 (50,948 neurons, 7.46M condensed
     edges, cell types, soma positions).

Units are matched to connectome vertices by soma position (<=500 nm).
One graph sample: nodes = matched functional units sharing the same
120-clip stimulus axis; edges = direct connectome synapses among units +
partner-profile coupling edges; node features from both sources.
"""
from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _install_pandas1_pickle_shim() -> None:
    """The release pickles were written with pandas 1.x, whose
    pandas.core.indexes.numeric module no longer exists in pandas 2.x."""
    if "pandas.core.indexes.numeric" in sys.modules:
        return

    class Int64Index(pd.Index):
        def __new__(cls, data=None, dtype=None, copy=False, name=None):
            return pd.Index(np.asarray(data, dtype="int64")
                            if data is not None else None, name=name)

    class Float64Index(pd.Index):
        def __new__(cls, data=None, dtype=None, copy=False, name=None):
            return pd.Index(np.asarray(data, dtype="float64")
                            if data is not None else None, name=name)

    class UInt64Index(pd.Index):
        def __new__(cls, data=None, dtype=None, copy=False, name=None):
            return pd.Index(np.asarray(data, dtype="uint64")
                            if data is not None else None, name=name)

    mod = types.ModuleType("pandas.core.indexes.numeric")
    mod.Int64Index = Int64Index
    mod.Float64Index = Float64Index
    mod.UInt64Index = UInt64Index
    sys.modules["pandas.core.indexes.numeric"] = mod

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "s4"
INTERIM = ROOT / "data" / "interim" / "s4"

NODE_URL = ("https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/"
            "functional_data/functional_connectomics/node_and_edge_properties/"
            "v1/node_data_v1.pkl")
EDGE_URL = ("https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/"
            "functional_data/functional_connectomics/node_and_edge_properties/"
            "v1/edge_data_v1.pkl")
README_URL = ("https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/"
              "functional_data/functional_connectomics/node_and_edge_properties/"
              "v1/readme_v1.md")
CONNECTOME_URL = ("https://zenodo.org/api/records/16744240/files/"
                  "microns_mm3_connectome_v1412.h5/content")

SEED = 20260914
TRAIN_FRAC_TIME = 0.70     # contiguous clip split
CTX_FRAC_UNITS = 0.70      # fraction of units used as observed context


def download_raw() -> None:
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for url, name in [(NODE_URL, "node_data_v1.pkl"),
                      (EDGE_URL, "edge_data_v1.pkl"),
                      (README_URL, "readme_v1.md"),
                      (CONNECTOME_URL, "microns_mm3_connectome_v1412.h5")]:
        dst = RAW / name
        if not dst.exists():
            print(f"[s4] downloading {name} ...")
            urllib.request.urlretrieve(url, dst)


def _load_pickle(path: Path) -> pd.DataFrame:
    _install_pandas1_pickle_shim()
    with open(path, "rb") as f:
        return pickle.load(f)


def _trace_array(resp, min_len: int) -> np.ndarray | None:
    """Return float32 1-D trace trimmed to min_len, or None if unusable."""
    if resp is None:
        return None
    a = np.asarray(resp, dtype=np.float32).ravel()
    if a.ndim != 1 or a.size < min_len or not np.isfinite(a).all():
        return None
    return a[:min_len]


CONNECTOME_H5 = RAW / "microns_mm3_connectome_v1412.h5"
COUPLING_TOPK = 30        # coupling edges kept per unit
MATCH_MAX_NM = 500.0      # max nucleus<->vertex match distance


def _connectome_match(nodes: pd.DataFrame):
    """Match functional units to connectome vertices by soma position.

    Returns (vertex_of_unit int64 [n_units], vertex_props DataFrame,
    condensed edges DataFrame with row/col vertex indices + count).
    """
    import scipy.spatial as spat
    with pd.HDFStore(CONNECTOME_H5, "r") as st:
        vp = st["connectivity/condensed/vertex_properties"]
        ei = st["connectivity/condensed/edge_indices"]
        ed = st["connectivity/condensed/edges"]
    edges_c = ei.join(ed)  # row, col, count
    q = nodes[["nucleus_x", "nucleus_y", "nucleus_z"]].to_numpy(float)
    p = vp[["x_nm", "y_nm", "z_nm"]].to_numpy(float)
    d, j = spat.cKDTree(p).query(q)
    vertex_of = np.where(d <= MATCH_MAX_NM, j, -1).astype(np.int64)
    return vertex_of, vp, edges_c


def build_dataset(verbose: bool = True) -> Path:
    """Build one graph over all EM-coregistered functional units.

    The 120 natural-movie clips underlying `in_vivo_mean_resp` are the same
    stimulus battery across scans (Ding et al. compute signal correlations
    for cross-scan, cross-area pairs), so all units share one clip axis and
    the EM graph connects them across scans.

    Two edge relations, both real EM wiring:
      1. direct: condensed connectome synaptic edges between matched units
      2. coupling: top-K cosine overlap of synaptic-partner profiles
         (shared pre/post partners in the full mm3 connectome)
    Cached to data/interim/s4/dataset.pt.
    """
    INTERIM.mkdir(parents=True, exist_ok=True)
    out = INTERIM / "dataset.pt"
    if out.exists():
        return out

    import scipy.sparse as sp
    import scipy.sparse.csgraph as csg

    nodes = _load_pickle(RAW / "node_data_v1.pkl")
    nodes = nodes[nodes["in_vivo_mean_resp"].notna()].copy().reset_index(
        drop=True)

    vertex_of, vp, edges_c = _connectome_match(nodes)
    matched = vertex_of >= 0
    print(f"[s4] matched {matched.sum()}/{len(nodes)} units to connectome "
          f"vertices (<= {MATCH_MAX_NM:.0f} nm)")

    # ---- partner-profile coupling among matched units
    func_v = np.sort(np.unique(vertex_of[matched]))
    m = len(func_v)

    def to_compact(arr):  # vertex id -> compact idx; arr must be in func_v
        return np.searchsorted(func_v, arr).astype(np.int64)

    er = edges_c["row"].to_numpy()
    ec = edges_c["col"].to_numpy()
    ew_c = np.log1p(edges_c["count"].to_numpy(np.float64))
    row_in = np.isin(er, func_v)
    col_in = np.isin(ec, func_v)
    # F_out[u, v] = weight of u->v synapses (u functional), F_in[u, v] = v->u
    fo = sp.coo_matrix((ew_c[row_in], (to_compact(er[row_in]), ec[row_in])),
                       shape=(m, len(vp))).tocsr()
    fi = sp.coo_matrix((ew_c[col_in], (to_compact(ec[col_in]), er[col_in])),
                       shape=(m, len(vp))).tocsr()
    F = sp.hstack([fo, fi]).tocsr().astype(np.float32)  # [m, 2*V]
    norms = np.sqrt(F.multiply(F).sum(axis=1)).A.ravel() + 1e-6
    Fn = F.multiply(1 / norms[:, None]).tocsr()
    C = (Fn @ Fn.T).toarray()                            # [m, m] cosine
    np.fill_diagonal(C, 0.0)
    # top-K coupling partners per unit
    kth = np.minimum(COUPLING_TOPK, m - 1)
    thr = np.partition(C, m - 1 - kth, axis=1)[:, m - 1 - kth]
    ci, cj = np.where(C >= np.maximum(thr[:, None], 1e-3))
    cv = C[ci, cj].astype(np.float32)

    # unit -> compact vertex idx (-1 if unmatched)
    unit_compact = np.full(len(nodes), -1, dtype=np.int64)
    unit_compact[matched] = to_compact(vertex_of[matched])

    # ---- direct edges among functional units (from the full connectome)
    both = row_in & col_in
    di, dj, dv = to_compact(er[both]), to_compact(ec[both]), \
        ew_c[both].astype(np.float32)

    # ---- restrict to largest weakly connected component of coupling graph
    adj = sp.coo_matrix((np.ones(len(ci)), (ci, cj)), shape=(m, m))
    ncomp, lab = csg.connected_components(adj + adj.T, directed=False)
    big = np.where(lab == np.bincount(lab).argmax())[0]
    keep_compact = np.zeros(m, bool)
    keep_compact[big] = True

    keep_units = matched & keep_compact[unit_compact.clip(min=0)]
    nodes = nodes[keep_units].reset_index(drop=True)
    compact_kept = unit_compact[keep_units]
    new_idx = np.full(m, -1, dtype=np.int64)
    new_idx[compact_kept] = np.arange(len(compact_kept))
    n = len(nodes)

    def remap_edges(ii, jj, vv):
        ri, rj = new_idx[ii], new_idx[jj]
        ok = (ri >= 0) & (rj >= 0)
        return np.stack([ri[ok], rj[ok]]), vv[ok]

    dir_ei, dir_ew = remap_edges(di, dj, dv)
    cpl_ei, cpl_ew = remap_edges(ci, cj, cv)

    # ---- traces (z-scored per unit on the train window)
    min_len = int(nodes["in_vivo_mean_resp"].map(lambda r: np.asarray(r).size).min())
    y = np.stack([_trace_array(r, min_len) for r in nodes["in_vivo_mean_resp"]])
    t_train = int(min_len * TRAIN_FRAC_TIME)
    mu = y[:, :t_train].mean(axis=1, keepdims=True)
    sd = y[:, :t_train].std(axis=1, keepdims=True) + 1e-6
    y = ((y - mu) / sd).astype(np.float32)

    # ---- unit split: context (observed inputs) vs target (held out)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_ctx = int(n * CTX_FRAC_UNITS)
    ctx = np.sort(perm[:n_ctx])
    tgt = np.sort(perm[n_ctx:])
    all_ei = np.concatenate([dir_ei, cpl_ei], axis=1)
    nb = sp.coo_matrix((np.ones(all_ei.shape[1]), (all_ei[0], all_ei[1])),
                       shape=(n, n))
    nb = nb + nb.T
    has_ctx_nb = np.asarray(nb[:, ctx].sum(axis=1)).ravel() > 0
    tgt = tgt[has_ctx_nb[tgt]]

    # ---- static features
    pos = nodes[["nucleus_x", "nucleus_y", "nucleus_z"]].to_numpy(np.float32)
    pos = (pos - pos.mean(0)) / (pos.std(0) + 1e-6)
    layers = pd.get_dummies(nodes["layer"]).to_numpy(np.float32)
    areas = pd.get_dummies(nodes["brain_area"]).to_numpy(np.float32)
    vp_m = vp.iloc[vertex_of[keep_units]]
    ei_class = pd.get_dummies(vp_m["classification_system"].values
                              ).to_numpy(np.float32)
    ctypes = pd.get_dummies(vp_m["cell_type"].values).to_numpy(np.float32)
    # full-connectome degree / synapse-count statistics per unit
    v_all = vertex_of[keep_units]
    out_cnt = sp.coo_matrix((ew_c, (er, ec)), shape=(len(vp), len(vp)))
    out_deg = np.diff(out_cnt.tocsr().indptr)[v_all].astype(np.float32)
    in_deg = np.diff(out_cnt.tocsr().T.indptr)[v_all].astype(np.float32)
    out_syn = np.asarray(out_cnt.tocsr().sum(axis=1)).ravel()[v_all]
    in_syn = np.asarray(out_cnt.tocsr().sum(axis=0)).ravel()[v_all]
    degstats = np.stack([np.log1p(out_deg), np.log1p(in_deg),
                         np.log1p(out_syn), np.log1p(in_syn)], axis=1)
    stat = np.concatenate([pos, layers, areas, ei_class, ctypes, degstats],
                          axis=1).astype(np.float32)

    sample = dict(
        name="microns_funconn_v1+mm3v1412", y=torch.from_numpy(y),
        edge_sets=[(torch.from_numpy(dir_ei), torch.from_numpy(dir_ew)),
                   (torch.from_numpy(cpl_ei), torch.from_numpy(cpl_ew))],
        static=torch.from_numpy(stat),
        ctx=torch.from_numpy(ctx), tgt=torch.from_numpy(tgt),
        t_train=t_train)
    torch.save(dict(samples=[sample], seed=SEED,
                    train_frac_time=TRAIN_FRAC_TIME,
                    ctx_frac_units=CTX_FRAC_UNITS), out)
    if verbose:
        print(f"[s4] graph: {n} units, direct={dir_ei.shape[1]} edges, "
              f"coupling={cpl_ei.shape[1]} edges, T={min_len} clips, "
              f"ctx={len(ctx)}, tgt={len(tgt)}, t_train={t_train} -> {out}")
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    download_raw()
    build_dataset()
