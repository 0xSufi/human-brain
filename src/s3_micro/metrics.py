"""Validation metrics for S3 micro: generated microcircuits vs held-out H01
crops. Frozen thresholds (configs/thresholds.yaml):

- synapse density relative error <= 0.25
- excitatory/inhibitory ratio absolute error <= 0.05
- directed triad-motif distribution TVD <= 0.15
- synaptic weight distribution KS <= 0.20

Triad motif distribution: standard directed triad census restricted to the 13
non-empty (connected) triad isomorphism classes, counts pooled over crops and
normalized. The null triad 003 is excluded since it is not a motif; the
16-class census TVD is reported alongside in extras.
"""
import networkx as nx
import numpy as np
from scipy.stats import ks_2samp

TRIAD_CLASSES_16 = [
    "003", "012", "102", "021D", "021U", "021C", "111D", "111U",
    "030T", "030C", "201", "120D", "120U", "120C", "210", "300",
]
TRIAD_CLASSES_13 = TRIAD_CLASSES_16[1:]


def _triad_lut():
    """Map a 6-bit pattern (ab,ba,ac,ca,bc,cb) of a 3-node directed subgraph
    to its index in TRIAD_CLASSES_16, using networkx as ground truth."""
    lut = np.zeros(64, dtype=np.int64)
    for code in range(64):
        g = nx.DiGraph()
        g.add_nodes_from(range(3))
        pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
        for b, (i, j) in enumerate(pairs):
            if code >> b & 1:
                g.add_edge(i, j)
        census = nx.triadic_census(g)
        for k, name in enumerate(TRIAD_CLASSES_16):
            if census[name]:
                lut[code] = k
                break
    return lut


_LUT = _triad_lut()


def adjacency(crop):
    """Boolean simple-digraph adjacency of a crop."""
    n = len(crop["node_pos"])
    A = np.zeros((n, n), dtype=bool)
    if len(crop["pre"]):
        A[crop["pre"], crop["post"]] = True
    np.fill_diagonal(A, False)
    return A


def triad_counts(crops, n_samples=4000, seed=0):
    """Pooled sampled 16-class directed triad census over crop dicts.

    networkx's exact triadic_census is too slow for hundreds of dense graphs;
    sample `n_samples` node triples per crop and classify via the LUT.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros(16, dtype=np.int64)
    for crop in crops:
        n = len(crop["node_pos"])
        if n < 3:
            continue
        A = adjacency(crop)
        k = min(n_samples, n * (n - 1) * (n - 2))
        trip = rng.integers(0, n, size=(k, 3))
        ok = (trip[:, 0] != trip[:, 1]) & (trip[:, 0] != trip[:, 2]) & \
             (trip[:, 1] != trip[:, 2])
        trip = trip[ok]
        a, b, c = trip[:, 0], trip[:, 1], trip[:, 2]
        codes = (A[a, b].astype(np.int64) + (A[b, a].astype(np.int64) << 1)
                 + (A[a, c].astype(np.int64) << 2)
                 + (A[c, a].astype(np.int64) << 3)
                 + (A[b, c].astype(np.int64) << 4)
                 + (A[c, b].astype(np.int64) << 5))
        total += np.bincount(_LUT[codes], minlength=16)
    return total


def _tvd(p, q):
    p = p / p.sum()
    q = q / q.sum()
    return 0.5 * float(np.abs(p - q).sum())


def compute_metrics(gen_crops, ref_crops, max_ks_samples=300_000, seed=0):
    rng = np.random.default_rng(seed)

    def all_types(crops):
        return np.concatenate([np.concatenate([c["etype"], c["bg_etype"]])
                               for c in crops])

    def all_sizes(crops):
        return np.concatenate([np.concatenate([c["size"], c["bg_size"]])
                               for c in crops])

    # 1. synapse density (synapses / um^3), mean over crops; graph +
    # background synapses both count.
    d_gen = np.array([(len(c["etype"]) + len(c["bg_etype"])) / c["volume"]
                      for c in gen_crops])
    d_ref = np.array([(len(c["etype"]) + len(c["bg_etype"])) / c["volume"]
                      for c in ref_crops])
    density_rel_err = abs(d_gen.mean() - d_ref.mean()) / d_ref.mean()

    # 2. E/I ratio, pooled (etype: 1 = excitatory, 0 = inhibitory)
    e_gen = all_types(gen_crops)
    e_ref = all_types(ref_crops)
    ei_gen = (e_gen == 1).sum() / max((e_gen == 0).sum(), 1)
    ei_ref = (e_ref == 1).sum() / max((e_ref == 0).sum(), 1)
    ei_abs_err = abs(ei_gen - ei_ref)

    # 3. triad motif TVD (13 connected classes), on the circuit graph
    cg = triad_counts(gen_crops, seed=seed)
    cr = triad_counts(ref_crops, seed=seed)
    motif_tvd = _tvd(cg[1:], cr[1:])
    motif_tvd_16 = _tvd(cg, cr)

    # 4. weight KS (per-synapse size proxy), graph + background
    w_gen = all_sizes(gen_crops)
    w_ref = all_sizes(ref_crops)
    if len(w_gen) > max_ks_samples:
        w_gen = rng.choice(w_gen, max_ks_samples, replace=False)
    if len(w_ref) > max_ks_samples:
        w_ref = rng.choice(w_ref, max_ks_samples, replace=False)
    weight_ks = float(ks_2samp(w_gen, w_ref).statistic)

    return {
        "synapse_density_rel_err": float(density_rel_err),
        "ei_ratio_abs_err": float(ei_abs_err),
        "motif_tvd": float(motif_tvd),
        "weight_ks": float(weight_ks),
    }, {
        "motif_tvd_16class": float(motif_tvd_16),
        "density_gen": float(d_gen.mean()),
        "density_ref": float(d_ref.mean()),
        "ei_gen": float(ei_gen),
        "ei_ref": float(ei_ref),
        "n_gen_crops": len(gen_crops),
        "n_ref_crops": len(ref_crops),
    }
