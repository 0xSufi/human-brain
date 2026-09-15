"""fig7: macro connectome routed on REAL white-matter fiber geometry.

Edges of the top-200 structural connectome are drawn as actual streamline
polylines from dipy's HCP-842 bundle atlas (80 bundles, MNI152 2009a NLin
asym space, .trk streamlines, open download via ``fetch_bundle_atlas_hcp842``
— no credentials). Each edge (parcel i, parcel j) is assigned the atlas
streamline whose subsampled points pass within ENDPOINT_TOL mm of BOTH
parcel centroids, preferring streamlines that TERMINATE near the centroids.
Unmatched edges fall back to the bowed centroid-to-centroid curve of
visualize_connectome.py and are counted/reported.

Tolerance note: ENDPOINT_TOL is 12 mm, not a naive 8 mm. The Schaefer-100
centroids are cortical-ribbon (gray matter) volume centroids, while atlas
streamlines terminate at the white/gray matter boundary — typically 5-15 mm
inside the cortex. With 8 mm only ~8% of top edges route; at 12 mm roughly
half route on real fibers (measured on this dataset: 16/200 at 8 mm,
78/200 at 12 mm best-distance criterion). Matched edges are drawn as the
trimmed streamline segment between the two closest points, with short
straight stubs from each centroid to the streamline so edges visually
touch their nodes.

Space note: the atlas lives in MNI152 2009a NLin *asym* while the
Schaefer-100 centroids (src/s6_field/prep_cond.py::load_centroids) are in
2009b *sym*. The residual is a small (~mm) systematic offset. We estimate it
empirically as the mean (centroid - matched streamline point) vector over
all routed edge endpoints and translate the atlas points by that offset
before re-routing (single rigid translation, applied only if > 0.5 mm).

Outputs:
  report/viz/fig7_fiber_connectome.png  (measured vs generated, dpi=150)
  report/viz/fiber_connectome.html      (plotly interactive, measured panel)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# keep the ~500MB atlas download inside the project, not ~/.dipy
os.environ.setdefault(
    "DIPY_HOME", str(ROOT / "data" / "raw" / "tractography"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VIZ = ROOT / "report" / "viz"
VIZ.mkdir(parents=True, exist_ok=True)

TOP_K = 200          # edges per panel
ENDPOINT_TOL = 12.0  # mm, max centroid-to-streamline distance (see note above)
SUBSAMPLE = 5        # keep every kth point of each streamline (+ endpoints)
END_FRAC = 0.25      # closest point within this fraction of an end = "terminating"
MID_PENALTY = 3.0    # mm penalty when a closest point is mid-stream


def load_atlas():
    """All HCP-842 atlas streamlines as one subsampled point cloud.

    Returns (pts (N,3) float32, sid (N,) int64 streamline id per point,
             pos (N,) float32 fractional position along its streamline,
             streams list of full (n_k,3) arrays for drawing).
    """
    import glob
    from dipy.data import fetch_bundle_atlas_hcp842, get_bundle_atlas_hcp842
    from dipy.io.streamline import load_tractogram

    fetch_bundle_atlas_hcp842()  # no-op if already downloaded
    # returns (whole_brain_trk_path, bundles_glob_pattern)
    whole_brain, bundles_glob = get_bundle_atlas_hcp842()
    # 79 labeled bundles plus the unlabeled remainder of the whole-brain
    # atlas tractogram (duplicates with bundles are harmless for matching)
    bundle_files = sorted(glob.glob(bundles_glob)) + [whole_brain]
    assert bundle_files, "no .trk bundles found in HCP-842 atlas"

    pts, sid, pos, streams = [], [], [], []
    for bf in bundle_files:
        tg = load_tractogram(str(bf), "same", bbox_valid_check=False)
        for sl in tg.streamlines:
            if len(sl) < 2:
                continue
            k = len(streams)
            streams.append(np.asarray(sl, np.float32))
            idx = np.unique(np.r_[0:len(sl):SUBSAMPLE, len(sl) - 1])
            pts.append(sl[idx].astype(np.float32))
            sid.append(np.full(len(idx), k, np.int64))
            pos.append(idx / (len(sl) - 1.0))
    return (np.vstack(pts), np.concatenate(sid), np.concatenate(pos),
            streams)


def route_edges(cents, edges, pts, sid, pos):
    """For each edge (i, j) pick the best streamline passing within
    ENDPOINT_TOL of both centroids. Returns (match_idx, dist) per edge;
    match_idx = -1 and dist = nan for fallbacks."""
    n_sl = int(sid.max()) + 1
    order = np.argsort(sid, kind="stable")
    pts_s, sid_s, pos_s = pts[order], sid[order], pos[order]
    cuts = np.flatnonzero(np.r_[True, sid_s[1:] != sid_s[:-1]])
    end_mask = (pos_s <= END_FRAC) | (pos_s >= 1 - END_FRAC)

    match = np.full(len(edges), -1, np.int64)
    best = np.full(len(edges), np.nan, np.float32)
    for e, (a, b) in enumerate(edges):
        di = np.minimum.reduceat(
            np.linalg.norm(pts_s - cents[a], axis=1), cuts)
        dj = np.minimum.reduceat(
            np.linalg.norm(pts_s - cents[b], axis=1), cuts)
        ok = (di <= ENDPOINT_TOL) & (dj <= ENDPOINT_TOL)
        if not ok.any():
            continue
        da_end = np.linalg.norm(pts_s - cents[a], axis=1)
        db_end = np.linalg.norm(pts_s - cents[b], axis=1)
        da_end[~end_mask] = np.inf
        db_end[~end_mask] = np.inf
        endi = np.minimum.reduceat(da_end, cuts) <= di + 1e-3
        endj = np.minimum.reduceat(db_end, cuts) <= dj + 1e-3
        score = di + dj + MID_PENALTY * (~endi + ~endj)
        score[~ok] = np.inf
        s = int(np.argmin(score))
        match[e] = s
        best[e] = (di[s] + dj[s]) / 2.0
    return match, best


def bowed_curve(p0, p1, bow=0.12):
    mid = (p0 + p1) / 2
    mid = mid + bow * np.linalg.norm(p1 - p0) * mid / (np.linalg.norm(mid) + 1e-9)
    t = np.linspace(0, 1, 12)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1


def trimmed_segment(sl, pa, pb):
    """Segment of streamline `sl` between the points closest to pa and pb,
    oriented pa -> pb, with pa/pb appended as short straight stubs so the
    polyline touches both nodes."""
    ia = int(np.argmin(np.linalg.norm(sl - pa, axis=1)))
    ib = int(np.argmin(np.linalg.norm(sl - pb, axis=1)))
    lo, hi = min(ia, ib), max(ia, ib)
    seg = sl[lo:hi + 1]
    if ia > ib:
        seg = seg[::-1]
    return np.vstack([pa, seg, pb])


def edge_geometries(cents, edges, match, streams, shift):
    """Polyline per edge: trimmed real streamline (shifted) or bowed
    fallback."""
    geoms = []
    for e, (a, b) in enumerate(edges):
        if match[e] >= 0:
            geoms.append(trimmed_segment(streams[match[e]] + shift,
                                         cents[a], cents[b]))
        else:
            geoms.append(bowed_curve(cents[a], cents[b]))
    return geoms


def top_edges(M, k=TOP_K):
    M = M.copy()
    np.fill_diagonal(M, 0)
    thr = np.sort(M[np.triu_indices(len(M), 1)])[-k]
    ii, jj = np.where(np.triu(M) >= thr)
    return ii, jj, M[ii, jj]


def draw_panel(ax, cents, geoms, w, title):
    norm = plt.Normalize(w.min(), w.max())
    for g, ww in zip(geoms, w):
        ax.plot(g[:, 0], g[:, 1], g[:, 2], color=plt.cm.inferno(norm(ww)),
                lw=0.4 + 1.6 * norm(ww), alpha=0.6)
    ax.scatter(cents[:, 0], cents[:, 1], cents[:, 2], s=12, c="steelblue",
               depthshade=False)
    ax.view_init(elev=15, azim=-90)
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()


def write_html(cents, geoms, w, path, title):
    import plotly.graph_objects as go
    norm = plt.Normalize(w.min(), w.max())
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=cents[:, 0], y=cents[:, 1], z=cents[:, 2], mode="markers",
        marker=dict(size=3, color="steelblue"), name="Schaefer-100 parcels",
        hoverinfo="skip"))
    xs, ys, zs, cs = [], [], [], []
    for g, ww in zip(geoms, w):
        xs += list(g[:, 0]) + [None]
        ys += list(g[:, 1]) + [None]
        zs += list(g[:, 2]) + [None]
        cs += [float(ww)] * (len(g) + 1)
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines",
        line=dict(color=cs, colorscale="Inferno", width=2,
                  colorbar=dict(title="SC weight")),
        opacity=0.7, name="edges (real streamlines / bowed fallback)",
        hoverinfo="skip"))
    fig.update_layout(title=title, scene=dict(
        xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        aspectmode="data"))
    fig.write_html(str(path))


def main():
    from src.s6_field.cond import prep_centroids
    cents = prep_centroids().astype(np.float64)

    sc = np.load(ROOT / "data" / "interim" / "s1" / "sc.npy")
    sc_mean = np.log1p(sc[:40].mean(0))
    cache = np.load(ROOT / "checkpoints" / "s1dit" / "eval_cache.npz")
    gen_ut = cache["samples_raw_ut"][0, 0]
    gen = np.zeros((100, 100))
    gen[np.triu_indices(100, 1)] = gen_ut
    gen = np.clip(gen + gen.T, 0, None)

    mats = [("measured structural connectome (MICA-MICs, 40-subject mean)",
             sc_mean),
            ("generated connectome (S1 DiT, one synthetic subject)", gen)]

    print("loading HCP-842 bundle atlas ...", flush=True)
    pts, sid, pos, streams = load_atlas()
    print(f"  {len(streams)} streamlines, {len(pts)} subsampled points")

    all_edges = [top_edges(M) for _, M in mats]

    # pass 1: route in native atlas space, estimate 2009a->2009b offset
    shift = np.zeros(3)
    m0, d0 = route_edges(cents, np.column_stack(all_edges[0][:2]),
                         pts, sid, pos)
    if (m0 >= 0).any():
        used = streams
        offs = []
        for e, (a, b) in enumerate(np.column_stack(all_edges[0][:2])):
            if m0[e] < 0:
                continue
            sl = used[m0[e]]
            ia = np.argmin(np.linalg.norm(sl - cents[a], axis=1))
            ib = np.argmin(np.linalg.norm(sl - cents[b], axis=1))
            offs += [cents[a] - sl[ia], cents[b] - sl[ib]]
        est = np.mean(offs, axis=0)
        if np.linalg.norm(est) > 0.5:
            shift = est
        print(f"  MNI2009a(asym)->2009b(sym) translation estimate: "
              f"[{est[0]:+.2f}, {est[1]:+.2f}, {est[2]:+.2f}] mm "
              f"(|d|={np.linalg.norm(est):.2f} mm, "
              f"{'applied' if np.linalg.norm(est) > 0.5 else 'ignored'})")

    pts_r = pts + shift.astype(np.float32)

    fig = plt.figure(figsize=(18, 8))
    html_done = False
    for k, ((title, _), (ii, jj, w)) in enumerate(zip(mats, all_edges)):
        edges = np.column_stack((ii, jj))
        match, dist = route_edges(cents, edges, pts_r, sid, pos)
        geoms = edge_geometries(cents, edges, match, streams, shift)
        n_ok = int((match >= 0).sum())
        md = float(np.nanmean(dist)) if n_ok else float("nan")
        print(f"[{title.split('(')[0].strip()}] routed on real streamlines: "
              f"{n_ok}/{len(edges)}  fallback: {len(edges) - n_ok}  "
              f"mean endpoint distance: {md:.2f} mm")
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        draw_panel(ax, cents, geoms, w,
                   f"{title}\n({n_ok}/{len(edges)} edges on real fibers)")
        if not html_done:
            write_html(cents, geoms, w, VIZ / "fiber_connectome.html",
                       "Fiber connectome — " + title)
            html_done = True
    fig.suptitle("Whole-brain fiber connectome: measured vs generated "
                 "(top 200 edges routed on HCP-842 atlas streamlines, "
                 "Schaefer-100 parcels)", fontsize=13)
    fig.tight_layout()
    fig.savefig(VIZ / "fig7_fiber_connectome.png", dpi=150)
    plt.close(fig)
    print(f"written: {VIZ / 'fig7_fiber_connectome.png'}")
    print(f"written: {VIZ / 'fiber_connectome.html'}")


if __name__ == "__main__":
    main()
