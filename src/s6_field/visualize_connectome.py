"""Connectome-style renderings: wiring, not point clouds.

fig4: whole-brain macro connectome in 3D — real (MICA-MICs group SC) vs
      generated (S1 DiT synthetic subject FC), same layout, top edges.
fig5: micro connectome — one generated microcircuit's synaptic graph,
      edges colored by excitatory/inhibitory class, weighted by size.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VIZ = ROOT / "report" / "viz"
VIZ.mkdir(parents=True, exist_ok=True)


def curved_edges(ax, cents, i, j, w, cmap, norm, bow=0.12):
    """Draw slightly bowed 3D edges so the graph reads as wiring."""
    for a, b, ww in zip(i, j, w):
        p0, p1 = cents[a], cents[b]
        mid = (p0 + p1) / 2
        mid = mid + bow * np.linalg.norm(p1 - p0) * mid / (np.linalg.norm(mid) + 1e-9)
        t = np.linspace(0, 1, 12)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
        ax.plot(curve[:, 0], curve[:, 1], curve[:, 2],
                color=cmap(norm(ww)), lw=0.4 + 1.6 * norm(ww), alpha=0.55)


def macro_connectome():
    from src.s6_field.cond import prep_centroids
    cents = prep_centroids()
    sc = np.load(ROOT / "data" / "interim" / "s1" / "sc.npy")
    sc_mean = sc[:40].mean(0)  # training-subject group structural connectome
    cache = np.load(ROOT / "checkpoints" / "s1dit" / "eval_cache.npz")
    gen_ut = cache["samples_raw_ut"][0, 0]  # one generated subject, one sample
    gen = np.zeros((100, 100))
    gen[np.triu_indices(100, 1)] = gen_ut
    gen += gen.T  # generated FC (Fisher-z back-transformed if needed)

    mats = [("measured structural connectome (MICA-MICs, 40-subject mean)",
             np.log1p(sc_mean)),
            ("generated connectome (S1 DiT, one synthetic subject)",
             np.clip(gen, 0, None))]
    fig = plt.figure(figsize=(18, 8))
    for k, (title, M) in enumerate(mats):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        M = M.copy()
        np.fill_diagonal(M, 0)
        thr = np.sort(M[np.triu_indices(100, 1)])[-200]  # top 200 edges
        ii, jj = np.where(np.triu(M) >= thr)
        w = M[ii, jj]
        norm = plt.Normalize(w.min(), w.max())
        curved_edges(ax, cents, ii, jj, w, plt.cm.inferno, norm)
        ax.scatter(cents[:, 0], cents[:, 1], cents[:, 2], s=12,
                   c="steelblue", depthshade=False)
        ax.view_init(elev=15, azim=-90)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.suptitle("Whole-brain connectome: measured vs generated (top 200 edges, "
                 "Schaefer-100 parcels)", fontsize=13)
    fig.tight_layout()
    fig.savefig(VIZ / "fig4_macro_connectome.png", dpi=140)
    plt.close(fig)


def micro_connectome():
    c = np.load(ROOT / "report" / "chain" / "roi_058" / "circuit.npz")
    pos, pre, post = c["node_pos"], c["pre"], c["post"]
    etype, size = c["etype"], c["size"].astype(float)
    n = len(pos)
    rng = np.random.default_rng(2)
    keep = rng.choice(len(pre), min(6000, len(pre)), replace=False)

    fig = plt.figure(figsize=(10, 9), facecolor="black")
    ax = fig.add_subplot(111, projection="3d", facecolor="black")
    s_norm = np.clip(size[keep] / np.percentile(size, 95), 0, 1)
    for k, s in enumerate(keep):
        exc = etype[s] == 1
        ax.plot([pos[pre[s], 0], pos[post[s], 0]],
                [pos[pre[s], 1], pos[post[s], 1]],
                [pos[pre[s], 2], pos[post[s], 2]],
                color="#ff4d4d" if exc else "#4d79ff",
                lw=0.15 + 0.5 * s_norm[k], alpha=0.25 + 0.45 * s_norm[k])
    deg = np.bincount(post, minlength=n) + np.bincount(pre, minlength=n)
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2],
               s=1 + deg / 20, c="white", alpha=0.6, depthshade=False)
    ax.set_axis_off()
    ax.set_title(f"micro connectome — generated circuit, visual cortex parcel "
                 f"(60 µm crop)\n{n} cells, {len(pre)} synapses "
                 f"(red = excitatory, blue = inhibitory, "
                 f"brightness = PSD size)",
                 color="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(VIZ / "fig5_micro_connectome.png", dpi=150,
                facecolor="black")
    plt.close(fig)


if __name__ == "__main__":
    macro_connectome()
    micro_connectome()
    print(f"written to {VIZ}")
