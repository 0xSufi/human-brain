"""Render the whole-brain generative field 'at work'.

Step 1 (query): sweep all 100 Schaefer centroids + 10 extra-cortical points,
baseline and +50% serotonin, collecting per-coordinate summaries
(cached -> report/viz/field_map.json).
Step 2 (render): static PNG panels + interactive plotly HTML.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

VIZ = ROOT / "report" / "viz"
MAP_CACHE = VIZ / "field_map.json"
SEED = 20260914

EXTRA = [
    (10, -18, 8, "thalamus_L"), (-10, -18, 8, "thalamus_R"),
    (12, 10, 12, "caudate_L"), (-12, 10, 12, "caudate_R"),
    (26, -24, -14, "hippocampus_L"), (-26, -24, -14, "hippocampus_R"),
    (0, -28, -32, "pons"),
    (24, -60, -30, "cerebellum_R"), (-24, -60, -30, "cerebellum_L"),
    (0, -52, -26, "cerebellar_vermis"),
]


def run_queries() -> None:
    from src.s6_field.cond import prep_centroids
    from src.s6_field.field_api import reconstruct

    cents = prep_centroids()
    coords = [(float(c[0]), float(c[1]), float(c[2]), f"schaefer_{i:03d}")
              for i, c in enumerate(cents)] + EXTRA
    out = []
    for x, y, z, name in coords:
        rb = reconstruct(x, y, z, seed=SEED)
        rp = reconstruct(x, y, z, receptor_state={"delta": 0.5}, seed=SEED)
        ab, ap = rb["activity"].mean(1), rp["activity"].mean(1)
        out.append({
            "name": name, "coord": [x, y, z],
            "path": rb["provenance"]["generator_path"].split(" ")[0],
            "n_cells": int(len(rb["circuit"]["node_pos"])),
            "n_synapses": int(len(rb["circuit"]["pre"])),
            "density": float(rb["circuit"]["cell_density"])
            if "cell_density" in rb["circuit"] else
            float(len(rb["circuit"]["node_pos"]) / rb["circuit"]["volume"]),
            "act_base": float(ab.mean()), "act_pert": float(ap.mean()),
            "frac_changed": float(np.mean(np.abs(ap - ab) >
                                          np.abs(ab.std() + 1e-9))),
        })
        print(f"[viz] {name}: cells={out[-1]['n_cells']} "
              f"syn={out[-1]['n_synapses']}", flush=True)
    VIZ.mkdir(parents=True, exist_ok=True)
    MAP_CACHE.write_text(json.dumps(out, indent=2))


def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(MAP_CACHE.read_text())
    xyz = np.array([d["coord"] for d in data])
    dens = np.array([d["density"] for d in data])
    nsyn = np.array([d["n_synapses"] for d in data])
    cort = np.array([d["path"] == "cortical_chain" for d in data])

    # ---- panel 1: whole-brain density map, two views --------------------
    fig = plt.figure(figsize=(16, 7))
    for k, (ax_dims, title) in enumerate([(0, "lateral"), (1, "dorsal")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        sc = ax.scatter(xyz[cort, 0], xyz[cort, 1], xyz[cort, 2],
                        c=np.log10(dens[cort]), cmap="viridis",
                        s=8 + nsyn[cort] / 120, alpha=0.85)
        ax.scatter(xyz[~cort, 0], xyz[~cort, 1], xyz[~cort, 2],
                   c=np.log10(dens[~cort]), cmap="viridis", marker="^",
                   s=90, edgecolors="k", linewidths=0.6)
        ax.view_init(elev=10 if ax_dims == 0 else 75,
                     azim=-90 if ax_dims == 0 else -90)
        ax.set_title(f"generated cell density ({title} view)\n"
                     f"size = synapse count; triangles = extra-cortical")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z")
        fig.colorbar(sc, ax=ax, shrink=0.55, label="log10 cells/µm³")
    fig.suptitle("Generative whole-brain field — reconstruct() at 110 MNI "
                 "coordinates (S1→S2→S3 chain)", fontsize=13)
    fig.tight_layout()
    fig.savefig(VIZ / "fig1_wholebrain.png", dpi=140)
    plt.close(fig)

    # ---- panel 2: exemplar microcircuit ----------------------------------
    c = np.load(ROOT / "report" / "demo" / "circuit.npz")
    pos, pre, post = c["node_pos"], c["pre"], c["post"]
    etype = c["etype"]
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    n = len(pos)
    node_e = np.zeros(n, bool)  # node is excitatory if it sends mainly E
    for i in range(n):
        m = pre == i
        if m.any():
            node_e[i] = (etype[m] == 1).mean() > 0.5
    sub = np.random.default_rng(0).choice(len(pre), min(4000, len(pre)),
                                          replace=False)
    for s in sub:
        ax.plot([pos[pre[s], 0], pos[post[s], 0]],
                [pos[pre[s], 1], pos[post[s], 1]],
                [pos[pre[s], 2], pos[post[s], 2]],
                color="0.8", lw=0.2, alpha=0.4)
    ax.scatter(pos[node_e, 0], pos[node_e, 1], pos[node_e, 2], s=3,
               c="crimson", label="excitatory", alpha=0.8)
    ax.scatter(pos[~node_e, 0], pos[~node_e, 1], pos[~node_e, 2], s=3,
               c="royalblue", label="inhibitory", alpha=0.8)
    ax.legend(markerscale=3)
    ax.set_title(f"generated microcircuit — temporal pole (60 µm crop)\n"
                 f"{n} cells, {len(pre)} synapses")
    ax.set_xlabel("µm"); ax.set_ylabel("µm"); ax.set_zlabel("µm")
    fig.tight_layout()
    fig.savefig(VIZ / "fig2_microcircuit.png", dpi=140)
    plt.close(fig)

    # ---- panel 3: neuromodulation at work --------------------------------
    a = np.load(ROOT / "report" / "demo" / "activity.npz")
    base, pert = a["baseline"], a["perturbed"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    rng = np.random.default_rng(1)
    units = rng.choice(base.shape[0], 8, replace=False)
    t = np.arange(base.shape[1]) * 0.05
    for u in units:
        axes[0].plot(t, base[u], lw=0.6, alpha=0.7)
        axes[1].plot(t, pert[u], lw=0.6, alpha=0.7)
    axes[0].set_title("baseline activity (8 sampled units)")
    axes[1].set_title("+50% serotonin field (5-HT1a/2a modulated gains)")
    for ax_ in axes:
        ax_.set_xlabel("a.u. time"); ax_.set_ylabel("activity (z)")
    fig.suptitle("Receptor-state perturbation — same circuit, altered "
                 "serotonin field (S5 conditioning)")
    fig.tight_layout()
    fig.savefig(VIZ / "fig3_neuromodulation.png", dpi=140)
    plt.close(fig)
    print(f"[viz] figures written to {VIZ}")


def render_html() -> None:
    import plotly.graph_objects as go

    data = json.loads(MAP_CACHE.read_text())
    xyz = np.array([d["coord"] for d in data])
    dens = np.log10(np.array([d["density"] for d in data]))
    nsyn = np.array([d["n_synapses"] for d in data])
    names = [d["name"] for d in data]
    cort = np.array([d["path"] == "cortical_chain" for d in data])

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=xyz[cort, 0], y=xyz[cort, 1], z=xyz[cort, 2], mode="markers",
        marker=dict(size=3 + nsyn[cort] / 500, color=dens[cort],
                    colorscale="Viridis", colorbar=dict(title="log10 density")),
        text=names, name="cortex (S1→S2→S3 chain)",
        hovertemplate="%{text}<br>density=%{marker.color:.2f} "
                      "log10(cells/µm³)<extra></extra>"))
    fig.add_trace(go.Scatter3d(
        x=xyz[~cort, 0], y=xyz[~cort, 1], z=xyz[~cort, 2], mode="markers",
        marker=dict(size=8, symbol="diamond", color=dens[~cort],
                    colorscale="Viridis"),
        text=[n for n, c in zip(names, ~cort) if c],
        name="extra-cortical (density-bridge path)"))
    fig.update_layout(
        title="Generative whole-brain field — 110 reconstruct() queries "
              "(marker size = synapse count)",
        scene=dict(xaxis_title="x (mm)", yaxis_title="y (mm)",
                   zaxis_title="z (mm)"), width=1100, height=800)
    fig.write_html(str(VIZ / "brain_field.html"))
    print(f"[viz] interactive HTML -> {VIZ / 'brain_field.html'}")


if __name__ == "__main__":
    if not MAP_CACHE.exists():
        run_queries()
    render()
    render_html()
