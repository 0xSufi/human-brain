"""Publication-grade H01-blog-style renders of generated microcircuits.

Standalone visualization script (new file; does not touch the pipeline).
Style target: Google Research H01 blog imagery — thousands of reconstructed
neurons with REAL morphologies (the 104 proofread H01 SWC cells), each cell
a distinct vivid color, dense interwoven arbors on a black background.

Figures
-------
fig10_layer_column.png / layer_column.html
    SIX-LAYER CORTICAL COLUMN. One circuit per cortical layer L1..L6 from the
    location-conditioned generator (s3_glue.ConditionedS3), stacked in z with
    small gaps. Conditioning-vector construction (documented choice): mirror
    run_part1.build_bins — average the empirical train-crop conditioning
    vectors (data/interim/s6/crop_cond.npz, h01_conditioning.py) over crops
    whose dominant layer is L, then re-snap the one-hot block to a pure L
    one-hot. The z-scored log density and laminar-profile blocks therefore
    carry the model's own per-layer empirical statistics instead of a
    hand-set canonical profile.

fig11_dense_circuit.png
    DENSE SINGLE-REGION CIRCUIT: report/chain/roi_058/circuit.npz (2904
    cells) skinned with >= 2000 real morphologies, per-cell vivid colors,
    synapses as small bright points placed on the postsynaptic arbor
    (skin_morphologies.place_synapses KD-tree midpoint heuristic).

Rendering
---------
matplotlib's 3D collections are too slow for ~300k arbor segments, so the
scene is projected with an explicit perspective camera (numpy), depth-sorted
painter-style, and drawn as ONE 2D LineCollection with per-segment RGBA
(depth-modulated alpha). Interactive HTML uses plotly with per-layer traces.

Approximations (in addition to those documented in skin_morphologies.py):
the 104 proofread morphologies come from a ~5 um z-slab, so arbors are
intrinsically flat in z (documented in skin_morphologies); layer circuits are
generated independently and stacked (no inter-layer synapses are drawn);
per-cell colors are random vivid hues, layer colors in the legend are
symbolic.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.s6_field import s3_glue, skin_morphologies as skin  # noqa: E402

VIZ = ROOT / "report" / "viz"
CROP_COND = ROOT / "data" / "interim" / "s6" / "crop_cond.npz"
DENSE_CIRCUIT = ROOT / "report" / "chain" / "roi_058" / "circuit.npz"
SEED = 20260915

# column
N_CELLS_PER_LAYER = 500          # skinned per layer -> 3000 total (>= 1500)
LAYER_GAP_UM = 8.0
COLUMN_DISP_NODES = 120          # per-morphology node budget, column PNG
HTML_DISP_NODES = 60             # per-morphology node budget, HTML
# dense circuit
N_CELLS_DENSE = 2400             # of 2904 (>= 2000)
DENSE_DISP_NODES = 140

AZIM, ELEV = -58.0, 14.0         # camera angles (deg), H01-blog-like 3/4 view
DIST_FACTOR = 3.2                # camera distance in units of scene radius
# symbolic layer colors (legend / HTML traces; cell colors are per-cell vivid)
LAYER_COLORS = ["#ff5a5a", "#ff9f43", "#feca57", "#1dd1a1", "#54a0ff",
                "#c56cf0"]
SYN_COLORS = {1: "#ff4d4d", 0: "#4dd2ff"}   # 1 = excitatory (project mapping)


# ------------------------------------------------------------ conditioning
def layer_cond_vectors() -> np.ndarray:
    """(6, 13) per-layer conditioning vectors (see module docstring)."""
    d = np.load(CROP_COND)
    cond = d["train_cond"]
    dom = cond[:, :6].argmax(1)
    vecs = []
    print("[cond] per-layer conditioning vectors (empirical mean of train "
          "crops dominated by that layer, one-hot re-snapped):")
    for l in range(6):
        rows = cond[dom == l]
        v = rows.mean(0).astype(np.float32)
        v[:6] = 0.0
        v[l] = 1.0
        vecs.append(v)
        print(f"  L{l+1}: n_crops={len(rows)} z_density={v[6]:+.3f} "
              f"profile={np.round(v[7:], 3)}")
    return np.stack(vecs)


# ------------------------------------------------------------ color helper
def vivid_colors(n: int, rng: np.random.Generator) -> np.ndarray:
    """n distinct vivid RGB colors: evenly-spaced gist_rainbow hues, shuffled,
    with a saturation/value floor so no cell renders dark on black."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    cmap = plt.colormaps["gist_rainbow"]
    rgb = cmap(np.linspace(0.02, 0.98, n))[:, :3]
    hsv = mcolors.rgb_to_hsv(rgb)
    hsv[:, 1] = np.clip(hsv[:, 1], 0.55, 1.0)
    hsv[:, 2] = np.clip(hsv[:, 2], 0.85, 1.0)
    rgb = mcolors.hsv_to_rgb(hsv)
    return rgb[rng.permutation(n)].astype(np.float32)


# ------------------------------------------------------------ skinning utils
def stratified_ids(c: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """n cell ids preserving the circuit's E/I mix (skin_morphologies main)."""
    is_exc = skin.cell_classes(c)
    n = min(n, len(is_exc))  # small empirical draws: skin every cell
    exc_ids, inh_ids = np.where(is_exc)[0], np.where(~is_exc)[0]
    n_exc = min(len(exc_ids), round(n * len(exc_ids) / len(is_exc)))
    n_inh = min(len(inh_ids), n - n_exc)
    n_exc = min(len(exc_ids), n - n_inh)  # top up from the other class
    ids = np.concatenate([
        rng.choice(exc_ids, n_exc, replace=False),
        rng.choice(inh_ids, n_inh, replace=False)])
    return np.sort(ids), is_exc


# ------------------------------------------------------------ camera / draw
def camera(scene_min: np.ndarray, scene_max: np.ndarray):
    """Perspective camera. Rz(azim) in the xy plane, then Rx(elev-90) so that
    +z (the laminar axis) points UP on screen; camera looks along +Qz."""
    center = 0.5 * (scene_min + scene_max)
    radius = float(np.linalg.norm(scene_max - scene_min) / 2)
    az = math.radians(AZIM)
    th = math.radians(ELEV - 90.0)
    Rz = np.array([[math.cos(az), -math.sin(az), 0],
                   [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(th), -math.sin(th)],
                   [0, math.sin(th), math.cos(th)]])
    return center, (Rx @ Rz).astype(np.float32), DIST_FACTOR * radius


def screen_limits(cells, center, R, dist, pad_frac=0.05):
    """Tight limits from projected arbor points (equal-aspect friendly)."""
    xy = np.concatenate([project(c["disp"][::4], center, R, dist)[0]
                         for c in cells[:: max(1, len(cells) // 60)]])
    lo, hi = xy.min(0), xy.max(0)
    pad = pad_frac * (hi - lo).max()
    return lo - pad, hi + pad


def project(P: np.ndarray, center, R, dist):
    """Perspective-project points; returns screen xy and depth (+ = far)."""
    Q = (P - center) @ R.T
    s = dist / np.maximum(dist + Q[:, 2], 1e-6)
    return np.stack([Q[:, 0] * s, Q[:, 1] * s], 1), Q[:, 2]


def draw_scene(ax, cells: list[dict], center, R, dist,
               lw: float, soma_size: float,
               syn: dict | None = None, syn_scale: float = 30.0):
    """Painter-sorted LineCollection of all arbors + soma/synapse scatters."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb

    seg_xy, seg_rgb, seg_dep = [], [], []
    soma_xy, soma_rgb, soma_dep = [], [], []
    for cell in cells:
        xy, dep = project(cell["disp"], center, R, dist)
        a, b = cell["segs"][:, 0], cell["segs"][:, 1]
        seg_xy.append(np.stack([xy[a], xy[b]], 1))
        seg_dep.append(0.5 * (dep[a] + dep[b]))
        seg_rgb.append(np.tile(cell["color"], (len(a), 1)))
        sxy, sdep = project(cell["soma"][None, :], center, R, dist)
        soma_xy.append(sxy[0]); soma_rgb.append(cell["color"])
        soma_dep.append(sdep[0])

    segs = np.concatenate(seg_xy)
    rgb = np.concatenate(seg_rgb)
    dep = np.concatenate(seg_dep)
    dn = (dep - dep.min()) / max(dep.ptp(), 1e-6)          # 0 near .. 1 far
    alpha = 0.85 - 0.55 * dn                                # depth cue
    order = np.argsort(-dep)                                # far first
    rgba = np.concatenate([rgb[order], alpha[order, None]], 1)
    ax.add_collection(LineCollection(segs[order], colors=rgba,
                                     linewidths=lw, capstyle="round",
                                     joinstyle="round", zorder=1))

    soma_xy = np.asarray(soma_xy); soma_dep = np.asarray(soma_dep)
    sorder = np.argsort(-soma_dep)
    srgba = np.concatenate([np.asarray(soma_rgb)[sorder],
                            np.full((len(sorder), 1), 0.95)], 1)
    ax.scatter(soma_xy[sorder, 0], soma_xy[sorder, 1], s=soma_size,
               c=srgba, linewidths=0, zorder=2)

    n_syn = 0
    if syn is not None and len(syn["pos"]):
        for e in (0, 1):
            m = syn["etype"] == e
            if not m.any():
                continue
            n_syn += int(m.sum())
            xy, sdep = project(syn["pos"][m], center, R, dist)
            o = np.argsort(-sdep)
            col = np.tile((*to_rgb(SYN_COLORS[e]), 0.7), (m.sum(), 1))
            ax.scatter(xy[o, 0], xy[o, 1],
                       s=0.8 + 6 * syn_scale / 30 * np.sqrt(syn["size"][m][o]),
                       c=col, linewidths=0, zorder=3)
    return n_syn


def new_fig(w: float, h: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h), facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="black")
    ax.set_axis_off()
    return fig, ax


# ------------------------------------------------------------ figure 10
def fig10_column(gen, morphs, cls, rng, conds):
    box = np.asarray(gen.box, np.float32)
    pitch = box[2] + LAYER_GAP_UM
    cells, layer_of = [], []
    n_morph_pts = 0
    print("\n[fig10] generating six layer-conditioned circuits ...")
    for l in range(6):
        c = gen.sample_circuit(rng, conds[l])          # default box/volume
        zoff = (5 - l) * pitch                          # L1 on top
        ids, is_exc = stratified_ids(c, N_CELLS_PER_LAYER, rng)
        sk = skin.skin_circuit(c, morphs, cls, ids, rng, COLUMN_DISP_NODES)
        n_e = sum(s["exc"] for s in sk.values())
        for s in sk.values():
            for key in ("disp", "soma"):
                s[key] = s[key].copy()
                s[key][..., 2] += zoff
            s["layer"] = l
            cells.append(s)
            layer_of.append(l)
            n_morph_pts += len(s["disp"])
        print(f"  L{l+1}: circuit {len(c['node_pos'])} cells "
              f"({len(c['etype'])} synapses), skinned {len(sk)} "
              f"({n_e} E / {len(sk) - n_e} I), z-offset {zoff:.1f} µm")
    layer_of = np.asarray(layer_of)

    colors = vivid_colors(len(cells), rng)
    for s, col in zip(cells, colors):
        s["color"] = col

    lo = np.min([s["disp"].min(0) for s in cells], 0)
    hi = np.max([s["disp"].max(0) for s in cells], 0)
    center, R, dist = camera(lo, hi)

    fig, ax = new_fig(8.5, 13.5)
    ax.set_aspect("equal")
    draw_scene(ax, cells, center, R, dist, lw=0.45, soma_size=2.5)

    lo2, hi2 = screen_limits(cells, center, R, dist)
    ax.set_xlim(lo2[0], hi2[0])
    ax.set_ylim(lo2[1], hi2[1])

    # laminar labels at the left edge of each layer band
    for l in range(6):
        zmid = (5 - l) * pitch + box[2] / 2
        axy, _ = project(np.array([[lo[0], center[1], zmid]], np.float32),
                         center, R, dist)
        ax.text(lo2[0] + 0.015 * (hi2[0] - lo2[0]), axy[0, 1], f"L{l+1}",
                color=LAYER_COLORS[l], fontsize=15, fontweight="bold",
                ha="left", va="center")

    import matplotlib.lines as mlines
    handles = [mlines.Line2D([], [], color=LAYER_COLORS[l], lw=2.5,
               label=f"L{l+1}  ({(layer_of == l).sum()} cells)")
               for l in range(6)]
    leg = ax.legend(handles=handles, loc="upper right", fontsize=9,
                    frameon=False, labelcolor="#dddddd", title="cortical layer",
                    title_fontsize=10)
    leg.get_title().set_color("#dddddd")
    ax.text(0.015, 0.005,
            f"Six-layer cortical column — location-conditioned circuits\n"
            f"skinned with real H01 morphologies — {len(cells)} cells, "
            f"{n_morph_pts:,} morphology nodes",
            color="#e8e8e8", fontsize=11, ha="left", va="bottom",
            transform=ax.transAxes)
    out = VIZ / "fig10_layer_column.png"
    fig.savefig(out, dpi=200, facecolor="black")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[fig10] wrote {out.relative_to(ROOT)} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    return cells, layer_of, box, pitch


# ------------------------------------------------------------ HTML column
def html_column(gen, morphs, cls, rng, conds, box, pitch):
    import plotly.graph_objects as go

    print("\n[html] re-skinning column at coarser node budget ...")
    traces = []
    n_tot = 0
    for l in range(6):
        c = gen.sample_circuit(rng, conds[l])
        zoff = (5 - l) * pitch
        ids, _ = stratified_ids(c, N_CELLS_PER_LAYER, rng)
        sk = skin.skin_circuit(c, morphs, cls, ids, rng, HTML_DISP_NODES)
        x, y, z = [], [], []
        sx, sy, sz = [], [], []
        for s in sk.values():
            P = s["disp"]
            for i, j in s["segs"]:
                x += [P[i, 0], P[j, 0], None]
                y += [P[i, 1], P[j, 1], None]
                z += [P[i, 2] + zoff, P[j, 2] + zoff, None]
            sx.append(s["soma"][0]); sy.append(s["soma"][1])
            sz.append(s["soma"][2] + zoff)
        n_tot += len(sk)
        traces.append(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name=f"L{l+1} arbors ({len(sk)})",
            line=dict(color=LAYER_COLORS[l], width=1.5), opacity=0.55,
            hoverinfo="skip"))
        traces.append(go.Scatter3d(
            x=sx, y=sy, z=sz, mode="markers", name=f"L{l+1} somas",
            marker=dict(size=2, color=LAYER_COLORS[l]), hoverinfo="skip"))
    zmax = 6 * pitch - LAYER_GAP_UM
    fig = go.Figure(traces)
    fig.update_layout(
        title=f"Six-layer cortical column — {n_tot} cells with real H01 "
              "morphologies (interactive)",
        paper_bgcolor="black", font_color="#dddddd",
        scene=dict(xaxis=dict(visible=False, range=[-5, box[0] + 5]),
                   yaxis=dict(visible=False, range=[-5, box[1] + 5]),
                   zaxis=dict(visible=False, range=[-5, zmax + 5]),
                   bgcolor="black", aspectmode="manual",
                   aspectratio=dict(x=1, y=1, z=float(zmax / box[0]))),
        legend=dict(itemsizing="constant"))
    out = VIZ / "layer_column.html"
    fig.write_html(out, include_plotlyjs=True)
    mb = out.stat().st_size / 1e6
    print(f"[html] wrote {out.relative_to(ROOT)} ({mb:.1f} MB)")
    if mb > 40:
        print("[html] WARNING: exceeds 40 MB budget")


# ------------------------------------------------------------ figure 11
def fig11_dense(morphs, cls, rng):
    c = dict(np.load(DENSE_CIRCUIT))
    print(f"\n[fig11] circuit {DENSE_CIRCUIT.relative_to(ROOT)}: "
          f"{len(c['node_pos'])} cells, {len(c['etype'])} graph synapses, "
          f"box {c['box'].round(1)} µm")
    ids, is_exc = stratified_ids(c, N_CELLS_DENSE, rng)
    sk = skin.skin_circuit(c, morphs, cls, ids, rng, DENSE_DISP_NODES)
    syn = skin.place_synapses(c, sk)
    n_e = sum(s["exc"] for s in sk.values())
    n_morph_pts = sum(len(s["disp"]) for s in sk.values())
    print(f"[fig11] skinned {len(sk)} cells ({n_e} E / {len(sk) - n_e} I), "
          f"{n_morph_pts:,} morphology nodes")
    print(f"[fig11] synapses placed (both ends skinned): {len(syn['pos'])} "
          f"({(syn['etype'] == 1).sum()} exc / {(syn['etype'] == 0).sum()} inh)")

    cells = list(sk.values())
    colors = vivid_colors(len(cells), rng)
    for s, col in zip(cells, colors):
        s["color"] = col

    lo = np.min([s["disp"].min(0) for s in cells], 0)
    hi = np.max([s["disp"].max(0) for s in cells], 0)
    center, R, dist = camera(lo, hi)

    fig, ax = new_fig(11, 10)
    ax.set_aspect("equal")
    n_syn = draw_scene(ax, cells, center, R, dist, lw=0.4, soma_size=2.5,
                       syn=syn, syn_scale=30.0)
    lo2, hi2 = screen_limits(cells, center, R, dist)
    ax.set_xlim(lo2[0], hi2[0])
    ax.set_ylim(lo2[1], hi2[1])

    import matplotlib.lines as mlines
    handles = [
        mlines.Line2D([], [], marker="o", ls="", color="#e8e8e8",
                      label=f"cells ({len(sk)}: {n_e} E / {len(sk)-n_e} I)",
                      markersize=5),
        mlines.Line2D([], [], marker="o", ls="", color=SYN_COLORS[1],
                      label=f"excitatory synapses ({(syn['etype']==1).sum()})",
                      markersize=5),
        mlines.Line2D([], [], marker="o", ls="", color=SYN_COLORS[0],
                      label=f"inhibitory synapses ({(syn['etype']==0).sum()})",
                      markersize=5)]
    ax.legend(handles=handles, loc="lower right", fontsize=9, frameon=False,
              labelcolor="#dddddd")
    ax.text(0.015, 0.995,
            f"Dense generated microcircuit (roi_058) — real H01 morphologies\n"
            f"{len(sk)} cells skinned, {n_syn} synapses placed on "
            f"postsynaptic arbors",
            color="#e8e8e8", fontsize=11, ha="left", va="top",
            transform=ax.transAxes)
    out = VIZ / "fig11_dense_circuit.png"
    fig.savefig(out, dpi=200, facecolor="black")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[fig11] wrote {out.relative_to(ROOT)} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    return len(sk), n_morph_pts, n_syn


# ---------------------------------------------------------------- main
def main() -> None:
    import torch

    VIZ.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    morphs, raw_max = skin.load_morphologies()
    print(f"[morphs] {len(morphs)} proofread H01 cells loaded "
          f"(raw max coord {raw_max:.0f} -> nm/1000, extent cap "
          f"{skin.R_MAX_UM:.0f} µm)")
    cls = skin.classify(morphs)

    gen, src = s3_glue.load_generator(device, prefer_conditioned=True)
    if not isinstance(gen, s3_glue.ConditionedS3):
        raise RuntimeError("conditioned s3loc generator unavailable; "
                           "fig10 requires checkpoints/s3loc/model.pt")
    conds = layer_cond_vectors()

    _, _, box, pitch = fig10_column(gen, morphs, cls, rng, conds)
    html_column(gen, morphs, cls, np.random.default_rng(SEED + 1), conds,
                box, pitch)
    fig11_dense(morphs, cls, rng)
    print("\n[done] all H01-style renders complete")


if __name__ == "__main__":
    main()
