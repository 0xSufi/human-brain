"""fig9: FlyWire-style showcase render of the generative whole-brain model.

One 3D scene holding the full brain (reference style: the Google/FlyWire
fruit-fly brain map — a complete brain with traced neuron morphologies
visible as colored arbors):

1. SHELL — faint translucent BigBrain outline (marching cubes on the
   classified-volume mask; mesh in the HTML, decimated vertex points in the
   PNG for matplotlib speed).
2. NEURON CLOUDS — clusters of real H01 proofread morphologies (skinned via
   skin_morphologies.py) placed at Schaefer-100 centroids (weighted by the
   model's predicted cell density) plus ~10 subcortical points.
   *** SCHEMATIC MAGNIFICATION ***: arbors are drawn ~400x larger than life
   (MAG below). At true scale a cortical pyramidal arbor (~0.3-0.6 mm) is a
   sub-pixel speck at whole-brain scale; the magnification is stated on both
   figures (honesty requirement).
3. MACRO WIRING — top-150 measured SC edges routed on real HCP-842
   streamline geometry (visualize_fibers.py functions), thin gold lines.
4. ZOOM INSET (PNG only) — one generated region circuit (report/chain/
   roi_058) skinned at TRUE 1:1 scale with a scale bar: the "what one dot
   actually contains" panel.

New standalone file; no pipeline files are touched. Reuses:
  skin_morphologies.load_morphologies / classify / thin / skin_circuit /
      place_synapses
  visualize_fibers.load_atlas / top_edges / route_edges / edge_geometries
  cond.prep_centroids; visualize_fullbrain.build_density_volume (fallback)

Outputs:
  report/viz/fig9_flywire_brain.png  (dark bg, dpi 150, main view + inset)
  report/viz/flywire_brain.html      (interactive, layers toggle in legend)
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "DIPY_HOME", str(ROOT / "data" / "raw" / "tractography"))

import numpy as np

VIZ = ROOT / "report" / "viz"
CLS = ROOT / "data" / "raw" / "s6" / "full_cls_400um_2009b_sym.nii.gz"
DENS_NPZ = VIZ / "full_brain_density.npz"
YEO_TXT = ROOT / "data" / "interim" / "s1" / "schaefer100_7networks.txt"
SEED = 20260915

MAG = 400.0               # schematic morphology magnification (stated on figs)
N_CORTICAL = 80           # centroid sites with morphology clusters
N_EXTRA = 10              # subcortical / extra-cortical sites
CELLS_PER_CLUSTER = (8, 18)   # range, scaled by local predicted density
CLUSTER_SPREAD_MM = 2.2   # gaussian sigma of soma positions within a cluster
MORPH_NODES_HTML = 110    # per-morphology node budget (HTML file size)
MORPH_NODES_PNG = 170     # per-morphology node budget (static figure)
TOP_K_EDGES = 150
SHELL_FACES_HTML = 40000  # decimated mesh faces in the HTML
SHELL_PTS_PNG = 20000     # shell vertex points in the PNG
DENS_WAIT_S = 1800        # max wait for full_brain_density.npz

C_E = "#ffab5e"           # excitatory warm
C_I = "#5ec8ff"           # inhibitory cool
C_EDGE = "#ffd76a"        # gold wiring
C_SHELL = "#b8c4d4"
BG = "#070a12"


# ------------------------------------------------------------------- density
def load_density():
    """(xyz (N,3) MNI mm, dens (N,)). Waits for the running fig8 job to finish
    writing the cache; falls back to building it ourselves if needed."""
    waited = 0
    while not DENS_NPZ.exists() and waited < DENS_WAIT_S:
        print(f"[dens] waiting for {DENS_NPZ.name} "
              f"({waited}s elapsed)...", flush=True)
        time.sleep(30)
        waited += 30
    if DENS_NPZ.exists():
        d = np.load(DENS_NPZ)
        return d["xyz"].astype(np.float64), d["dens"].astype(np.float64)
    print("[dens] cache missing after wait; building via "
          "visualize_fullbrain.build_density_volume()", flush=True)
    from src.s6_field.visualize_fullbrain import build_density_volume
    xyz, dens, _, _ = build_density_volume()
    return xyz.astype(np.float64), dens.astype(np.float64)


# --------------------------------------------------------------------- shell
def load_mask():
    """BigBrain brain mask + affine. NOTE: the classified volume has no zero
    voxels (cropped bbox); class 1 = background (corners + 112M voxels),
    classes 2-9 = tissue. `vol > 0` (as used by visualize_fullbrain.py for
    its density grid) is all-ones; the true mask is `vol > 1`."""
    import nibabel as nib

    img = nib.load(str(CLS))
    vol = np.asarray(img.dataobj)
    return (vol > 1), img.affine


def brain_shell(mask, affine):
    """Marching-cubes surface of the BigBrain mask in MNI mm.

    Returns (verts (V,3), faces (F,3)) with faces decimated to
    SHELL_FACES_HTML."""
    from skimage.measure import marching_cubes

    mask = mask.astype(np.float32)
    verts, faces, _, _ = marching_cubes(mask, level=0.5, step_size=2)
    hom = np.concatenate([verts, np.ones((len(verts), 1), np.float32)], 1)
    verts = (affine @ hom.T).T[:, :3]
    rng = np.random.default_rng(SEED)
    if len(faces) > SHELL_FACES_HTML:
        keep = np.sort(rng.choice(len(faces), SHELL_FACES_HTML,
                                  replace=False))
        faces = faces[keep]
        used = np.unique(faces)
        remap = np.full(len(verts), -1, np.int64)
        remap[used] = np.arange(len(used))
        verts, faces = verts[used], remap[faces]
    print(f"[shell] {len(verts)} vertices, {len(faces)} faces "
          f"(after decimation)", flush=True)
    return verts.astype(np.float64), faces.astype(np.int64)


# ------------------------------------------------------------ site selection
def pick_sites(xyz, dens, cents, mask, affine):
    """Cortical sites (centroids ranked by local predicted density) +
    subcortical sites (dense voxels far from every centroid, greedily
    spaced). Density voxels are first restricted to the true brain mask
    (the fig8 density grid covers the whole cropped bbox, background
    included). Returns (sites (S,3), weights (S,), is_cortical (S,))."""
    from scipy.spatial import cKDTree

    inv = np.linalg.inv(affine)
    hom = np.concatenate([xyz, np.ones((len(xyz), 1))], 1)
    ijk = np.round((inv @ hom.T).T[:, :3]).astype(int)
    inside = mask[np.clip(ijk[:, 0], 0, mask.shape[0] - 1),
                  np.clip(ijk[:, 1], 0, mask.shape[1] - 1),
                  np.clip(ijk[:, 2], 0, mask.shape[2] - 1)]
    xyz, dens = xyz[inside], dens[inside]
    print(f"[dens] {inside.sum()}/{len(inside)} voxels inside the true "
          f"brain mask", flush=True)

    tree = cKDTree(xyz)
    # local density around each centroid (mean within 10 mm)
    loc = np.array([dens[tree.query_ball_point(c, 10.0)].mean()
                    if tree.query_ball_point(c, 10.0) else 0.0
                    for c in cents])
    loc = np.nan_to_num(loc)
    order = np.argsort(-loc)
    cort = order[:N_CORTICAL]
    w = loc[cort]
    w = 0.3 + 0.7 * (w - w.min()) / (w.ptp() + 1e-12)

    d_cent = np.linalg.norm(xyz[:, None, :] - cents[None], axis=2).min(1)
    deep = np.where(d_cent > 28.0)[0]
    rng = np.random.default_rng(SEED)
    cand = deep[rng.permutation(len(deep))]
    cand = cand[np.argsort(-dens[cand])[:4000]]  # dense candidates first
    extra = []
    for v in cand:
        p = xyz[v]
        if all(np.linalg.norm(p - xyz[q]) > 22.0 for q in extra):
            extra.append(v)
        if len(extra) == N_EXTRA:
            break
    sites = np.vstack([cents[cort], xyz[extra]])
    weights = np.concatenate([w, np.full(len(extra), 0.5)])
    is_cort = np.concatenate([np.ones(len(cort), bool),
                              np.zeros(len(extra), bool)])
    print(f"[sites] {len(cort)} cortical (local density "
          f"{loc[cort].min():.4f}..{loc[cort].max():.4f} cells/µm³) + "
          f"{len(extra)} subcortical", flush=True)
    return sites, weights, is_cort


# ---------------------------------------------------------- morphology cloud
def random_rotation(rng):
    """Uniform random 3D rotation (QR of a Gaussian matrix)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def place_morphologies(sites, weights, morphs, cls, rng, nodes_budget):
    """Skin H01 morphologies at each site. Returns dict with concatenated
    segment endpoints per class plus soma positions:
    {"E": (P1 (M,3), P2 (M,3)), "I": ..., "somas_E": (K,3), "somas_I": ...}.
    Morphologies are soma-centred µm; rendered at MAG x in mm (µm/1000*MAG)."""
    from src.s6_field.skin_morphologies import thin

    by_class = {"E": [k for k, v in cls.items() if v == "E"],
                "I": [k for k, v in cls.items() if v == "I"]}
    out = {"E": [[], []], "I": [[], []], "somas_E": [], "somas_I": []}
    n_morphs = 0
    scale0 = MAG / 1000.0  # µm -> mm, then schematic magnification
    for (x0, w) in zip(sites, weights):
        lo, hi = CELLS_PER_CLUSTER
        n_cells = int(round(lo + (hi - lo) * float(w)))
        p_exc = 0.78  # cortical-like E/I mix (Petersen/H01-ish prior)
        for _ in range(n_cells):
            k = "E" if rng.random() < p_exc else "I"
            cid = by_class[k][rng.integers(len(by_class[k]))]
            m = morphs[cid]
            pts, segs = thin(m["pts"], m["par"], nodes_budget)
            R = random_rotation(rng)
            s = scale0 * rng.uniform(0.85, 1.25)
            soma = x0 + rng.normal(0, CLUSTER_SPREAD_MM, 3)
            P = (pts * s) @ R.T + soma
            out[k][0].append(P[segs[:, 0]])
            out[k][1].append(P[segs[:, 1]])
            out[f"somas_{k}"].append(soma)
            n_morphs += 1
    res = {"n_morphs": n_morphs}
    for k in ("E", "I"):
        res[k] = (np.vstack(out[k][0]), np.vstack(out[k][1]))
        res[f"somas_{k}"] = np.asarray(out[f"somas_{k}"]).reshape(-1, 3)
        res[f"n_segs_{k}"] = len(res[k][0])
    print(f"[cloud] {n_morphs} morphologies placed; segments: "
          f"E {res['n_segs_E']}, I {res['n_segs_I']} "
          f"(~{res['n_segs_E'] + res['n_segs_I']} line segs total)", flush=True)
    return res


# ------------------------------------------------------------ macro wiring
def fiber_edges(cents):
    """Top-150 measured SC edges routed on HCP-842 streamlines (reuses
    visualize_fibers). Returns list of (n,3) polylines + weights."""
    from src.s6_field import visualize_fibers as vf

    sc = np.load(ROOT / "data" / "interim" / "s1" / "sc.npy")
    sc_mean = np.log1p(sc[:40].mean(0))
    ii, jj, w = vf.top_edges(sc_mean, k=TOP_K_EDGES)
    edges = np.column_stack((ii, jj))

    print("[edges] loading HCP-842 bundle atlas ...", flush=True)
    pts, sid, pos, streams = vf.load_atlas()
    # pass 1: estimate the 2009a->2009b rigid translation (as in fig7)
    m0, _ = vf.route_edges(cents, edges, pts, sid, pos)
    shift = np.zeros(3)
    if (m0 >= 0).any():
        offs = []
        for e, (a, b) in enumerate(edges):
            if m0[e] < 0:
                continue
            sl = streams[m0[e]]
            ia = np.argmin(np.linalg.norm(sl - cents[a], axis=1))
            ib = np.argmin(np.linalg.norm(sl - cents[b], axis=1))
            offs += [cents[a] - sl[ia], cents[b] - sl[ib]]
        est = np.mean(offs, axis=0)
        if np.linalg.norm(est) > 0.5:
            shift = est
    pts_r = pts + shift.astype(np.float32)
    match, dist = vf.route_edges(cents, edges, pts_r, sid, pos)
    geoms = vf.edge_geometries(cents, edges, match, streams, shift)
    n_ok = int((match >= 0).sum())
    print(f"[edges] {n_ok}/{len(edges)} on real streamlines, "
          f"{len(edges) - n_ok} bowed fallbacks", flush=True)
    return geoms, w, n_ok


# ------------------------------------------------------------------- yeo
def yeo_networks():
    names = []
    for line in YEO_TXT.read_text().strip().splitlines():
        names.append(line.split("\t")[-1])
    nets = {}
    for i, n in enumerate(names):
        key = n.split("_")[2] if n.startswith("7Networks") else n
        nets[i] = key
    return nets


# -------------------------------------------------------------------- HTML
def render_html(shell_v, shell_f, cloud, edge_geoms, cents, path):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Mesh3d(
        x=shell_v[:, 0], y=shell_v[:, 1], z=shell_v[:, 2],
        i=shell_f[:, 0], j=shell_f[:, 1], k=shell_f[:, 2],
        color=C_SHELL, opacity=0.08, name="BigBrain shell (mask surface)",
        hoverinfo="skip", flatshading=True))

    for k, color, label in (("E", C_E, "excitatory-like morphologies (H01)"),
                            ("I", C_I, "inhibitory-like morphologies (H01)")):
        P1, P2 = cloud[k]
        x = np.empty(len(P1) * 3)
        y = np.empty(len(P1) * 3)
        z = np.empty(len(P1) * 3)
        x[0::3], x[1::3] = P1[:, 0], P2[:, 0]
        y[0::3], y[1::3] = P1[:, 1], P2[:, 1]
        z[0::3], z[1::3] = P1[:, 2], P2[:, 2]
        x[2::3] = np.nan
        y[2::3] = np.nan
        z[2::3] = np.nan
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name=label,
            line=dict(color=color, width=1.2), opacity=0.55,
            hoverinfo="skip"))
        S = cloud[f"somas_{k}"]
        fig.add_trace(go.Scatter3d(
            x=S[:, 0], y=S[:, 1], z=S[:, 2], mode="markers",
            name=f"{label.split(' ')[0]} somas",
            marker=dict(size=2, color=color), hoverinfo="skip"))

    xs, ys, zs = [], [], []
    for g in edge_geoms:
        xs += list(g[:, 0]) + [None]
        ys += list(g[:, 1]) + [None]
        zs += list(g[:, 2]) + [None]
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines",
        name=f"top-{TOP_K_EDGES} measured SC edges (HCP-842 streamlines)",
        line=dict(color=C_EDGE, width=1.5), opacity=0.45, hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(
        x=cents[:, 0], y=cents[:, 1], z=cents[:, 2], mode="markers",
        name="Schaefer-100 parcels", marker=dict(size=2.5, color="#dfe6ee"),
        hoverinfo="skip"))

    title = (f"Generative whole-brain model — FlyWire-style render | "
             f"H01 morphologies schematically magnified ~{MAG:.0f}x for "
             f"visibility (at true scale they are sub-pixel) | "
             f"sites = Schaefer-100 centroids weighted by predicted density | "
             f"wiring = top-{TOP_K_EDGES} measured SC on real streamlines")
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        paper_bgcolor=BG, font_color="#dde3ea",
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                   zaxis=dict(visible=False), bgcolor=BG,
                   aspectmode="data"),
        legend=dict(itemsizing="constant", bgcolor="rgba(0,0,0,0.3)"),
        width=1280, height=950)
    fig.write_html(str(path), include_plotlyjs=True)


# --------------------------------------------------------------------- PNG
def render_png(shell_v, cloud, edge_geoms, cents, sites, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    fig = plt.figure(figsize=(17, 11), facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 0.70, 0.90], projection="3d", facecolor=BG)
    for attr in ("xaxis", "yaxis", "zaxis"):
        getattr(ax, attr).pane.set_visible(False)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    rng = np.random.default_rng(SEED + 1)
    sv = shell_v[rng.choice(len(shell_v),
                            min(SHELL_PTS_PNG, len(shell_v)), replace=False)]
    ax.scatter(sv[:, 0], sv[:, 1], sv[:, 2], s=0.6, c=C_SHELL, alpha=0.12,
               depthshade=False)

    for k, color, label in (("E", C_E, "excitatory-like (H01 morphologies)"),
                            ("I", C_I, "inhibitory-like (H01 morphologies)")):
        P1, P2 = cloud[k]
        segs = np.stack([P1, P2], axis=1)
        rgba = (*matplotlib.colors.to_rgb(color), 0.5)
        ax.add_collection3d(Line3DCollection(list(segs), colors=[rgba],
                                             linewidths=0.35))
        S = cloud[f"somas_{k}"]
        ax.scatter(S[:, 0], S[:, 1], S[:, 2], s=2.5, c=color, alpha=0.8,
                   depthshade=False, label=label)

    for g in edge_geoms:
        ax.plot(g[:, 0], g[:, 1], g[:, 2], color=C_EDGE, lw=0.5, alpha=0.4)

    ax.set_box_aspect((1.35, 1.65, 1.35))
    ax.view_init(elev=10, azim=-72)
    fig.text(0.36, 0.965,
             "Generative whole-brain model — FlyWire-style showcase",
             color="#e6ebf2", fontsize=15, ha="center", weight="bold")
    fig.text(0.36, 0.935,
             f"H01 morphologies schematically magnified ~{MAG:.0f}x for "
             "visibility (at true scale they are sub-pixel)",
             color="#f0c987", fontsize=11, ha="center")
    fig.text(0.36, 0.912,
             f"sites: {N_CORTICAL} Schaefer centroids (density-weighted) + "
             f"{N_EXTRA} subcortical | wiring: top-{TOP_K_EDGES} measured SC "
             "edges on HCP-842 streamlines",
             color="#9aa6b6", fontsize=9, ha="center")

    # ---------------- zoom inset: one region circuit at TRUE 1:1 scale ----
    from src.s6_field import skin_morphologies as sk
    morphs, _ = sk.load_morphologies()
    cls = sk.classify(morphs)
    c = dict(np.load(ROOT / "report" / "chain" / "roi_058" / "circuit.npz"))
    is_exc = sk.cell_classes(c)
    irng = np.random.default_rng(SEED + 2)
    exc_ids, inh_ids = np.where(is_exc)[0], np.where(~is_exc)[0]
    n_in, n_e = 220, min(len(exc_ids), round(220 * len(exc_ids) / len(is_exc)))
    ids = np.sort(np.concatenate([
        irng.choice(exc_ids, n_e, replace=False),
        irng.choice(inh_ids, n_in - n_e, replace=False)]))
    skinned = sk.skin_circuit(c, morphs, cls, ids, irng, display_nodes=350)
    syn = sk.place_synapses(c, skinned)

    axi = fig.add_axes([0.665, 0.06, 0.33, 0.62], projection="3d",
                       facecolor="#0d1220")
    for attr in ("xaxis", "yaxis", "zaxis"):
        getattr(axi, attr).pane.set_visible(False)
    axi.grid(False)
    axi.set_xticks([]); axi.set_yticks([]); axi.set_zticks([])
    box = c["box"]
    for exc, color in ((True, C_E), (False, C_I)):
        segs = []
        for s in skinned.values():
            if s["exc"] != exc:
                continue
            P = np.clip(s["disp"], -6.0, box + 6.0)
            segs.extend([(P[i], P[j]) for i, j in s["segs"]])
        rgba = (*matplotlib.colors.to_rgb(color), 0.6)
        axi.add_collection3d(Line3DCollection(segs, colors=[rgba],
                                              linewidths=0.4))
    for e, color in ((1, "#ff4d4d"), (0, "#4d7dff")):
        m = syn["etype"] == e
        P = np.clip(syn["pos"][m], -6.0, box + 6.0)
        axi.scatter(P[:, 0], P[:, 1], P[:, 2],
                    s=2 + 18 * np.sqrt(syn["size"][m]), c=color, alpha=0.6,
                    depthshade=False)
    axi.set_xlim(-6, box[0] + 6)
    axi.set_ylim(-6, box[1] + 6)
    axi.set_zlim(-6, box[2] + 6)
    axi.set_box_aspect((1, 1, box[2] / box[0]))
    axi.view_init(elev=16, azim=-58)
    # scale bar: 20 µm at true scale
    axi.plot([2, 22], [-3, -3], [-3, -3], color="white", lw=2)
    axi.text(12, -3, 2, "20 µm", color="white", fontsize=8, ha="center")
    axi.set_title("ZOOM — one region (roi_058) generated circuit at TRUE 1:1 "
                  "scale\nwhat ONE dot of the main view actually contains "
                  f"({len(skinned)} cells, {len(syn['pos'])} synapses)",
                  color="#dfe6ee", fontsize=9)
    for spine in axi.spines.values():
        spine.set_visible(False)

    fig.text(0.985, 0.015,
             "morphologies: 104 proofread H01 neurons (SWC) | shell: BigBrain "
             "400µm mask | density: conditioned S3 empirical model | inset "
             "scale bar applies to the inset only",
             color="#8a94a4", fontsize=7, ha="right")
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    return len(skinned)


# --------------------------------------------------------------------- main
def main():
    VIZ.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    from src.s6_field.cond import prep_centroids
    from src.s6_field.skin_morphologies import load_morphologies, classify

    cents = prep_centroids().astype(np.float64)
    print(f"[cents] Schaefer-100 centroids loaded", flush=True)
    nets = yeo_networks()
    print(f"[yeo] {len(set(nets.values()))} networks loaded "
          f"(E/I coloring chosen for readability)", flush=True)

    xyz, dens = load_density()
    print(f"[dens] {len(dens)} voxels, density "
          f"{dens.min():.4f}..{dens.max():.4f} cells/µm³", flush=True)

    mask, affine = load_mask()
    shell_v, shell_f = brain_shell(mask, affine)
    sites, weights, is_cort = pick_sites(xyz, dens, cents, mask, affine)

    morphs, _ = load_morphologies()
    cls = classify(morphs)
    n_e = sum(v == "E" for v in cls.values())
    print(f"[morphs] {len(morphs)} H01 cells ({n_e} E-like, "
          f"{len(cls) - n_e} I-like)", flush=True)

    cloud_html = place_morphologies(sites, weights, morphs, cls, rng,
                                    MORPH_NODES_HTML)
    edge_geoms, edge_w, n_routed = fiber_edges(cents)
    n_edge_pts = sum(len(g) for g in edge_geoms)

    html_path = VIZ / "flywire_brain.html"
    render_html(shell_v, shell_f, cloud_html, edge_geoms, cents, html_path)
    html_mb = html_path.stat().st_size / 1e6
    print(f"[html] wrote {html_path.relative_to(ROOT)} ({html_mb:.1f} MB)",
          flush=True)

    rng2 = np.random.default_rng(SEED)
    cloud_png = place_morphologies(sites, weights, morphs, cls, rng2,
                                   MORPH_NODES_PNG)
    png_path = VIZ / "fig9_flywire_brain.png"
    n_inset = render_png(shell_v, cloud_png, edge_geoms, cents, sites,
                         png_path)
    print(f"[png] wrote {png_path.relative_to(ROOT)} "
          f"({png_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    total_segs = cloud_html["n_segs_E"] + cloud_html["n_segs_I"]
    print("\n================ STATS ================")
    print(f"  morphologies placed (HTML cloud): {cloud_html['n_morphs']} "
          f"(PNG cloud: {cloud_png['n_morphs']})")
    print(f"  morphology line segments (HTML): {total_segs} "
          f"(~{3 * total_segs} polyline points incl. separators)")
    print(f"  edges drawn: {len(edge_geoms)} "
          f"({n_routed} on real streamlines, {n_edge_pts} points)")
    print(f"  shell: {len(shell_v)} verts / {len(shell_f)} faces (HTML mesh)")
    print(f"  inset: {n_inset} skinned cells at true 1:1 scale")
    print(f"  HTML size: {html_mb:.1f} MB (limit 40 MB)")


if __name__ == "__main__":
    main()
