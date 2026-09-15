"""Skin a generated S3 microcircuit with real H01 neuron morphologies.

Standalone visualization script (new file; does not touch the pipeline).

Inputs
------
- data/raw/s3/swc104/*.swc — the 104 manually proofread H01 neurons
  (unzipped from 104_proofread_neurons_swc.zip). SWC columns:
  id, type, x, y, z, radius, parent. One cell = one filename prefix
  (`<root_id>.<fragment>.swc`); fragments are pieces of the same neuron.
- data/raw/s3/somas.csv — official H01 soma table; its `proofread_104_rep`
  column matches all 104 SWC prefixes and gives celltype + layer labels.
- report/chain/roi_058/circuit.npz (default, CLI-overridable) — generated
  circuit: node_pos (µm), pre/post synapse indices, etype (1 = excitatory,
  0 = inhibitory; 0-indexed form of the export mapping type 1 = I / type 2
  = E, verified against src/s3_micro/README.md and src/s3_micro/metrics.py),
  size (PSD proxy, synapse bbox volume in µm³).

Units
-----
SWC coordinates span ~17 000–115 000 in x/y with radii ~100–500, i.e.
NANOMETERS (H01 voxel grid); all coordinates and radii are divided by 1000
to obtain µm. The 104 proofread cells come from a thin ~5.3 µm z-slab, so
their z extent is intrinsically limited (documented limitation).

Classification heuristic (task 1)
---------------------------------
Primary: official celltype label from somas.csv
(PYRAMIDAL and SPINY_ATYPICAL = spiny, excitatory-like; INTERNEURON =
inhibitory-like). Cross-check: per-cell arbor geometry (95th-percentile
radial distance from soma in the xy plane + total cable length); the script
prints the geometry distributions per label class and the agreement of a
simple threshold classifier with the labels.

Skinning (task 2)
-----------------
Cell class = majority of its OUTGOING synapses' etype (1 = excitatory);
cells with no outgoing synapses fall back to incoming majority, then to the
global excitatory prior. Each cell gets a random morphology of its class,
a random in-plane rotation (about the z / laminar axis), uniform scale
jitter 0.8–1.2, and is translated so the morphology soma (type-1 node of
the largest fragment; fallback: that fragment's root) sits on the generated
cell position. Outlier control: morphology nodes farther than R_MAX µm from
the soma are dropped at load time (keeps the dendritic arbor + proximal
axon), and rendered coordinates are clipped to the circuit box + margin.

Synapse placement (task 3)
--------------------------
Approximation (documented): a real synapse sits at an axodendritic contact;
here each synapse marker is placed at the node on the POSTsynaptic cell's
skinned morphology nearest to the midpoint of the straight pre->post line
(KD-tree query). Markers are red for excitatory (etype 1), blue for
inhibitory (etype 0), with area proportional to the PSD proxy `size`.

Outputs
-------
- report/viz/fig6_skinned_microcircuit.png (dark background, dpi 200)
- report/viz/skinned_circuit.html (interactive plotly)
- stdout sanity printouts (coordinate ranges, per-class counts, synapses).
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial import cKDTree

SWC_DIR = ROOT / "data" / "raw" / "s3" / "swc104"
SOMAS_CSV = ROOT / "data" / "raw" / "s3" / "somas.csv"
VIZ = ROOT / "report" / "viz"
SEED = 20260914

NM_TO_UM = 1e-3
R_MAX_UM = 30.0          # drop morphology nodes farther than this from soma
DISPLAY_NODES = 1200     # max nodes per morphology in the static figure
HTML_NODES = 350         # coarser per-morphology budget for the HTML (file size)
N_CELLS_PNG = 350        # skinned cells in the static figure
N_CELLS_HTML = 250       # skinned cells in the HTML (file-size control)
MARGIN_UM = 6.0          # rendered coordinates clipped to box + this margin

EXC_LABELS = {"PYRAMIDAL", "SPINY_ATYPICAL"}  # spiny => excitatory-like
INH_LABELS = {"INTERNEURON"}


# ---------------------------------------------------------------- morphology
def load_labels() -> dict[str, str]:
    labels = {}
    with open(SOMAS_CSV) as fh:
        for row in csv.DictReader(fh):
            rep = row["proofread_104_rep"]
            if rep and rep != "NULL":
                labels[rep] = row["celltype"]
    return labels


def load_morphologies() -> dict[str, dict]:
    """One entry per cell: combined nodes (µm, soma-centred), segments, label."""
    labels = load_labels()
    cells: dict[str, list[Path]] = {}
    for f in sorted(SWC_DIR.glob("*.swc")):
        cells.setdefault(f.name.split(".")[0], []).append(f)

    raw_max = 0.0
    morphs = {}
    for cid, files in cells.items():
        frags = []
        for f in files:
            a = np.atleast_2d(np.loadtxt(f))
            frags.append(a)
        raw_max = max(raw_max, max(fr[:, 2:5].max() for fr in frags))
        # soma: type-1 node of the largest fragment (fallback: its root)
        main = max(frags, key=len)
        soma_rows = main[main[:, 1] == 1]
        soma = soma_rows[0, 2:5] if len(soma_rows) else main[main[:, 6] == -1][0, 2:5]

        nodes, parents = [], []
        for a in frags:
            base = sum(len(n) for n in nodes)
            idx = {int(r[0]): base + i for i, r in enumerate(a)}
            nodes.append((a[:, 2:5] - soma) * NM_TO_UM)
            parents.extend(idx.get(int(r[6]), -1) for r in a)
        P = np.concatenate(nodes)
        par = np.asarray(parents, dtype=np.int64)

        # Display downsampling: keep every stride-th node (SWC ids run along
        # branches), then connect each kept node to its NEAREST KEPT ANCESTOR
        # so the arbor stays connected instead of fragmenting.
        stride = max(1, math.ceil(len(P) / DISPLAY_NODES))
        keep = np.zeros(len(P), bool)
        keep[::stride] = True
        keep[0] = True
        keep &= np.linalg.norm(P, axis=1) <= R_MAX_UM  # outlier control

        anc = {}
        def nearest_kept(i: int) -> int:
            j, path = par[i], []
            while j >= 0 and not keep[j]:
                if j in anc:  # memoized: jump to the kept ancestor directly
                    path.append(j)
                    j = anc[j]
                    break
                path.append(j)
                j = par[j]
            for q in path:
                anc[q] = j
            return j

        remap = np.full(len(P), -1, int)
        remap[keep] = np.arange(keep.sum())
        segs, par_disp = [], np.full(keep.sum(), -1, dtype=np.int64)
        for i in np.nonzero(keep)[0]:
            j = nearest_kept(int(i))
            if j >= 0 and j != i:
                segs.append((remap[i], remap[j]))
                par_disp[remap[i]] = remap[j]
        morphs[cid] = {"pts": P[keep].astype(np.float32),
                       "segs": np.asarray(segs, dtype=int).reshape(-1, 2),
                       "par": par_disp,
                       "label": labels.get(cid, "UNKNOWN")}
    return morphs, raw_max


def thin(pts: np.ndarray, par: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Coarsen a tree to ~target nodes, reconnecting to nearest kept ancestor."""
    if len(pts) <= target:
        segs = [[i, par[i]] for i in range(len(par)) if par[i] >= 0]
        return pts, np.asarray(segs, dtype=int).reshape(-1, 2)
    stride = math.ceil(len(pts) / target)
    keep = np.zeros(len(pts), bool)
    keep[::stride] = True
    keep[0] = True
    anc: dict[int, int] = {}

    def nearest_kept(i: int) -> int:
        j, path = par[i], []
        while j >= 0 and not keep[j]:
            if j in anc:
                path.append(j)
                j = anc[j]
                break
            path.append(j)
            j = par[j]
        for q in path:
            anc[q] = j
        return j

    remap = np.full(len(pts), -1, int)
    remap[keep] = np.arange(keep.sum())
    segs = []
    for i in np.nonzero(keep)[0]:
        j = nearest_kept(int(i))
        if j >= 0 and j != i:
            segs.append((remap[i], remap[j]))
    return pts[keep], np.asarray(segs, dtype=int).reshape(-1, 2)


def classify(morphs: dict[str, dict]) -> dict[str, str]:
    """Label-based E/I class + geometry cross-check; prints the heuristic result."""
    geom = {}
    for cid, m in morphs.items():
        xy = m["pts"][:, :2]
        r95 = float(np.percentile(np.linalg.norm(xy, axis=1), 95))
        cable = float(np.linalg.norm(
            m["pts"][m["segs"][:, 0]] - m["pts"][m["segs"][:, 1]], axis=1).sum())
        geom[cid] = (r95, cable)

    print("\n[classification] official labels (somas.csv proofread_104_rep):")
    cls = {}
    for cid, m in sorted(morphs.items(), key=lambda kv: -len(kv[1]["pts"])):
        lab = m["label"]
        c = "E" if lab in EXC_LABELS else ("I" if lab in INH_LABELS else "?")
        cls[cid] = c
    from collections import Counter
    print("  label counts:", dict(Counter(m["label"] for m in morphs.values())))
    print("  E/I-like counts:", dict(Counter(cls.values())))

    # geometry cross-check: threshold on radial extent between the two modes
    e_r = sorted(geom[c][0] for c in cls if cls[c] == "E")
    i_r = sorted(geom[c][0] for c in cls if cls[c] == "I")
    print(f"  r95 xy (µm): E-like median {np.median(e_r):.1f} "
          f"[{e_r[0]:.1f},{e_r[-1]:.1f}] | I-like median {np.median(i_r):.1f} "
          f"[{i_r[0]:.1f},{i_r[-1]:.1f}]")
    thr = 0.5 * (np.median(e_r) + np.median(i_r))
    agree = sum(((geom[c][0] > thr) == (cls[c] == "E")) for c in cls)
    print(f"  geometry heuristic (r95 > {thr:.1f} µm => E): agrees with labels on "
          f"{agree}/{len(cls)} cells; labels are used as the classifier")
    return cls


# ------------------------------------------------------------------- skinning
def cell_classes(c: dict) -> np.ndarray:
    """E/I per generated cell from majority of outgoing synapse etypes."""
    n = len(c["node_pos"])
    votes = np.zeros((n, 2), int)
    np.add.at(votes[:, 1], c["pre"], c["etype"] == 1)
    np.add.at(votes[:, 0], c["pre"], c["etype"] == 0)
    out_none = votes.sum(1) == 0
    if out_none.any():  # fall back to incoming majority
        np.add.at(votes[:, 1], c["post"], (c["etype"] == 1) & out_none[c["post"]])
        np.add.at(votes[:, 0], c["post"], (c["etype"] == 0) & out_none[c["post"]])
    p_exc = float((c["etype"] == 1).mean())
    tie = votes.sum(1) == 0
    is_exc = votes[:, 1] >= votes[:, 0]
    is_exc[tie] = np.random.default_rng(SEED).random(tie.sum()) < p_exc
    return is_exc


def skin_circuit(c: dict, morphs: dict, cls: dict, cell_ids: np.ndarray,
                 rng: np.random.Generator,
                 display_nodes: int = DISPLAY_NODES) -> dict[int, dict]:
    by_class = {"E": [k for k, v in cls.items() if v == "E"],
                "I": [k for k, v in cls.items() if v == "I"]}
    is_exc = cell_classes(c)
    skinned = {}
    for i in cell_ids:
        pool = by_class["E" if is_exc[i] else "I"]
        cid = pool[rng.integers(len(pool))]
        m = morphs[cid]
        th = rng.uniform(0, 2 * np.pi)      # random in-plane rotation (about z)
        s = rng.uniform(0.8, 1.2)           # uniform scale jitter
        R = np.array([[math.cos(th), -math.sin(th), 0],
                      [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        xf = lambda P: (P * s) @ R.T + c["node_pos"][i]
        disp, segs = thin(m["pts"], m["par"], display_nodes)
        skinned[int(i)] = {"pts": xf(m["pts"]), "disp": xf(disp), "segs": segs,
                           "soma": c["node_pos"][i], "exc": bool(is_exc[i]),
                           "morph": cid}
    return skinned


def place_synapses(c: dict, skinned: dict[int, dict]) -> dict:
    """Marker at postsynaptic-morphology node nearest the pre->post midpoint."""
    keep = [k for k, (p, q) in enumerate(zip(c["pre"], c["post"]))
            if int(p) in skinned and int(q) in skinned]
    trees = {i: cKDTree(s["pts"]) for i, s in skinned.items()}
    pos, etype, size = [], [], []
    for k in keep:
        p, q = int(c["pre"][k]), int(c["post"][k])
        mid = 0.5 * (c["node_pos"][p] + c["node_pos"][q])
        _, j = trees[q].query(mid)
        pos.append(skinned[q]["pts"][j])
        etype.append(int(c["etype"][k]))
        size.append(float(c["size"][k]))
    return {"pos": np.asarray(pos, np.float32).reshape(-1, 3),
            "etype": np.asarray(etype, np.uint8),
            "size": np.asarray(size, np.float32)}


# ------------------------------------------------------------------ rendering
def _clip(pts: np.ndarray, box: np.ndarray) -> np.ndarray:
    return np.clip(pts, -MARGIN_UM, box + MARGIN_UM)


def render_png(c: dict, skinned: dict[int, dict], syn: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    box = c["box"]
    fig = plt.figure(figsize=(11, 10), facecolor="#0b0e17")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0b0e17")
    for attr in ("xaxis", "yaxis", "zaxis"):
        getattr(ax, attr).pane.set_visible(False)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    for exc, color in ((True, "#e8b98a"), (False, "#9cc3f0")):
        segs = []
        for s in skinned.values():
            if s["exc"] != exc:
                continue
            P = _clip(s["disp"], box)
            segs.extend([(P[i], P[j]) for i, j in s["segs"]])
        rgba = (*matplotlib.colors.to_rgb(color), 0.55)
        ax.add_collection3d(Line3DCollection(segs, colors=[rgba], linewidths=0.4))
        somas = np.array([s["soma"] for s in skinned.values() if s["exc"] == exc])
        ax.scatter(somas[:, 0], somas[:, 1], somas[:, 2], s=4, c=color,
                   alpha=0.9, depthshade=False,
                   label=f"{'excitatory' if exc else 'inhibitory'} cells")

    for e, color, name in ((1, "#ff4d4d", "excitatory synapse"),
                           (0, "#4d7dff", "inhibitory synapse")):
        m = syn["etype"] == e
        P = _clip(syn["pos"][m], box)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2],
                   s=4 + 30 * np.sqrt(syn["size"][m]), c=color, alpha=0.75,
                   depthshade=False, label=f"{name}s (n={m.sum()})")

    ax.set_xlim(-MARGIN_UM, box[0] + MARGIN_UM)
    ax.set_ylim(-MARGIN_UM, box[1] + MARGIN_UM)
    ax.set_zlim(-MARGIN_UM, box[2] + MARGIN_UM)
    ax.set_box_aspect((1, 1, box[2] / box[0]))
    ax.view_init(elev=18, azim=-58)
    ax.set_title(f"H01-skinned generated microcircuit — {len(skinned)} cells, "
                 f"{len(syn['pos'])} synapses", color="#e8e8e8", fontsize=13)
    leg = ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor="#dddddd")
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_html(c: dict, skinned: dict[int, dict], syn: dict, path: Path) -> None:
    import plotly.graph_objects as go

    box = c["box"]
    traces = []
    for exc, color, name in ((True, "#e8b98a", "excitatory cells"),
                             (False, "#9cc3f0", "inhibitory cells")):
        x, y, z = [], [], []
        for s in skinned.values():
            if s["exc"] != exc:
                continue
            P = _clip(s["disp"], box)
            for i, j in s["segs"]:
                x += [P[i, 0], P[j, 0], None]
                y += [P[i, 1], P[j, 1], None]
                z += [P[i, 2], P[j, 2], None]
        traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", name=name,
                                   line=dict(color=color, width=2),
                                   opacity=0.6, hoverinfo="skip"))
        somas = np.array([s["soma"] for s in skinned.values() if s["exc"] == exc])
        traces.append(go.Scatter3d(x=somas[:, 0], y=somas[:, 1], z=somas[:, 2],
                                   mode="markers", name=name + " (soma)",
                                   marker=dict(size=2.5, color=color)))
    for e, color, name in ((1, "#ff4d4d", "excitatory synapses"),
                           (0, "#4d7dff", "inhibitory synapses")):
        m = syn["etype"] == e
        P = _clip(syn["pos"][m], box)
        traces.append(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
            name=f"{name} (n={m.sum()})",
            marker=dict(size=1.5 + 4 * np.sqrt(syn["size"][m]), color=color,
                        opacity=0.8)))
    fig = go.Figure(traces)
    fig.update_layout(
        title=f"H01-skinned generated microcircuit — {len(skinned)} cells, "
              f"{len(syn['pos'])} synapses",
        paper_bgcolor="#0b0e17", font_color="#dddddd",
        scene=dict(xaxis=dict(visible=False, range=[-MARGIN_UM, box[0] + MARGIN_UM]),
                   yaxis=dict(visible=False, range=[-MARGIN_UM, box[1] + MARGIN_UM]),
                   zaxis=dict(visible=False, range=[-MARGIN_UM, box[2] + MARGIN_UM]),
                   bgcolor="#0b0e17",
                   aspectmode="manual",
                   aspectratio=dict(x=1, y=1, z=float(box[2] / box[0]))),
        legend=dict(itemsizing="constant"))
    fig.write_html(path, include_plotlyjs=True)  # self-contained, works offline


# ----------------------------------------------------------------------- main
def main() -> None:
    circuit_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "report" / "chain" / "roi_058" / "circuit.npz")
    VIZ.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    morphs, raw_max = load_morphologies()
    allp = np.concatenate([m["pts"] for m in morphs.values()])
    print(f"[units] raw SWC max coordinate = {raw_max:.0f} "
          f"({'nanometers' if raw_max > 1000 else 'µm?'} -> divided by 1000)")
    print(f"[units] soma-centred µm ranges after conversion + {R_MAX_UM:.0f} µm "
          f"extent cap: min {allp.min(0).round(1)}, max {allp.max(0).round(1)}")
    print(f"[morphs] {len(morphs)} cells loaded "
          f"({sum(len(m['pts']) for m in morphs.values())} display nodes total)")

    cls = classify(morphs)

    c = dict(np.load(circuit_path))
    print(f"\n[circuit] {circuit_path.relative_to(ROOT)}: "
          f"{len(c['node_pos'])} cells, {len(c['etype'])} graph synapses, "
          f"box {c['box'].round(1)} µm")
    is_exc = cell_classes(c)
    print(f"[circuit] inferred cell classes: {is_exc.sum()} excitatory, "
          f"{(~is_exc).sum()} inhibitory "
          f"(majority of outgoing etype; 1=exc per project mapping)")

    # stratified subsample: keep the circuit's E/I mix among skinned cells
    exc_ids = np.where(is_exc)[0]
    inh_ids = np.where(~is_exc)[0]
    for n_cells, tag in ((N_CELLS_PNG, "png"), (N_CELLS_HTML, "html")):
        n_exc = min(len(exc_ids), round(n_cells * len(exc_ids) / len(is_exc)))
        ids = np.sort(np.concatenate([
            rng.choice(exc_ids, n_exc, replace=False),
            rng.choice(inh_ids, n_cells - n_exc, replace=False)]))
        disp_nodes = DISPLAY_NODES if tag == "png" else HTML_NODES
        skinned = skin_circuit(c, morphs, cls, ids, rng, disp_nodes)
        syn = place_synapses(c, skinned)
        n_e = sum(s["exc"] for s in skinned.values())
        print(f"\n[{tag}] skinned {len(skinned)} cells: {n_e} excitatory, "
              f"{len(skinned) - n_e} inhibitory")
        print(f"[{tag}] synapses placed (both ends skinned): {len(syn['pos'])} "
              f"({(syn['etype'] == 1).sum()} exc, {(syn['etype'] == 0).sum()} inh)")
        if tag == "png":
            out = VIZ / "fig6_skinned_microcircuit.png"
            render_png(c, skinned, syn, out)
        else:
            out = VIZ / "skinned_circuit.html"
            render_html(c, skinned, syn, out)
        print(f"[{tag}] wrote {out.relative_to(ROOT)} "
              f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
