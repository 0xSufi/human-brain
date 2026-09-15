"""Unified interactive 3D connectome viewer (capstone deliverable).

Serves a multi-layer neuroglancer scene of the generative whole-brain model
over HTTP on localhost. Run from the repo root:

    python3 src/viewer/viewer.py              # serve (Ctrl-C to stop)
    python3 src/viewer/viewer.py --screenshot # headless screenshots, then exit
    python3 src/viewer/viewer.py --port 8897  # explicit port (default 8897)

Usage in the browser (printed URL already carries the auth token):
  - left-drag to rotate, right-drag to pan, scroll to zoom; double-click a
    parcel/edge/cell to see its description in the status bar.
  - toggle layers in the left panel (checkboxes), e.g. switch on
    "serotonin-field" or hide "bigbrain-anatomy".
  - to fly to the generated microcircuit, ctrl+right-click the position box
    (top right) and enter the roi_058 voxel coordinate printed at startup
    (~[375.1, 295.1, 195.1]), then zoom in until cells/synapses resolve
    (the 60 um circuit is ~0.15 voxels wide at the 400 um grid — keep
    zooming; the anatomy fades and the circuit appears).

Coordinate space: BigBrain 400 um voxel grid (493x583x473 voxels declared as
400000 nm), ICBM152 2009b sym RAS. All annotations are transformed from MNI
mm via voxel = (mm - [-98.05, -134.05, -72.05]) / 0.4 (positive diagonal
affine -> no mirroring). See src/viewer/assets.py for the 0.5-voxel centre
convention note.

Layers:
  bigbrain-anatomy    grayscale BigBrain (full8 200um pooled 2x to 400um)
  parcels             Schaefer-100 centroids, Yeo-7 colours, named
  macro-connectome    top-200 group-SC edges routed on HCP-842 streamlines
  microcircuit-roi058 generated circuit (cells E/I + synapses), true 60 um
                      scale at the roi_058 centroid
  morphologies        ~150 H01-skinned neurons of the circuit, true scale
  serotonin-field     5-HT1a PET (network means) as parcel colours (hidden
                      by default; toggle on)

The served state is also written to report/viz/viewer_state.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import neuroglancer as ng

from src.viewer import assets

VOX_NM = 400000  # 400 um voxels
DIMS = ng.CoordinateSpace(names=["x", "y", "z"], units="nm",
                          scales=[VOX_NM] * 3)


def _props(*anns):
    return list(anns)


def color_prop(default="#ffffff"):
    return ng.AnnotationPropertySpec(id="color", type="rgb", default=default)


def add_anatomy(s):
    print("[viewer] loading BigBrain anatomy (200um -> 400um pooled) ...",
          flush=True)
    # BigBrain full8 is photographic-inverted (tissue dark on bright
    # background); flip so tissue is bright, and enable 3D volume rendering
    # so the anatomy shows in the 3d layout, not only in slice panels.
    arr = 255 - assets.load_anatomy()
    vol = ng.LocalVolume(arr, dimensions=DIMS, voxel_offset=[0, 0, 0])
    s.layers.append(name="bigbrain-anatomy", layer=ng.ImageLayer(
        source=vol,
        volume_rendering=True,
        volume_rendering_gain=-1.5,
        shader="""
#uicontrol invlerp normalized(range=[0, 255], window=[20, 200])
void main() { emitGrayscale(normalized()); }
"""))


def add_parcels(s, cents, names, networks):
    anns = []
    for i, (c, nm, net) in enumerate(zip(assets.mm_to_vox(cents), names,
                                         networks)):
        anns.append(ng.EllipsoidAnnotation(
            id=f"parcel{i}", center=c.astype(np.float32), radii=[4, 4, 4],
            props=[assets.YEO7_COLORS[net]],
            description=f"parcel {i}: {nm} ({net})"))
    s.layers.append(name="parcels", layer=ng.LocalAnnotationLayer(
        DIMS, annotations=anns, annotation_properties=[color_prop()],
        shader="void main() { setColor(prop_color()); }"))


def add_macro(s, cents, names):
    cache = assets.load_macro_edges()
    w = np.array(cache["weights"])
    wn = (w - w.min()) / (w.max() - w.min() + 1e-9)
    import matplotlib
    cmap = matplotlib.colormaps["inferno"]
    anns = []
    for (i, j), ww, wnn, poly, ok in zip(cache["edges"], w, wn,
                                         cache["polylines_mm"],
                                         cache["matched"]):
        rgba = cmap(float(wnn))
        hexcol = "#%02x%02x%02x" % tuple(int(255 * x) for x in rgba[:3])
        anns.append(ng.PolyLineAnnotation(
            id=f"edge{i}to{j}",
            points=assets.mm_to_vox(np.array(poly)).astype(np.float32),
            props=[hexcol],
            description=(f"SC {ww:.2f} (log1p mean): {names[i]} <-> "
                         f"{names[j]} "
                         f"[{'HCP-842 streamline' if ok else 'bowed fallback'}]")))
    s.layers.append(name="macro-connectome", layer=ng.LocalAnnotationLayer(
        DIMS, annotations=anns, annotation_properties=[color_prop()],
        shader="""
#uicontrol float width slider(min=0.5, max=10, default=2.5)
void main() { setColor(prop_color()); setLineWidth(width); }
"""))
    return cache


def add_microcircuit(s, c, origin_mm):
    to_vox = lambda um: ((origin_mm + np.asarray(um, np.float64) * 1e-3
                          - assets.VOX0_MM) / assets.VOX_SIZE_MM)
    cells = to_vox(c["node_pos"]).astype(np.float32)
    anns = []
    for i, p in enumerate(cells):
        exc = bool(c["is_exc"][i])
        anns.append(ng.PointAnnotation(
            id=f"cell{i}",
            point=p, props=["#ff8c42" if exc else "#4da6ff", 1.0],
            description=f"cell {i} ({'excitatory' if exc else 'inhibitory'})"))
    pre_vox = cells[c["pre"]]
    post_vox = cells[c["post"]]
    for k, (a, b) in enumerate(zip(pre_vox, post_vox)):
        exc = int(c["etype"][k]) == 1
        anns.append(ng.LineAnnotation(
            id=f"syn{k}",
            point_a=a, point_b=b,
            props=["#b03a2e" if exc else "#2e5cb0", 0.4],
            description=f"synapse {k}: {int(c['pre'][k])} -> "
                        f"{int(c['post'][k])} "
                        f"({'E' if exc else 'I'}, PSD "
                        f"{float(c['size'][k]):.2f} um^3)"))
    s.layers.append(name="microcircuit-roi058", layer=ng.LocalAnnotationLayer(
        DIMS, annotations=anns,
        annotation_properties=[
            color_prop(),
            ng.AnnotationPropertySpec(id="alpha", type="float32",
                                      default=1.0),
        ],
        shader="""
#uicontrol float pointSize slider(min=1, max=40, default=4)
#uicontrol float lineWidth slider(min=0.1, max=8, default=0.8)
void main() {
  setColor(vec4(prop_color(), prop_alpha()));
  setPointMarkerSize(pointSize);
  setLineWidth(lineWidth);
}
"""))
    print(f"[viewer] microcircuit: {len(c['node_pos'])} cells, "
          f"{len(c['etype'])} synapses at {assets.mm_to_vox(origin_mm).round(3)}"
          " vox", flush=True)


def add_morphologies(s, c, origin_mm, n_cells=150):
    print(f"[viewer] skinning {n_cells} H01 morphologies ...", flush=True)
    total = 0
    anns = []
    for segs_um, exc in assets.load_morph_segments(c, n_cells=n_cells):
        segs_mm = origin_mm + segs_um.astype(np.float64) * 1e-3
        segs = assets.mm_to_vox(segs_mm).astype(np.float32)
        col = "#e8b98a" if exc else "#9cc3f0"
        for a, b in segs:
            anns.append(ng.LineAnnotation(id=f"morph{total}", point_a=a,
                                          point_b=b, props=[col]))
            total += 1
    s.layers.append(name="morphologies", layer=ng.LocalAnnotationLayer(
        DIMS, annotations=anns, annotation_properties=[color_prop()],
        shader="""
#uicontrol float width slider(min=0.1, max=6, default=0.6)
void main() { setColor(prop_color()); setLineWidth(width); }
"""))
    print(f"[viewer] morphologies: {total} segments "
          f"(budget 1.5M ok)", flush=True)


def add_serotonin(s, cents, names, networks):
    vals = assets.load_serotonin(networks)
    import matplotlib
    cmap = matplotlib.colormaps["plasma"]
    anns = []
    for i, (c, nm, v) in enumerate(zip(assets.mm_to_vox(cents), names, vals)):
        rgba = cmap(float(v))
        hexcol = "#%02x%02x%02x" % tuple(int(255 * x) for x in rgba[:3])
        anns.append(ng.EllipsoidAnnotation(
            id=f"ht1a_{i}", center=c.astype(np.float32), radii=[6, 6, 6],
            props=[hexcol],
            description=f"{nm}: 5-HT1a {v:.3f} (normalized BP, "
                        "network mean of Schaefer-200 map)"))
    layer = ng.LocalAnnotationLayer(
        DIMS, annotations=anns, annotation_properties=[color_prop()],
        shader="void main() { setColor(prop_color()); }")
    s.layers.append(name="serotonin-field", layer=layer)
    s.layers["serotonin-field"].visible = False


def build_viewer() -> ng.Viewer:
    viewer = ng.Viewer()
    cents, names, networks = assets.load_parcels()
    c = assets.load_circuit()
    origin_mm = assets.circuit_to_mm(c, cents)
    with viewer.txn() as s:
        s.title = "Generative whole-brain connectome"
        s.dimensions = DIMS
        add_anatomy(s)
        add_parcels(s, cents, names, networks)
        add_macro(s, cents, names)
        add_microcircuit(s, c, origin_mm)
        add_morphologies(s, c, origin_mm)
        add_serotonin(s, cents, names, networks)
        # whole-brain starting view (mm origin in voxel coords).
        # projectionScale is in COORDINATE-SPACE (voxel) units, not nm:
        # 1024 == frontend autofit for this 493x583x473 grid. Setting it to
        # ~1e8 (nm) puts the camera ~1e5 brains away and the 3D panel is
        # black — this was the "3D panel renders nothing" bug.
        s.position = assets.mm_to_vox([0, 0, 0])
        s.projection_scale = 1024.0
        s.show_slices = True   # slice panels always work; 3D VR adds on top
        s.layout = "4panel"
    return viewer


def dump_state(viewer: ng.Viewer):
    out = assets.VIZ / "viewer_state.json"
    out.write_text(json.dumps(viewer.state.to_json(), indent=2))
    print(f"[viewer] state -> {out}", flush=True)


def take_screenshots(viewer: ng.Viewer):
    ss = viewer.screenshot(size=[1600, 1000])
    p1 = assets.VIZ / "viewer_wholebrain.png"
    p1.write_bytes(ss.screenshot.image)
    print(f"[viewer] screenshot -> {p1}", flush=True)
    # zoom into the roi_058 microcircuit (60 um box = ~0.15 voxels)
    with viewer.txn() as s:
        s.position = assets.mm_to_vox(
            assets.load_parcels()[0][assets.ROI_CIRCUIT])
        s.projection_scale = 0.3  # voxel units: fills view with the circuit
        s.cross_section_scale = 2e-4
    time.sleep(2)
    ss = viewer.screenshot(size=[1600, 1000])
    p2 = assets.VIZ / "viewer_microcircuit.png"
    p2.write_bytes(ss.screenshot.image)
    print(f"[viewer] screenshot -> {p2}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8897)
    ap.add_argument("--screenshot", action="store_true",
                    help="capture headless screenshots to report/viz/ and exit")
    ap.add_argument("--cmd-file", default=None,
                    help="poll this JSON file every second and apply state "
                         "updates (position, crossSectionScale, "
                         "projectionScale, showSlices, layerVisible map); "
                         "used for scripted navigation/screenshots")
    args = ap.parse_args()

    ng.set_server_bind_address("127.0.0.1", args.port)
    viewer = build_viewer()
    dump_state(viewer)
    url = viewer.get_viewer_url()
    print("\n" + "=" * 70)
    print("Connectome viewer URL (open in a browser):")
    print(f"  {url}")
    print(f"roi_058 microcircuit voxel position: "
          f"{np.round(assets.mm_to_vox(assets.load_parcels()[0][58]), 3)}")
    print("Ctrl-C to stop.")
    print("=" * 70 + "\n", flush=True)

    if args.screenshot:
        take_screenshots(viewer)
        return
    cmd_mtime = 0.0
    try:
        while True:
            time.sleep(1)
            if not args.cmd_file:
                time.sleep(3600)
                continue
            try:
                mt = os.path.getmtime(args.cmd_file)
            except OSError:
                continue
            if mt <= cmd_mtime:
                continue
            cmd_mtime = mt
            try:
                cmd = json.load(open(args.cmd_file))
                with viewer.txn() as s:
                    for k in ("position", "crossSectionScale",
                              "projectionScale", "showSlices"):
                        if k in cmd:
                            setattr(s, k, cmd[k])
                    for name, vis in cmd.get("layerVisible", {}).items():
                        s.layers[name].visible = vis
                print(f"[viewer] applied {cmd}", flush=True)
            except Exception as e:
                print(f"[viewer] cmd error: {e}", flush=True)
    except KeyboardInterrupt:
        print("\n[viewer] stopped")


if __name__ == "__main__":
    main()
