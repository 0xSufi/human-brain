# Unified 3D connectome viewer (neuroglancer)

Capstone deliverable: a single interactive 3D scene of the generative
whole-brain model, served locally with Google's neuroglancer (the tool behind
H01/FlyWire). One shared coordinate space: the BigBrain 400 µm voxel grid
(493×583×473 voxels of 400000 nm, ICBM152 2009b symmetric, RAS; affine is a
positive diagonal, so nothing is mirrored). All annotation coordinates are
transformed from MNI mm with `voxel = (mm - [-98.05,-134.05,-72.05]) / 0.4`.

## Run

```bash
pip3 install --user neuroglancer   # once
python3 src/viewer/viewer.py       # from the repo root; Ctrl-C to stop
```

The script prints a `http://127.0.0.1:8897/<token>` URL — open it in a
browser. `--port N` picks another port; `--screenshot` captures headless
verification images to `report/viz/` and exits.

## Layers

| layer | content |
|---|---|
| `bigbrain-anatomy` | grayscale anatomy: full8_200um normalized with the S2 pipeline's `norm_lo_hi`, mean-pooled 2× onto the 400 µm grid (`LocalVolume`, uint8) |
| `parcels` | 100 Schaefer centroids as ellipsoids (r = 1.6 mm), Yeo-7 network colours, parcel name in the description |
| `macro-connectome` | top-200 edges of the 40-subject mean SC (`log1p`), routed on HCP-842 atlas streamlines via `src/s6_field/visualize_fibers.py` (bowed-curve fallback for unmatched edges), inferno colour by weight; cached to `report/viz/macro_edges.json` |
| `microcircuit-roi058` | the generated circuit `report/chain/roi_058/circuit.npz` (2426 cells, 6908 synapses) at TRUE 60 µm scale, box centred on the roi_058 centroid `[52,-16,6]` mm (voxel ~`[375.1, 295.1, 195.1]`). Cells: points, E orange / I blue; synapses: pre→post lines, E red / I blue |
| `morphologies` | ~150 cells of the same circuit skinned with H01 proofread morphologies (`src/s6_field/skin_morphologies.py` loaders), ~30k line segments, same true-scale placement |
| `serotonin-field` | S5 5-HT1a PET values on parcels (network means of the Schaefer-200 map — the two parcellations do not nest by name; documented approximation). Hidden by default; toggle on |

## Navigation

- Left-drag rotate, right-drag pan, scroll zoom. Double-click an annotation
  for its description (parcel name, edge weight + routing provenance, cell
  E/I class, synapse PSD size).
- To reach the microcircuit: set the position (top-right box) to
  `375.1, 295.1, 195.1` and zoom in past the µm scale — the circuit is
  ~0.15 voxels wide on the 400 µm grid, so it only resolves deep into the
  zoom (that is the point: brain → parcel → circuit in one scene).
- Layer checkboxes in the left panel toggle visibility; each annotation
  layer exposes point-size / line-width sliders under its "Rendering" tab.

## Reproducibility

- The exact served scene is dumped to `report/viz/viewer_state.json` on
  every launch.
- Routed macro edges are cached in `report/viz/macro_edges.json`; delete it
  to re-route.
- Verification screenshots: `report/viz/viewer_wholebrain.png`,
  `report/viz/viewer_microcircuit.png` (`--screenshot` mode). NOTE: on this
  machine the selenium/headless-chrome screenshot path hangs (even for a
  trivial one-layer scene), so verification was done over HTTP instead
  (frontend 200, `/neuroglancer/info` volume metadata, and a real decoded
  64³ uint8 data chunk). The `--screenshot` flag is kept for machines with a
  working headless WebGL chrome.

## Notes / gotchas

- neuroglancer 2.41.2 API used: `ng.Viewer`, `ng.CoordinateSpace`,
  `ng.LocalVolume` (image), `ng.LocalAnnotationLayer` with
  `ng.EllipsoidAnnotation` / `ng.PointAnnotation` / `ng.LineAnnotation` /
  `ng.PolyLineAnnotation`, per-annotation colours via an `rgb` annotation
  property + `setColor(prop_color())` shader (idiom confirmed against
  `python/examples/example_annotation_properties.py` in the neuroglancer
  repo).
- `setPointMarkerSize` / `setLineWidth` take SCREEN PIXELS (defaults 5 / 1),
  not coordinate-space units — the layer sliders reflect that.
  `setColor(vec4)` supports alpha; the circuit layer uses a per-annotation
  `alpha` float32 property (1.0 cells, 0.4 synapses).
- Annotation `id`s may be omitted: the frontend auto-generates them
  (`restoreAnnotation` falls back to `makeAnnotationId()`).
- neuroglancer places voxel *i*'s centre at coordinate *i+0.5* while the
  NIfTI affine addresses centres at integer *i* — all annotations carry a
  uniform 0.5 voxel (0.2 mm) offset relative to the nominal NIfTI centre
  convention; invisible at every relevant zoom.
- The server binds 127.0.0.1 only; the printed URL contains the per-process
  auth token.
