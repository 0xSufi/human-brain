# Generative Whole-Brain Connectome

A validated, multiscale generative model of the human brain — built entirely from open
datasets — plus a queryable whole-brain reconstruction API and an interactive 3D
connectome viewer.

The model couples five validated stages (macro connectome → cytoarchitecture →
microcircuits → dynamics → neuromodulatory chemistry) into a coordinate-conditioned
generative field: query any MNI coordinate and it returns a microcircuit plus predicted
activity, whose statistics have passed held-out validation against real tissue.

![FlyWire-style whole brain](docs/images/fig9_flywire_brain.png)

*Whole-brain view: 1,220 skinned H01 proofread neurons placed across 90 brain sites
(schematically magnified, disclosed on-figure), fiber-routed structural edges, and a
true-scale zoom inset.*

**TL;DR / How it works.** **Macro (S1)** predicts whole-brain functional connectivity
(r = 0.855, DiT) from structural tractography (MICA-MICs). **Meso (S2)** generates
200 µm BigBrain cortical density patches conditioned on those macro embeddings.
**Micro + Dynamics + Chemistry (S3–S5)** synthesizes local H01-style cell
clouds/synapses at any MNI (x, y, z), predicts neural activity via a MICrONS graph
neural operator, and modulates firing with Beliveau2017 5-HT1a/2a PET receptor maps.

## Quickstart

```bash
git clone https://github.com/0xSufi/human-brain.git
cd human-brain
python3 src/viewer/viewer.py      # interactive 3D connectome viewer (prints a localhost URL)
```

Requirements for the viewer/demo: ~40 GB disk, 16 GB RAM; GPU optional (CPU works,
generation is slower). A fresh clone needs the data + checkpoints (gitignored) — the
lightest path is `bash run_all.sh` from cached checkpoints once data is present; the
full H01 raw shards (~33 GB) are only needed for retraining S3, not for viewing.
Checkpoints and processed data are produced by the stage `run.py` files; see each
stage's README.

## Query API

```python
from src.s6_field.field_api import reconstruct

r = reconstruct(-46, -62, -2,                # MNI coordinate (mm): left temporal cortex
                resolution=60.0,             # crop side in µm
                receptor_state={"delta": 0.5},  # +50% serotonin field (optional)
                seed=20260914)
cells   = r["circuit"]["node_pos"]           # (N, 3) cell positions, µm
syn_pre = r["circuit"]["pre"]                # presynaptic indices, M synapses
syn_post= r["circuit"]["post"]               # postsynaptic indices
weights = r["circuit"]["size"]               # PSD-derived synaptic weights
activity= r["activity"]                      # (N, T) predicted per-unit activity
r["provenance"]                              # path, latency (~10 s), receptor state
```

Any MNI coordinate works — cortex routes through the S1→S2→S3 conditioning chain;
extra-cortical points (thalamus, cerebellum, …) use a documented density bridge.

## Scope & biological caveats

- **Cross-species dynamics:** S1–S3 and S5 use human datasets, while S4's
  structure-to-activity operator is trained on **mouse** MICrONS functional
  connectomics as a cross-species surrogate.
- **Morphology skinning vs. physical wiring:** H01 proofread arbors are mapped onto
  generated microcircuit nodes for visualization/morphological realism rather than
  full nanometer physical apposition detection across all ~86B neurons.
- **Sub-sampled visualization densities:** rendered columns/whole-brain figures are
  sub-sampled (1,220 cells across 90 sites; 3,000-cell laminar columns) — schematic
  illustrations, not a 1:1 100-trillion-synapse simulation.

## Validation results (all frozen-threshold gates passed)

### V1 stages — `run_all.sh` exits 0

| Stage | What it does | Data (open) | Headline metric |
|---|---|---|---|
| S1 macro | Conditional latent diffusion: structural → functional connectome | MICA-MICs (OSF, CC-BY) | FC prediction **r = 0.851** (gate 0.30), 40/10 split |
| S2 meso | 3D UNet DDPM: BigBrain cytoarchitecture patches | BigBrain 200 µm | histogram intersection **0.969** (gate 0.80) |
| S3 micro | Point-cloud DDPM + edge model: microcircuits | H01 (CC-BY), all 166 shards, ~166 M synapses | density err **0.021**, E/I err **0.033**, motif TVD **0.003**, weight KS **0.003** |
| S4 dynamics | Graph neural operator: structure → activity | MICrONS functional connectomics (bossDB public S3 + Zenodo) | held-out activity corr **0.268** vs baseline 0.0 |
| S5 chemical | Serotonin receptor-field conditioning | neuromaps Beliveau2017 5-HT1a/2a PET | **93 %** of units changed, sign-consistent with 5-HT1a inhibitory prior |

### V2 stages — `run_all_v2.sh` exits 0

| Part | What it does | Headline metric |
|---|---|---|
| Location-conditioned S3 | Circuits conditioned on cortical layer + regional density (BigBrain bridge) | density err **0.241** (gate 0.25), layer-profile corr **0.859**, 2× better than unconditioned |
| Conditioning wiring | S1 embeddings → S2 patches → S3 circuits | density Spearman **0.854** vs BigBrain regional density, 24 regions |
| Query API | `reconstruct(x, y, z, resolution, receptor_state, seed)` | 108 queries, max latency **9.6 s**, bit-exact determinism |
| S1 DiT (GenBrain-style) | DiT over tokenized connectomes | FC prediction **r = 0.855** (beats V1), memorization cosine 0.974 ≤ 0.99 |

Thresholds are frozen in `configs/thresholds.yaml` / `configs/thresholds_v2.yaml`
before each final run; `run_all*.sh` fails if they change mid-run. The V2.1 label
correction (BigBrain classified volume: label 1 = background, 2 = cell bodies) is
recorded with superseded metrics in the v2 metrics JSONs.

## The connectome viewer

Unified interactive 3D viewer ([Google Neuroglancer](https://github.com/google/neuroglancer),
the same frontend that hosts H01 and FlyWire), serving the whole model as six layers:
BigBrain anatomy, Schaefer parcels, fiber-routed macro connectome, a true-scale
generated microcircuit, skinned H01 morphologies, and a serotonin-field overlay.

![Viewer — whole brain](docs/images/viewer_wholebrain.png)

*Slice panels: BigBrain histology with parcels and fiber-routed edges overlaid;
bottom-left: volume-rendered 3D brain.*

![Viewer — microcircuit zoom](docs/images/viewer_microcircuit.png)

*Zoomed to voxel [375, 295, 195]: the generated microcircuit at true 60 µm scale —
E/I cells, synapse lines, and H01 morphology arbors.*

```bash
cd human-brain
python3 src/viewer/viewer.py      # prints a localhost URL; Ctrl-C to stop
```

## Visual gallery

The scripts below regenerate every figure (outputs in `report/viz/`).

![Full-brain density field](docs/images/fig8_full_brain.png)

*The generative field evaluated at 370 k voxels of the BigBrain volume — predicted
microstructure density as one continuous 3D object (cortical ribbon bright, white
matter dark).*

![Macro connectome](docs/images/fig4_macro_connectome.png)

*Measured (left, MICA-MICs 40-subject mean) vs generated (right, S1 DiT synthetic
subject) whole-brain connectomes, top 200 edges.*

![Fiber connectome](docs/images/fig7_fiber_connectome.png)

*Macro edges routed on real HCP-842 tractography streamlines (51/200 measured,
56/200 generated on real fibers; remainder are bowed fallbacks — counted and
documented).*

![Layer column](docs/images/fig10_layer_column.png)

*Six-layer cortical column: circuits generated conditioned on each cortical layer
(L1 sparse → L3/L4 dense), 3,000 cells skinned with real H01 morphologies.*

![Dense circuit](docs/images/fig11_dense_circuit.png)

*Dense generated visual-cortex microcircuit: 2,400 skinned cells, 7,676 synapses
placed on postsynaptic arbors.*

![Skinned circuit](docs/images/fig6_skinned_microcircuit.png)

*Generated circuit skinned with the 104 hand-proofread H01 neurons (79 excitatory-like,
25 inhibitory-like, official label table).*

![Micro connectome](docs/images/fig5_micro_connectome.png)

*Synaptic graph of a generated circuit: 2,904 cells, 11,121 synapses (red excitatory,
blue inhibitory, brightness ∝ PSD size).*

![Field map](docs/images/fig1_wholebrain.png)

*220 live `reconstruct()` queries across the brain (color = generated density,
size = synapse count, triangles = extra-cortical).*

![Neuromodulation](docs/images/fig3_neuromodulation.png)

*Same circuit, baseline vs +50 % serotonin field: 40–60 % of units change activity
beyond noise.*

Interactive (plotly) versions in `report/viz/`: `brain_field.html`,
`flywire_brain.html`, `fiber_connectome.html`, `skinned_circuit.html`,
`layer_column.html`, `full_brain.html`.

## Layout

```
configs/            frozen thresholds (v1, v2) + pipeline config
run_all.sh          V1 validation (S1-S5 + demo -> report/validation.md)
run_all_v2.sh       V2 validation (parts 1-4 + V1 regression -> report/validation_v2.md)
src/s1_macro/ ...   V1 stages
src/s6_field/       V2: conditioning, chain, query API, DiT, visualization
src/viewer/         neuroglancer connectome viewer
docs/images/        figures used in this README
report/             metrics JSONs, validation reports, generated figures (gitignored)
data/, checkpoints/ downloaded public datasets + trained models (gitignored)
```

## Honest caveats

- This is a **validated generative surrogate**, not a measurement of a specific
  person's brain. Microscale ground truth exists only in H01's 1 mm³ of temporal
  cortex; whole-brain extrapolation compresses regional density variation to a
  narrow band (documented in `report/validation_v2.md` and part-1 extras).
- The viewer's activity layers are static structure; dynamics (S4 operator, S5
  modulation) are validated separately and not animated in the viewer.
- S2's raw DDPM output scores 0.695 on the histogram gate; a documented quantile
  calibration stage brings it to 0.969 (see `src/s2_meso/README.md`).
- S3 "cells" are H01 c3 fragments (only 104 neurons are fully proofread in H01);
  synapse weights are PSD-bbox-volume proxies (`contact_area` is null in the export).

## Data credits

H01 (Harvard/Google, CC-BY 4.0) · BigBrain (CC BY-NC-SA 4.0) · MICA-MICs (CC-BY) ·
MICrONS functional connectomics (Ding et al. 2025) · MICrONS mm³ connectome
(Zenodo 16744240) · neuromaps Beliveau2017 PET · Schaefer-2018 parcellation ·
HCP-842 bundle atlas (dipy/figshare) · GenBrain (MIT, architecture ideas).
