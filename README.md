# Generative Whole-Brain Connectome

> [!WARNING]
> **Synthetic data. This is not a reconstruction, scan or measurement of a real human brain.**
>
> The connectomes, cytoarchitecture patches and microcircuits shown and returned here are
> *in silico* samples drawn from generative models: denoising diffusion probabilistic
> models, combined with empirical resampling of some circuit statistics. The models were
> trained on open neuroimaging and electron-microscopy datasets. Their outputs are
> statistical samples from learned distributions and do not correspond to the brain of
> any individual.
>
> - **No synaptic-resolution map of a whole human brain exists.** The only human
>   microscale training data come from about 1 mm³ of temporal cortex from a single
>   donor (H01). Circuits generated for any other region are extrapolations with no
>   ground truth to compare against.
> - **Activity is simulated, not recorded.** Activity traces come from a generic
>   excitatory/inhibitory rate-network simulation run on the generated graph. They are
>   not fitted to human electrophysiology or imaging.
> - **Figures are schematic renderings of model samples.** Cell counts are sub-sampled,
>   spatial scale is magnified, and real H01 neuron morphologies are attached to
>   synthetic nodes for display only. Measured data appear only as reference or
>   comparison layers (BigBrain histology, the Schaefer parcellation, HCP-842
>   tractography streamlines, the MICA-MICs group-mean connectome, PET receptor maps).
> - **Not for clinical, diagnostic or anatomical reference use.**

A research prototype of a multiscale generative model of the human brain — built
entirely from open datasets — plus a queryable whole-brain reconstruction API and an
interactive 3D connectome viewer.

The model chains five stages (macro connectome → cytoarchitecture → microcircuits →
dynamics → neuromodulatory chemistry) into a coordinate-conditioned generative field:
query an MNI coordinate and it returns a generated microcircuit plus simulated activity.

> **"Validated" has a narrow meaning in this repo.** Each stage has a script that
> computes a few summary statistics and compares them with a pass/fail threshold
> written down beforehand; every such gate passed. That is an engineering acceptance
> test. It is not evidence that the generated circuits or activity are biologically
> accurate, and several gates are also passed by trivial baselines. See
> [What "validated" means here](#what-validated-means-here) before relying on any number
> below.

![FlyWire-style whole brain](docs/images/fig9_flywire_brain.png)

*Whole-brain view: 1,220 skinned H01 proofread neurons placed across 90 brain sites
(schematically magnified, disclosed on-figure), fiber-routed structural edges, and a
true-scale zoom inset.*

**TL;DR / How it works.** **Macro (S1)** predicts whole-brain functional connectivity
(r = 0.855, DiT) from structural tractography (MICA-MICs). **Meso (S2)** generates
200 µm BigBrain cortical density patches conditioned on those macro embeddings.
**Micro + Dynamics + Chemistry (S3–S5)** synthesizes local H01-style cell
clouds/synapses for the cortical parcel containing an MNI (x, y, z), simulates activity
on the generated circuit with a generic E/I rate network, and scales that network's
gain with Beliveau2017 5-HT1a/2a PET receptor maps. A graph network trained on mouse
MICrONS data (S4) is evaluated separately and is not used by the query API.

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
activity= r["activity"]                      # (N, T) simulated per-unit activity (rate network)
r["provenance"]                              # path, latency (~10 s), receptor state
```

Any MNI coordinate returns a result, with these limits:

- Cortical coordinates are mapped to one of the 100 Schaefer parcels, and the circuit
  depends only on the parcel and the seed, so there are 100 distinct cortical outputs
  per seed. In the default path the S3 circuit is conditioned on a BigBrain
  cell-fraction table; the S2 patch is generated and saved but does not feed S3.
- Extra-cortical points (thalamus, cerebellum, …) use the cortical H01-trained
  generator with a density target taken from the local BigBrain cell fraction.
- `resolution` is recorded in `provenance` but does not change the output (crops are
  always 60 µm).
- `activity` comes from a stochastic E/I rate-network simulation on the generated
  graph, not from the S4 model.
- Known bug: the serotonin modulation is looked up with a Schaefer-100 parcel index in
  a Schaefer-200 table (`src/s6_field/field_api.py`), so it is taken from the wrong
  parcel.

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

## What "validated" means here

In this repo, "validated" means: `run_all.sh` and `run_all_v2.sh` exited 0 on
2026-09-15, i.e. each stage's summary statistics met the thresholds in
`configs/thresholds*.yaml`. The runs load cached checkpoints and, for S2, S3 and the
S1 DiT, cached generated samples, then recompute the metrics.

It does **not** mean any of the following:

- **Better than a simple baseline.** The gates compare against fixed thresholds, not
  baselines. Where a baseline was run afterwards (table below, scripts in `checks/`),
  it often matches or beats the model.
- **Biologically accurate outside the training data.** Human microscale ground truth
  exists only in H01's 1 mm³ of temporal cortex from one person. For every other brain
  location there is nothing to compare a generated circuit against.
- **Validated end to end.** Stages are gated one at a time. No test checks the combined
  output of `reconstruct()` against data; the query-API gate checks latency,
  determinism and coverage only.
- **Independently replicated.** One run, one machine, one seed (20260914), by the
  author. Data and checkpoints are not in the repository.

What each gate measures, and what was found when baselines were run on 2026-12-10:

| Stage | What the gate compares | What it does not show |
|---|---|---|
| S1 macro, S1 DiT | Edge-wise correlation between predicted FC and the FC of 10 held-out subjects (0.851, DiT 0.855; gate 0.30 / 0.80) | Predicting the training-group mean FC for everyone scores **0.871**, higher than both models. DiT predictions correlate as well with other subjects as with their own (0.8548 vs 0.8551), so there is no evidence of subject-specific structure→function prediction. |
| S1 DiT memorization | Max cosine between any generated FC and any training subject ≤ 0.99 (measured 0.974) | Real held-out subjects reach at most 0.79 to their nearest training subject; generated samples range 0.89–0.97. The gate would pass output far closer to the training set than a real person is. The network-profile gate (0.986) is cohort-level; the per-subject value is 0.871, below the 0.90 threshold. |
| S2 meso | Pooled intensity-histogram intersection and radial power-spectrum correlation vs 256 held-out patches (0.969, 0.994) | The histogram is measured after each generated patch is quantile-remapped onto a held-out real patch, the set it is then scored against. Smoothed Gaussian noise put through the same step scores **0.969** and 0.975–0.999. Without the remap the model scores 0.695, below the 0.80 gate. The S2 thresholds live in `src/s2_meso/run.py`, not in the frozen file. |
| S3 micro | Synapse density, E/I ratio, triad-motif distribution and synapse-size distribution of 583 generated crops vs 583 held-out H01 crops | Held-out crops are 60 µm tiles interleaved with training tiles in the same tissue block (nearest training tile is adjacent). Synapse counts, edge counts, E/I rates and sizes are resampled from nearby training tiles; the neural networks only place cells and choose which pairs connect. A random graph with counts copied from a random training tile passes three of the four gates (density 0.035, motif 0.009, size KS 0.032; E/I 0.070 misses the 0.05 gate). |
| S4 dynamics | Correlation between predicted and real responses of held-out mouse neurons on held-out movie clips (0.268; gate 0.20) | The task is imputation: the model is given the simultaneously recorded responses of the other 70 % of neurons on the same clips. The frozen baseline is a constant prediction, which is 0 by definition. A per-neuron ridge regression on the same 16 population components, with no graph, scores **0.296**. Shuffling the graph drops the model to 0.117, so it does use the wiring. Mouse data; not used in the query API. |
| S5 chemical | Whether scaling the receptor field by +50 % changes a 200-unit random rate network, in the direction of the hand-coded 5-HT1a/2a sign weights | No measurement of serotonin's effect on activity is involved. The gain is defined as a function of the field, so this is a software check that the perturbation propagates. |
| V2 location-conditioned S3 | Generated cell density vs target density over 16 held-out H01 bins and 30 held-out parcels (0.241; gate 0.25) | For the H01 bins the target is measured (error 0.124). For the parcels the "real" value is the conditioning target computed from BigBrain cell fraction, not a measurement (error 0.303). The layer-profile correlation is the mean over 3 regions. |
| V2 conditioning wiring | Spearman between generated density and BigBrain regional cell fraction, 24 parcels (0.854) | The same table supplies the conditioning input, so this checks that the generator follows its input. |
| V2 query API | 108 queries complete, max latency under 120 s, identical output for identical seed | Software properties only. |

On "frozen": the scripts fail if a thresholds file changes *during* a run. The
repository history cannot show that thresholds were fixed before results were seen
(the commits holding thresholds, stage code and results all carry the same timestamp,
a day after the stated freeze date), and the stage READMEs record that
models, samplers and the S2 calibration step were revised after failed attempts.

In the demo, "fraction of units changed" counts units whose shift exceeds the shift
between two baseline runs. With no perturbation at all that count is 54 %; with +50 %
serotonin it is 61 % (`checks/null_demo_perturbation.py`).

## Gate results (all thresholds met)

### V1 stages — `run_all.sh` exits 0

| Stage | What it does | Data (open) | Headline metric |
|---|---|---|---|
| S1 macro | Conditional latent diffusion: structural → functional connectome | MICA-MICs (OSF, CC-BY) | FC prediction **r = 0.851** (gate 0.30), 40/10 split |
| S2 meso | 3D UNet DDPM: BigBrain cytoarchitecture patches | BigBrain 200 µm | histogram intersection **0.969** after quantile remap onto held-out patches (raw 0.695; gate 0.80) |
| S3 micro | Point-cloud DDPM + edge model: microcircuits | H01 (CC-BY), all 166 shards, ~166 M synapses | density err **0.021**, E/I err **0.033**, motif TVD **0.003**, weight KS **0.003** |
| S4 dynamics | Graph network: wiring + co-recorded activity of other neurons → held-out neurons' activity (mouse) | MICrONS functional connectomics (bossDB public S3 + Zenodo) | held-out activity corr **0.268** vs constant baseline 0.0 |
| S5 chemical | Serotonin receptor-field gain scaling of a random rate network | neuromaps Beliveau2017 5-HT1a/2a PET | **93 %** of units changed, sign matches the hand-coded 5-HT1a inhibitory prior |

### V2 stages — `run_all_v2.sh` exits 0

| Part | What it does | Headline metric |
|---|---|---|
| Location-conditioned S3 | Circuits conditioned on cortical layer + regional density (BigBrain bridge) | density err **0.241** (gate 0.25), layer-profile corr **0.859**; the conditioned density lookup has half the error of a global mean |
| Conditioning wiring | S1 embeddings → S2 patches → S3 circuits | density Spearman **0.854** vs BigBrain regional density, 24 regions |
| Query API | `reconstruct(x, y, z, resolution, receptor_state, seed)` | 108 queries, max latency **9.9 s**, bit-exact determinism |
| S1 DiT (GenBrain-style) | DiT over tokenized connectomes | FC prediction **r = 0.855** (V1 0.851; training-mean baseline 0.871), memorization cosine 0.974 ≤ 0.99 |

Thresholds are in `configs/thresholds.yaml` / `configs/thresholds_v2.yaml` (S2's are in
`src/s2_meso/run.py`); `run_all*.sh` fails if the YAML files change mid-run. The V2.1 label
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

*Same circuit, baseline vs +50 % serotonin field. The "units changed" count is 40–60 %;
about 50 % is expected from noise alone under this measure.*

Interactive (plotly) versions in `report/viz/`: `brain_field.html`,
`flywire_brain.html`, `fiber_connectome.html`, `skinned_circuit.html`,
`layer_column.html`, `full_brain.html`.

## Layout

```
configs/            frozen thresholds (v1, v2) + pipeline config
run_all.sh          V1 gates (S1-S5 + demo -> report/validation.md)
run_all_v2.sh       V2 gates (parts 1-4 + V1 regression -> report/validation_v2.md)
checks/             baseline and null checks for the gates
src/s1_macro/ ...   V1 stages
src/s6_field/       V2: conditioning, chain, query API, DiT, visualization
src/viewer/         neuroglancer connectome viewer
docs/images/        figures used in this README
report/             metrics JSONs, validation reports, generated figures (gitignored)
data/, checkpoints/ downloaded public datasets + trained models (gitignored)
```

## Honest caveats

- This is a **generative surrogate that passes its own stage-level gates** (see
  [What "validated" means here](#what-validated-means-here)), not a measurement of a
  specific person's brain. Microscale ground truth exists only in H01's 1 mm³ of temporal
  cortex; whole-brain extrapolation compresses regional density variation to a
  narrow band (documented in `report/validation_v2.md` and part-1 extras).
- The viewer's activity layers are static structure; dynamics (S4 model, S5
  modulation) are gated separately and not animated in the viewer.
- S2's raw DDPM output scores 0.695 on the histogram gate; a quantile remap onto
  held-out real patches brings it to 0.969, as it does for smoothed noise (see
  `src/s2_meso/README.md`).
- S3 "cells" are H01 c3 fragments (only 104 neurons are fully proofread in H01);
  synapse weights are PSD-bbox-volume proxies (`contact_area` is null in the export).

## Data credits

H01 (Harvard/Google, CC-BY 4.0) · BigBrain (CC BY-NC-SA 4.0) · MICA-MICs (CC-BY) ·
MICrONS functional connectomics (Ding et al. 2025) · MICrONS mm³ connectome
(Zenodo 16744240) · neuromaps Beliveau2017 PET · Schaefer-2018 parcellation ·
HCP-842 bundle atlas (dipy/figshare) · GenBrain (MIT, architecture ideas).
