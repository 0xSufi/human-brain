# S4 Dynamics — structure-conditioned neural operator for activity prediction

Stage 4 of the multiscale generative brain-model prototype. A relational
graph neural network maps circuit structure (EM-derived connectivity + static
node features) plus a dynamic drive (concurrently recorded activity of
context units) to the activity traces of held-out units on held-out stimulus
clips.

## Data provenance

**Real MICrONS data, openly downloadable, no credentials.**

- Functional + paired structural data: *Functional connectomics reveals
  general wiring rule in mouse visual cortex* (Ding et al. 2025, Nature,
  [doi:10.1038/s41586-025-08840-3](https://doi.org/10.1038/s41586-025-08840-3))
  supporting release, public `bossdb-open-data` S3 bucket (linked from
  [microns-explorer.org/cortical-mm3](https://www.microns-explorer.org/cortical-mm3)):
  - `functional_connectomics/node_and_edge_properties/v1/node_data_v1.pkl`
    — 12,894 EM-coregistered functional units; `in_vivo_mean_resp` is the
    trial-averaged in vivo two-photon calcium response to 120 natural-movie
    clips; plus nucleus position, layer, brain area.
  - `.../v1/edge_data_v1.pkl` + `readme_v1.md` (column documentation).
- Full connectome (for wiring context): [Zenodo
  16744240](https://zenodo.org/records/16744240), *Connectomics of (part of)
  the MICrONS mm3 dataset*, v3.0.0 (MICrONS v1412), open download:
  `microns_mm3_connectome_v1412.h5` — 50,948 neurons, 7.46M condensed
  synaptic edges, cell types, soma positions.
- Functional units are matched to connectome vertices by soma position
  (KD-tree, <= 500 nm; 11,483 of 12,894 units match).

Routes tried first, per the stage brief: (a) AllenInstitute
MICrONS_workshop_neuroai2024 → all programmatic functional access goes
through CAVE (account-gated); (b) microns-explorer download pages → the
bossdb-open-data links above (used); the full two-photon DataJoint database
image on the same bucket is 104 GB and did not fit local disk; (c) Zenodo
16744240 (used for the connectome wiring). **No synthetic stand-in was
used.**

The 120 clips are the same stimulus battery across scans (the source
publication computes signal correlations for cross-scan pairs), so all units
share one clip axis and the EM graph connects them across scans/areas.

## Graph construction (data/interim/s4/dataset.pt)

- **Nodes**: 11,483 matched functional units (largest connected component).
- **Edges**, two real-wiring relations:
  1. `direct`: condensed connectome synaptic edges between functional units
     (295,063 edges, weight = log1p synapse count);
  2. `coupling`: top-30 cosine overlap of each unit's synaptic-partner
     profile (shared pre/post partners across the full 50,948-neuron
     connectome; 355,973 edges).
- **Static node features**: standardized soma xyz, layer and brain-area
  one-hots (functional release), E/I classification + cell-type one-hots and
  in/out degree + synapse-count statistics (connectome).
- **Traces**: `in_vivo_mean_resp`, 120 clips, z-scored per unit using
  train-window statistics only.

## Splits and baseline (seed 20260914)

- **Units**: 70% context (recorded, provide dynamic input) / 30% target
  (held out, predicted). Targets with no context neighbor are dropped.
- **Clips**: first 70% (84 clips) train, last 30% (36 clips) held out for
  evaluation; the last 12 train clips are a validation window for model
  selection.
- **Baseline** (`mean_per_unit`, frozen in `configs/thresholds.yaml`):
  predict each unit's training-window mean. A constant prediction has zero
  variance, so its Pearson correlation with held-out truth is 0 by
  definition; `baseline_corr = 0` and `corr_improvement = s4_corr`.

## Architecture

`DynamicsGNN` (pure PyTorch, no torch_geometric):

- node input per clip `t`: context units' z-scored traces over clips
  `[t-K, t+K]` (K=8; target units zero-filled + mask bit) ⊕ global drive
  channels (16 PCA scores of the context-population response at clip `t`,
  fit on context units' train window only) ⊕ static features;
- 3 residual relational GraphSAGE-style message-passing layers (hidden 128,
  dropout 0.1), separate aggregation weights per edge relation, symmetrized
  row-normalized adjacencies;
- readout MLP → per-unit activity at `t`.

Trained with MSE on target units over the train window (Adam lr 1e-3,
weight decay 1e-4, cosine schedule, 14 epochs x 20 steps of 32 clips),
early-stopped on validation-window correlation. Checkpoint cached in
`checkpoints/s4/model.pt`.

## Results

Final (attempt 2, `report/metrics_s4_dynamics.json`):

- **s4_corr = 0.268** (mean held-out Pearson corr over 3,443 target units,
  36 held-out clips; threshold min_abs_corr 0.20)
- **baseline_corr = 0.0**, **corr_improvement = 0.268** (threshold 0.05)
- **PASS**. Trained 40.5 min on NVIDIA GB10 (spark, docker
  `nvcr.io/nvidia/pytorch:25.12-py3`), 20 epochs; best val_corr 0.303.

Attempt log:
1. Direct edges only (8,128 proofread `Connected` pairs from edge_data),
   40 epochs, no weight decay, hidden 128 (Quadro P5000): train MSE 0.14 but
   held-out s4_corr 0.059 — FAIL (overfit to train clips; graph too sparse).
2. Added full-connectome direct edges (295k) + partner-profile coupling
   edges (356k) + cell-type/degree features + weight decay + val-based model
   selection, hidden 192, trained on GB10. Zero-order neighbor probe on
   coupling edges alone gives mean held-out corr 0.225 before training;
   trained model reaches 0.268 — PASS.

`run.py` keeps a cached-eval fast path: with `checkpoints/s4/model.pt`
present it skips training and re-evaluates from the checkpoint in ~2 s, so
`run_all.sh` passes without retraining.

## Usage

```bash
python3 src/s4_dynamics/run.py   # downloads data on first run (~1.3 GB)
```

Files: `run.py` (pipeline contract), `data.py` (download + graph building),
`model.py` (relational GNN), this README. Raw data in `data/raw/s4/`, built
dataset in `data/interim/s4/dataset.pt`.
