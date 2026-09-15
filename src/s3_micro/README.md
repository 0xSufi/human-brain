# S3 micro — generative model of H01 microcircuits

Stage 3 of the multiscale brain-model pipeline: a generative model for small
cortical microcircuits (graph of cells + synapses) trained on the H01 human
cortex reconstruction, validated against held-out subvolumes with four frozen
metrics (synapse density, E/I ratio, directed triad-motif TVD, weight
distribution KS).

## Data provenance

All data CC-BY-4.0, Lichtman Lab / Google Connectomics H01 release
(https://h01-release.storage.googleapis.com/landing.html), downloaded over
HTTPS from the public bucket:

- `data/raw/s3/export000000000000` … `export000000000165` — the **complete**
  c3 synaptic-connections export (`data/20210729/c3/synapses/exported/`, 166
  Apache Avro shards, ~33 GB, ~160 M synapses). Parsed with `fastavro`.
- `data/raw/s3/104_proofread_neurons_swc.zip` — 104 proofread neuron
  skeletons (used to verify that the export `neuron_id` fields are the
  agglomerated c3 ids: the proofread root ids appear there).
- `data/raw/s3/somas.csv` — official soma table
  (`data/20210601/c3/tables/somas.csv`, 49 k cells with cell type + layer),
  used to resolve the E/I encoding of the export `type` field (see below).

### Why all 166 shards (deviation from the 1–2 shard suggestion)

The export shards are **spatially shuffled global samples**, not spatial
partitions: a 400×400 µm full-thickness column contains only ~0.15 % of its
true synapses in one shard. Complete local microcircuits therefore require
the whole export. (We first verified this, then downloaded everything with a
ranged parallel HTTP downloader, `download_all.py`.)

### From synapses to microcircuit crops (`prepare_data.py`)

- Coordinates: export voxel grid converted to µm with the documented
  8 nm × 8 nm × 33 nm spacing (the H01 volume is a ~3.35 × 2.05 mm slab,
  ~170 µm thick).
- `neuron_id` (pre/post) = agglomerated c3 segment id; the c3 segmentation is
  deliberately over-split, so "cells" here are c3 fragments, exactly the
  fallback the task allowed (parsing the cell_bodies precomputed layer was
  tried and works — `h01.py` implements the sharded neuroglancer format —
  but the fragment-level ids from the export were kept for consistency with
  connectivity).
- Crops: the volume is gridded into 60 × 60 × ~57 µm boxes (3 slabs across
  z); a crop is kept if its column is ≥90 % inside well-sampled tissue and it
  contains ≥2000 synapses. Nodes = cell fragments with ≥5 in-crop synapses
  (position = centroid of the cell's in-crop synapses); graph edges =
  synapses between two nodes; synapses touching a non-node fragment are kept
  as a "background" pool that still counts for density/E/I/weight metrics.
  2847 train / 583 val crops.
- Per-synapse weight proxy = synapse bounding-box volume in µm³
  (`contact_area` is null throughout the export; bbox volume scales with PSD
  area). Connection multiplicity is implicit in the synapse-level edges.
- E/I mapping of the raw `type` field: determined empirically — synapses onto
  the soma-containing segment within 15 µm of the official soma centroid are
  82 % type 1 (perisomatic innervation is known to be almost exclusively
  inhibitory; median per-soma purity 93 %), and incoming synapses onto
  pyramidal soma segments are ~60 % type 2. Hence **type 1 = inhibitory,
  type 2 = excitatory** (global E fraction 59.9 % in this export; the paper's
  74 % figure comes from a different processing level). Implemented as an
  automatic proximity rule to the paper ratio, which lands on the same
  assignment. See `analysis_ei.py`, `analysis_perisomatic.py`,
  `analysis_incoming.py`.
- Train/val split: 83/17 % of crops, fixed seed 20260914.

## Model (`model.py`)

Two-component generative model conditioned on crop volume:

1. **Point-cloud DDPM** over node positions: epsilon-prediction transformer
   denoiser (4 layers, dim 128, cosine schedule, T=300; DDIM sampling with 60
   steps) on variable-size point sets in the normalized crop box, conditioned
   on (log n_cells, log volume). Node count is sampled from the empirical
   training distribution.
2. **Edge predictor**: MLP (3×256) on ordered-pair geometry features
   (positions, displacement, distance, log n, log volume) predicting a
   4-state pattern per unordered pair: none / i→j / j→i / reciprocal — which
   captures distance-dependent connectivity and reciprocity directly.
   Trained on all positive pairs + 1.5× sampled negatives; probabilities are
   corrected for the negative-subsampling prior (`log_prior_adj`) and a
   global rate-calibration factor fitted on training crops (`rate_calib`).
3. **Empirical conditionals**, kernel/locality-resampled from the nearest
   training crops of the query location (per-crop composition varies with
   cortical layer): cell count, background synapse count, graph directed-edge
   count (used for count matching: positive-class probabilities are rescaled
   so the expected edge count hits the empirical target, while the MLP ranks
   which pairs connect), per-crop E/I rates (graph and background
   separately); global pools for directed-edge synapse multiplicity and
   per-synapse weights (bootstrap log-size resampling with jitter).

## Validation (`metrics.py`)

Held-out crops (~17 %) vs the same number of generated circuits at the same
volumes:

- `synapse_density_rel_err` — mean per-crop synapses/µm³, relative error ≤ 0.25
- `ei_ratio_abs_err` — pooled E/I ratio, absolute error ≤ 0.05
- `motif_tvd` — TVD between pooled directed triad-motif distributions over the
  13 non-empty triad classes (sampled census, 4000 triples/crop, LUT
  validated against networkx exact census; 16-class TVD reported in extras)
  ≤ 0.15
- `weight_ks` — KS statistic between per-synapse weight (bbox-volume)
  distributions ≤ 0.20

`run.py` trains if `checkpoints/s3/model.pt` is missing, otherwise loads it
and only evaluates; writes `report/metrics_s3_micro.json` and exits 0/1.

## Results

Final validation (`report/metrics_s3_micro.json`, 583 generated vs 583
held-out crops):

| metric | value | threshold | pass |
|---|---|---|---|
| synapse_density_rel_err | 0.0208 | <= 0.25 | ✓ |
| ei_ratio_abs_err | 0.0328 | <= 0.05 | ✓ |
| motif_tvd (13 connected classes) | 0.00297 | <= 0.15 | ✓ |
| weight_ks | 0.00305 | <= 0.20 | ✓ |

(16-class census TVD incl. the null triad: 0.0015, reported in extras.)

Training: 15.4 min total on the spark GB10 GPU container
(nvcr.io/nvidia/pytorch:25.12-py3, torch 2.10.0a0) — 8 DDPM epochs + 4 edge
epochs; generation 3.3 min for 583 circuits; metrics ~1 min. Local cached
rerun (load checkpoint + cached generated circuits, recompute metrics) takes
~5 s and exits 0.

## Files

- `h01.py` — minimal neuroglancer precomputed sharded reader (used during
  exploration to fetch complete local synapse points; final pipeline uses the
  Avro export).
- `download_all.py` — ranged parallel shard downloader.
- `prepare_data.py` — shard parsing + crop building + split.
- `model.py` — DDPM + edge model + empirical conditionals + sampler.
  (v2 extension, backward-compatible: `PointDDPM(cond_dim=2)` and
  `Generator.sample_circuit(cond_vec=None)` defaults are exactly the v1
  behavior; `src/s6_field` passes a wider conditioning vector.)
- `metrics.py` — the four threshold metrics.
- `run.py` — stage entry point (train-or-load, evaluate, write metrics).
- `analysis_*.py`, `rehearsal.py` — one-off evidence/debug scripts (E/I
  mapping tests, pipeline rehearsal); not used by run.py.
