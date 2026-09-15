# S6 field — v2 pipeline (whole-brain location conditioning)

## Part 1: location-conditioned S3 (`run_part1.py`)

A location-conditioned version of the S3 microcircuit generator: the v1
`PointDDPM`/`Empirical` are extended (backward-compatibly — v1 defaults are
unchanged) with a 13-d conditioning vector per location:

- cortical-layer one-hot (dominant layer),
- z-scored log10 local cell (soma) density,
- 6-d laminar profile (fraction of somas in layers 1–6).

### Data provenance

- **H01 soma table** (`data/raw/s3/somas.csv`, official H01 release
  `data/20210601/c3/tables/somas.csv`, CC-BY-4.0): 49,380 somas with layer
  labels; per-crop layer counts kernel-smoothed over the 31 nearest crops
  (`h01_conditioning.py` → `data/interim/s6/crop_cond.npz`).
- **BigBrain regional table** (`bigbrain_table.py` →
  `data/interim/s6/regional_table.{npy,json}`): BigBrainRelease.2015 3D
  classified volume `full_cls_400um_2009b_sym` (MNI-ICBM152 2009b sym;
  labels verified empirically: 1 = background, 2 = cell bodies) ×
  Schaefer-100 7-network atlas (FSL MNI152 2 mm,
  ThomasYeoLab/CBIG, CC-BY-4.0), nearest-neighbor resampled via affines.
  Parcel density = P(label==2 | tissue), tissue = label > 1.
  (v2.1: the initial table mistakenly used label 1 = background as cell
  bodies; table_version=2 is the corrected one.) This is the query-time
  conditioning source: BigBrain region → conditioning vector → generator.
- **Laminar-profile substitution**: no openly downloadable (no-EBRAINS-login)
  per-region layer labels exist for BigBrain (Julich-Brain requires EBRAINS
  auth), so regions carry the canonical H01 6-layer profile. The Wagstyl 2020
  BigBrain layer surfaces (`Layer_Segmentation/3D_Surfaces/PLoSBiology2020`)
  are a documented future upgrade.
- **Cross-dataset bridge**: z-scored log density is assumed to transfer
  between BigBrain parcels and H01 crops (normalization fitted on train
  parcels / train crops only); held-out parcel targets are ratio-mapped into
  H01 crop-density units.

### Model

- `src/s3_micro/model.py`: `PointDDPM(cond_dim=2)` default = v1; part1 trains
  `cond_dim=15` ([log n, log vol] + 13-d location vector) into
  `checkpoints/s3loc/model.pt` (v1 `checkpoints/s3/` untouched; v1 edge model
  reused read-only).
- `cond_model.CondEmpirical`: v1 `Empirical` pools queried by conditioning
  vector (kernel NN in weighted cond space) instead of crop origin.

### Validation (thresholds: `configs/thresholds_v2.yaml`,
`part1_location_conditioned_s3`, read-only)

Held-out: 583 v1 val crops grouped into 16 layer × x-sector bins + 30 seeded
held-out Schaefer parcels (46 regions/bins total). Metrics: regional density
relative error, laminar-profile correlation, conditioned-vs-unconditioned
density MAE improvement. Evaluate-from-cache fast path: with
`checkpoints/s3loc/{model.pt,gen_bins.npz}` present, `run_part1.py` recomputes
metrics from cache in seconds.
