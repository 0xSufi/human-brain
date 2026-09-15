# S5 — Chemical (serotonin receptor fields)

## Data provenance (real data, no fallback used)

Open-access in vivo PET receptor atlases of Beliveau et al. 2017 (*J Neurosci*
37(1):120–128), fetched with `neuromaps` from the public OSF repository
(no credentials):

| Map | neuromaps annotation | Receptor | Stored raw file (data/raw/s5/) |
|---|---|---|---|
| 5-HT1a | `source='beliveau2017', desc='cumi101', space='fsaverage', den='164k'` | 5-HT1a ([11C]CUMI-101 BP) | `source-beliveau2017_desc-cumi101_*_feature.func.gii` |
| 5-HT2a | `source='beliveau2017', desc='cimbi36', space='fsaverage', den='164k'` | 5-HT2a ([18F]Cimbi-36 BP) | `source-beliveau2017_desc-cimbi36_*_feature.func.gii` |

Note: beliveau2017 has no `altanserin` desc (altanserin belongs to savli2012);
within beliveau2017 the 5-HT2a tracer map is `cimbi36`.

Parcellation: Schaefer-2018 200-parcel / 7-network fsaverage annotations
(`lh/rh.Schaefer2018_200Parcels_7Networks_order.annot`, CBIG GitHub repo,
raw files in `data/raw/s5/`). Vertex values are averaged within each parcel
and min-max normalized per map to [0, 1].

Cached artifacts:
- `data/interim/s5/serotonin_field.npy` — (200, 2) array, columns [ht1a, ht2a]
- `data/interim/s5/serotonin_field.json` — parcellation + provenance sidecar
- `checkpoints/s5/surrogate_ei.npz` — cached surrogate E/I connectivity matrix

## API (src/s5_chemical/fields.py)

- `load_serotonin_field(query=None)` — dict with `field` (200×2 normalized
  densities), `parcel_names`, `weights`. `query` may be a parcel index
  (int), parcel name (str), or `('lh'|'rh', vertex_index)` tuple → returns
  that unit's (2,) density vector.
- `perturb_field(field, delta)` — field scaled by `(1 + delta)`, clipped to
  [0, 1] (e.g. `delta=0.5` = +50%).
- `modulation_vector(field)` — per-unit signed gain prior
  `m = w_2a·ht2a − w_1a·ht1a` with `w_1a=1.0` (Gi/o, inhibitory),
  `w_2a=0.5` (Gq, excitatory). Net cortical prior is 5-HT1a-dominated and
  inhibitory (mean m = −0.168; 89.5% of parcels negative).

## Unit check (src/s5_chemical/run.py)

Perturbation demo: +50% serotonin-field perturbation applied to a dynamics
model with per-unit gains `g_i = 1 + 0.6·m_i`. Prefers an S4 dynamics-operator
checkpoint (`checkpoints/s4/dynamics_operator.pt`) when present and loadable;
S4 was still being built in parallel, so the run used the built-in surrogate:
a stochastic E/I rate network (200 units = 200 Schaefer parcels, 80/20 E/I,
spectral radius 0.9, tanh nonlinearity, σ=0.15 drive noise). The real
end-to-end demo lives in `src/demo/` (separate stage).

Metrics (this run):

| metric | value | threshold | verdict |
|---|---|---|---|
| `frac_units_changed` | 0.93 | ≥ 0.10 | pass |
| `mean_signed_effect` | −0.0133 | sign = inhibitory prior (−) | pass |
| `sign_consistent` | true | true | pass |

`python3 src/s5_chemical/run.py` → `report/metrics_s5_chemical.json`, exit 0.
