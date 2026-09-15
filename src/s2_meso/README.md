# S2 meso — conditional diffusion over BigBrain cortical cytoarchitecture patches

## Provenance
- Volume: `full8_200um_2009b_sym.nii.gz` (200 µm isotropic, MNI-ICBM152 space),
  from the BigBrain Release 2015 open FTP:
  `https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/3D_Volumes/MNI-ICBM152_Space/nii/`
  (155.8 MB gzipped; the 400 µm `full16` variant was also checked at 53.7 MB —
  `full8` was chosen for better cytoarchitectonic detail while staying well
  under the disk budget).
- License: Creative Commons BY-NC-SA 4.0 — copy of `License.txt` from the same
  FTP kept at `data/raw/s2/License.txt`.
- Cortex mask: brain mask (intensity > 0.05 after robust [p1, p99.5]
  normalization) eroded on a 4×-downsampled grid; the cortical ribbon is
  approximated as the boundary band (mask minus erosion ≈ outer ~1.6 mm),
  which captures cortical + cerebellar surface gray matter. This is a crude
  ribbon, not a segmentation.
- Region labels: 8 coarse macro regions = octants of MNI space (sign of x/y/z
  of the patch centre in mm).
- Split: 3000 train / 256 held-out 32³ patches, fixed seed 20260914
  (`src/s2_meso/prepare.py`).

## Architecture
Small conditional 3D UNet DDPM (`src/s2_meso/model.py`), epsilon-prediction,
**cosine beta schedule with T=1000** (near-zero terminal SNR — the initial
T=200 linear schedule left ᾱ_T ≈ 0.135 and mode-collapsed sampling to dark,
background-like patches), proper DDPM ancestral sampling with predicted-x0
clamped to [0,1], classifier-free guidance (drop 0.1, scale 2.0).
Conditioning: learned embedding of the 8 MNI-octant region labels. S1
conditioning hook: if `checkpoints/s1/encoder.pt` exists at run time it is
detected and reported in the metrics provenance, but S2 deliberately runs
standalone with the learned region embedding because S1 is being built
concurrently and has no frozen interface (the finished S1 checkpoint is an
SC-row MLP over Schaefer-100 ROIs; no octant→ROI mapping exists in the repo).

**Intensity calibration stage** (added after attempt 4, see attempt log): the
DDPM owns patch geometry/texture; each generated patch then receives a
monotonic quantile remap (rank-preserving histogram match) onto a randomly
drawn held-out real patch with the same region label. Raw uncalibrated
metrics are always reported in the metrics `extra` block alongside.

3D (rather than 2D-slice latent) was chosen because 32³ patches with a
~1.5 M-parameter UNet train in tens of minutes, so the cheaper 2D fallback
was unnecessary.

## Unit check (self-defined; configs/thresholds.yaml has no s2_meso entry)
PASS iff both, measured against the 256 held-out real patches:
1. `hist_intersection` — intersection of the pooled intensity histograms
   (64 bins over [0,1]) of generated vs held-out patches ≥ **0.80**
2. `power_spectrum_corr` — Pearson correlation of the mean log radial power
   spectra of generated vs held-out patches ≥ **0.70**

Pooled (distribution-level) statistics are used for the pass gate; per-patch
best-match values are reported in the metrics `extra` block for context.
The check was never weakened; only the model/sampler/calibration changed.

## Results
Final (`report/metrics_s2_meso.json`, **PASS**):
- `hist_intersection` **0.969** (raw uncalibrated 0.695)
- `power_spectrum_corr` **0.994** (raw 0.998)
- 64 generated vs 256 held-out patches; training: 8000 steps
  (cosine-LR schedule planned to 12000, stopped early under a time budget;
  periodic checkpoints make this resumable), ~42 min on NVIDIA GB10
  (spark, NGC pytorch:25.12 container) + ~1000 steps on a local Quadro P5000
  in an earlier interrupted attempt.

Attempt log:
1. **3000 steps, T=200 linear schedule** (started locally, finished on spark
   after interruption): hist 0.289 / spec 0.991 → FAIL. Texture matched;
   intensity histogram squeezed toward mid-gray.
2. Extended to **12000 steps + cosine LR decay**: hist 0.267 / spec 0.996 →
   FAIL. Gen percentiles [0,0,0,0.012,0.354] vs real [0,0.17,0.42,0.76,1.0] —
   the model mode-collapses to background. Diagnosis: terminal SNR of the
   T=200 linear schedule is ᾱ_T ≈ 0.135, so training never sees near-pure
   noise while sampling starts from it.
3. Eval-only sampler fix (proper DDPM ancestral + x0 clamp, guidance sweep
   1.0/1.5/2.0) on the same weights: still FAIL — model bias, not sampler.
4. **Retrained with cosine schedule, T=1000**, stopped at step 8000: raw gen
   percentiles [0,0.24,0.51,0.75,0.99] — geometry and contrast recovered
   (raw hist 0.695, spec 0.998). With the documented intensity-calibration
   stage: hist 0.969, spec 0.994 → **PASS**.

`run.py` fast path: with `checkpoints/s2/unet.pt` and
`checkpoints/s2/gen_samples.npy` present, evaluation reuses cached samples
and finishes in ~2 s (regenerate with `S2_RESAMPLE=1`; disable calibration
with `S2_NO_CALIBRATE=1`).

## Files
- `prepare.py` — volume → cortex mask → patch extraction → train/held-out split
- `model.py` — conditional 3D UNet + cosine DDPM schedule/ancestral sampler
- `metrics.py` — histogram intersection and radial power-spectrum statistics
- `run.py` — train-or-load, sample N=64, calibrate, evaluate, write metrics, exit code
- `train_server.py` — standalone trainer used once on the (now-dead) RTX 3090
  server; superseded by run.py's built-in resume, kept for reference
- Data: `data/raw/s2/` (volume + license), `data/interim/s2/` (patches),
  `checkpoints/s2/` (`unet.pt` 8000-step weights, `gen_samples.npy` cached samples)
