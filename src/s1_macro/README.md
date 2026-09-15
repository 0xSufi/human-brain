# S1 macro: SC -> FC conditional latent diffusion

- Data: MICA-MICs processed connectomes (CC-BY), OSF node https://osf.io/j532r/,
  `micapipe_MICs_v1.1.zip` (micapipe v1.1 derivatives). Per-subject structural
  connectomes (iFOD2-40M + SIFT2, dwi space) and resting-state functional
  connectomes, `schaefer100` parcellation (100 ROIs). Raw zip in
  `data/raw/s1/`; stacked arrays in `data/interim/s1/{sc,fc}.npy`.
- Prep: `python3 src/s1_macro/prepare_data.py` (auto-run by run.py if needed).
- Model: SC encoder (per-region MLP over SC rows + learned region-index
  embeddings, mean-pooled, LayerNorm) -> 128-d latent; x0-parameterized DDPM
  (T=300) denoiser MLP generates the 4950-dim FC upper-triangle vector.
  Prediction = posterior mean over 8 samples.
- Split: 40 train / 10 test subjects, seed 20260914 (configs/pipeline.yaml).
- Run: `python3 src/s1_macro/run.py` (trains if no checkpoints/s1/model.pt,
  else loads it; ~4 min on a Quadro P5000).
- Metric: edge-wise Pearson r between predicted and held-out FC (upper
  triangle), averaged over the 10 test subjects; pass if >= 0.30.
- Checkpoints: `checkpoints/s1/model.pt` (encoder+denoiser+norm stats),
  `checkpoints/s1/encoder.pt` (standalone SC encoder for later stages).
- Result: see `report/metrics_s1_macro.json`.
