# Baseline and null checks

Scripts that show what each validation gate can and cannot distinguish. They
read the cached data/checkpoints and change nothing. Run from the repo root:

```bash
python3 checks/baseline_s1_s2.py              # S1 group-mean FC; S2 smoothed-noise patches
python3 checks/baseline_s1dit_specificity.py  # S1 DiT: own-subject vs other-subject, nearest-train cosine
python3 checks/baseline_s3_random_graph.py    # S3 random graph with counts from a random training tile
CUDA_VISIBLE_DEVICES= python3 checks/baseline_s4_no_graph.py   # S4 graph-free ridge + graph shuffle (CPU)
CUDA_VISIBLE_DEVICES= python3 checks/null_demo_perturbation.py # demo "units changed" with no perturbation
```

Results from 2026-12-10 are quoted in the top-level README under
"What 'validated' means here".
