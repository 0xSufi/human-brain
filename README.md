# human-brain

A multi-scale computational pipeline for analysing and modelling brain structure. The work is organised into successive stages that move from the macro scale down to the micro scale, and then on to dynamics, chemical, and field representations. Each stage reads shared configuration, produces a set of metrics, and the results are collected into reports.

Two generations of the pipeline are present: the original stages (`s1`–`s5`) driven by `run_all.sh`, and a later "v2" set of parts under `s6_field`, driven by `run_all_v2.sh`.

## Layout

```
configs/                 Pipeline and threshold configuration (YAML)
  pipeline.yaml
  thresholds.yaml
  thresholds_v2.yaml
report/                  Generated metrics output (JSON)
  metrics_s1_macro.json … metrics_s5_chemical.json
  metrics_v2_part1.json … metrics_v2_part4.json
run_all.sh               Run the original s1–s5 pipeline
run_all_v2.sh            Run the v2 (s6_field) pipeline
src/
  common/                Shared helpers (io)
  demo/                  run_demo.py — small demonstration entry point
  report/                build_report.py — assemble metrics into a report
  s1_macro/              Macro scale: prepare_data, run
  s2_meso/               Meso scale: prepare, model, metrics, run, train_server
  s3_micro/              Micro scale: data download, H01, several analyses,
                         model, metrics, rehearsal, run
  s4_dynamics/           Dynamics: data, model, run
  s5_chemical/           Chemical: fields, run
  s6_field/              Field / v2: conditioning, chain, run_part1…run_part4,
                         report builder, and visualisers
  viewer/                Asset loading and viewer
```

Most stages follow a common shape: a `prepare`/`data` step, a `model`, a `metrics` step, and a `run.py` that ties them together. Several stages carry their own `README.md` (`s1_macro`, `s2_meso`, `s3_micro`, `s4_dynamics`, `s5_chemical`, `s6_field`, `viewer`) with stage-specific notes.

The `s3_micro` stage includes analyses over connectome-style data — cell counts, excitatory/inhibitory (E/I) balance, incoming connections, perisomatic and soma E/I — alongside an `h01` module and a `download_all` step for fetching inputs.

The `s6_field` stage adds conditioning (`cond`, `cond_model`, `h01_conditioning`, `prep_cond`), a chain and field API, a `part4_s1dit` sub-model, a v2 report builder, and a collection of visualisers for connectomes, fibers, full-brain, flywire- and H01-style renderings, as well as a BigBrain table and skin/morphology helpers.

## Running

The pipeline is Python with shell orchestration. Configuration lives in `configs/` and generated metrics are written to `report/`.

Run the original pipeline:

```sh
bash run_all.sh
```

Run the v2 pipeline:

```sh
bash run_all_v2.sh
```

These scripts invoke the per-stage `run.py` entry points. Individual stages can be run on their own via their `run.py`; see each stage's `README.md` for details. A smaller demonstration is available through `src/demo/run_demo.py`, and reports can be assembled with `src/report/build_report.py` (or `src/s6_field/build_report_v2.py` for the v2 parts).

Some stages (notably `s3_micro`) fetch their input data first — see `download_all.py` — so a stage may need its data preparation step to run before its analysis.

## Dependencies

- **Python 3** — all pipeline and analysis code under `src/`.
- **Bash** — the `run_all*.sh` orchestration scripts.
- **YAML** configuration in `configs/`.

The `model.py` / `train_server.py` modules indicate a model-training component, and the `s6_field` visualisers produce rendered output; specific third-party libraries are not declared here.

---

*This README was generated from the repository's contents by [committer](https://github.com/) when the project was mirrored; it had none of its own. It describes the code as inferred from file structure, not from the author's own words.*
