"""Shared stage contract: config loading, metrics writing, threshold access.

Every stage's run.py must:
  1. train or load a cached checkpoint (checkpoints/<stage>/),
  2. evaluate on held-out data,
  3. call write_metrics(stage, metrics, passed, provenance),
  4. exit 0 on pass, 1 on fail.
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(name: str) -> dict:
    with open(ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def thresholds() -> dict:
    return load_yaml("thresholds.yaml")


def pipeline_cfg() -> dict:
    return load_yaml("pipeline.yaml")


def write_metrics(stage: str, metrics: dict, passed: bool, provenance: str,
                  extra: dict | None = None) -> Path:
    """Write report/metrics_<stage>.json. `provenance` records exactly which
    dataset was used (or the synthetic stand-in, per the goal's stop rule)."""
    out = ROOT / "report" / f"metrics_{stage}.json"
    payload = {
        "stage": stage,
        "metrics": metrics,
        "thresholds": thresholds().get(stage, {}),
        "pass": bool(passed),
        "data_provenance": provenance,
    }
    if extra:
        payload["extra"] = extra
    out.write_text(json.dumps(payload, indent=2))
    print(f"[{stage}] {'PASS' if passed else 'FAIL'} -> {out}")
    return out


def exit_for(passed: bool) -> None:
    sys.exit(0 if passed else 1)
