"""V2 part 3: query-API validation suite.

Runs reconstruct() over >= 50 coordinates (cortex via Schaefer-100 centroids,
subcortex + cerebellum via canonical MNI points) x 2 receptor states, checks
per-query latency and exact determinism under fixed seed, then writes
report/query_suite_results.json + report/metrics_v2_part3.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from src.common.io import write_metrics, exit_for
from src.s6_field.field_api import reconstruct
from src.s6_field.cond import prep_centroids

OUT = ROOT / "report" / "query_suite_results.json"
SEED = 20260914

# Canonical extra-cortical MNI points (mm): thalamus, caudate, hippocampus,
# pons, cerebellar hemispheres + vermis.
EXTRA_CORTICAL = [
    (10, -18, 8, "thalamus_L"), (-10, -18, 8, "thalamus_R"),
    (12, 10, 12, "caudate_L"), (-12, 10, 12, "caudate_R"),
    (26, -24, -14, "hippocampus_L"), (-26, -24, -14, "hippocampus_R"),
    (0, -28, -32, "pons"),
    (24, -60, -30, "cerebellum_R"), (-24, -60, -30, "cerebellum_L"),
    (0, -52, -26, "cerebellar_vermis"),
]


def build_coordinate_suite(n_cortical: int = 44) -> list[tuple]:
    cents = prep_centroids()
    idx = np.linspace(0, 99, n_cortical).round().astype(int)
    coords = [(float(cents[i][0]), float(cents[i][1]), float(cents[i][2]),
               f"schaefer_{i:03d}") for i in idx]
    return coords + EXTRA_CORTICAL


def main() -> None:
    t_start = time.time()
    with open(ROOT / "configs" / "thresholds_v2.yaml") as f:
        th = yaml.safe_load(f)["part3_query_api"]

    coords = build_coordinate_suite()
    states = [None, {"delta": 0.5}]

    # warmup (loads checkpoints into the module cache; excluded from latency)
    reconstruct(*coords[0][:3], seed=SEED)

    results, latencies = [], []
    for x, y, z, name in coords:
        for state in states:
            r = reconstruct(x, y, z, receptor_state=state, seed=SEED)
            lat = r["provenance"]["latency_s"]
            latencies.append(lat)
            results.append({
                "name": name, "coord": [x, y, z],
                "receptor_state": state,
                "path": r["provenance"]["generator_path"].split(" ")[0],
                "n_cells": int(len(r["circuit"]["node_pos"])),
                "n_synapses": int(len(r["circuit"]["pre"])),
                "activity_shape": list(r["activity"].shape),
                "latency_s": round(lat, 2),
            })
            assert lat <= th["latency_max_seconds_per_query"], \
                f"latency gate breached at {name}: {lat:.1f}s"

    # determinism: one cortical + one extra-cortical coordinate, run twice
    det_ok = True
    for probe in [coords[0], EXTRA_CORTICAL[0]]:
        a = reconstruct(*probe[:3], receptor_state={"delta": 0.5}, seed=SEED)
        b = reconstruct(*probe[:3], receptor_state={"delta": 0.5}, seed=SEED)
        det_ok &= np.array_equal(a["circuit"]["node_pos"],
                                 b["circuit"]["node_pos"])
        det_ok &= np.array_equal(a["activity"], b["activity"])

    n_queries = len(results)
    metrics = {
        "n_coordinates": len(coords),
        "n_queries": n_queries,
        "n_receptor_states": len(states),
        "n_cortical_chain": sum(1 for r in results
                                if r["path"] == "cortical_chain"),
        "n_extra_cortical": sum(1 for r in results
                                if r["path"] == "extra-cortical"),
        "latency_max_s": round(max(latencies), 2),
        "latency_mean_s": round(float(np.mean(latencies)), 2),
        "determinism_exact": bool(det_ok),
        "suite_minutes": round((time.time() - t_start) / 60, 1),
    }
    passed = (metrics["n_coordinates"] >= th["n_coordinates_min"]
              and metrics["n_receptor_states"] >= th["n_receptor_states"]
              and metrics["latency_max_s"] <= th["latency_max_seconds_per_query"]
              and det_ok)
    OUT.write_text(json.dumps({"metrics": metrics, "queries": results},
                              indent=2))
    write_metrics("v2_part3", metrics, passed,
                  "Query suite over Schaefer-100 centroids + canonical "
                  "extra-cortical MNI points x {baseline, +50% 5-HT}; "
                  "reconstruct() in src/s6_field/field_api.py",
                  extra={"thresholds_v2": th})
    print(json.dumps(metrics, indent=2))
    exit_for(passed)


if __name__ == "__main__":
    main()
