"""Assemble report/validation_v2.md from v2 part metrics + v1 regression.

Exit 0 only if all four v2 parts passed and v1's run_all.sh passed
(run_all_v2.sh runs v1 before this script; we re-check its report here).
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PARTS = ["v2_part1", "v2_part2", "v2_part3", "v2_part4"]


def main() -> None:
    report = ROOT / "report"
    with open(ROOT / "configs" / "thresholds_v2.yaml") as f:
        thresh = yaml.safe_load(f)

    lines = [
        "# Validation report v2 — queryable whole-brain reconstruction",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"V2 thresholds frozen at: {thresh.get('frozen_at', 'unknown')}",
        "",
    ]
    all_pass = True
    for part in PARTS:
        p = report / f"metrics_{part}.json"
        if not p.exists():
            lines.append(f"## {part}: MISSING\n")
            all_pass = False
            continue
        m = json.loads(p.read_text())
        all_pass &= m["pass"]
        lines.append(f"## {part}: {'PASS' if m['pass'] else 'FAIL'}")
        lines.append(f"- data provenance: {m['data_provenance']}")
        for k, v in m["metrics"].items():
            lines.append(f"  - {k}: {v}")
        if m.get("extra", {}).get("thresholds_v2"):
            lines.append(f"  - gates: `{json.dumps(m['extra']['thresholds_v2'])}`")
        lines.append("")

    qs = report / "query_suite_results.json"
    lines.append(f"## query suite artifact: {'PRESENT' if qs.exists() else 'MISSING'}")
    all_pass &= qs.exists()

    v1 = report / "validation.md"
    v1_ok = v1.exists() and "Overall: PASS" in v1.read_text()
    lines.append(f"## v1 regression (run_all.sh): {'PASS' if v1_ok else 'FAIL'}")
    all_pass &= v1_ok

    lines += ["", f"## Overall v2: {'PASS' if all_pass else 'FAIL'}"]
    (report / "validation_v2.md").write_text("\n".join(lines) + "\n")
    print(f"validation_v2.md written; overall={'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
