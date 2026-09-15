"""Assemble report/validation.md from per-stage metrics JSONs.

Exits 0 only if every stage passed and the demo artifact exists.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["s1_macro", "s2_meso", "s3_micro", "s4_dynamics", "s5_chemical"]


def main() -> None:
    report = ROOT / "report"
    with open(ROOT / "configs" / "thresholds.yaml") as f:
        thresh = yaml.safe_load(f)

    lines = [
        "# Validation report — multiscale generative whole-brain prototype",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Thresholds frozen at: {thresh.get('frozen_at', 'unknown')}",
        "",
    ]
    all_pass = True
    for stage in STAGES:
        p = report / f"metrics_{stage}.json"
        if not p.exists():
            lines.append(f"## {stage}: MISSING metrics file\n")
            all_pass = False
            continue
        m = json.loads(p.read_text())
        status = "PASS" if m["pass"] else "FAIL"
        all_pass &= m["pass"]
        lines.append(f"## {stage}: {status}")
        lines.append(f"- data provenance: {m['data_provenance']}")
        lines.append("- metrics:")
        for k, v in m["metrics"].items():
            lines.append(f"  - {k}: {v}")
        if m.get("thresholds"):
            lines.append(f"- thresholds: `{json.dumps(m['thresholds'])}`")
        lines.append("")

    demo_meta = report / "demo_result.json"
    if demo_meta.exists():
        d = json.loads(demo_meta.read_text())
        lines.append("## end-to-end demo: PRESENT")
        lines.append(f"- {json.dumps(d, indent=2)}")
    else:
        lines.append("## end-to-end demo: MISSING")
        all_pass = False
    lines.append("")
    lines.append(f"## Overall: {'PASS' if all_pass else 'FAIL'}")

    (report / "validation.md").write_text("\n".join(lines) + "\n")
    print(f"report/validation.md written; overall={'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
