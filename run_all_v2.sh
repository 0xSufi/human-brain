#!/usr/bin/env bash
# V2 validation: location-conditioned S3, conditioning wiring, query API.
# Exit 0 only if all parts pass frozen thresholds AND v1 still passes.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p report logs

H_BEFORE=$(sha256sum configs/thresholds_v2.yaml | cut -d' ' -f1)

echo "=== v2 part1: location-conditioned S3 ==="
$PY src/s6_field/run_part1.py 2>&1 | tee logs/v2_part1.log
echo "=== v2 part2: conditioning wiring ==="
$PY src/s6_field/run_part2.py 2>&1 | tee logs/v2_part2.log
echo "=== v2 part3: query API suite ==="
$PY src/s6_field/run_part3.py 2>&1 | tee logs/v2_part3.log
echo "=== v2 part4: S1 DiT (GenBrain-style) ==="
$PY src/s6_field/run_part4.py 2>&1 | tee logs/v2_part4.log

H_AFTER=$(sha256sum configs/thresholds_v2.yaml | cut -d' ' -f1)
[ "$H_BEFORE" = "$H_AFTER" ] || { echo "thresholds_v2.yaml changed during run" >&2; exit 1; }

echo "=== v1 regression ==="
bash run_all.sh

$PY src/s6_field/build_report_v2.py
echo "run_all_v2.sh: PASS"
