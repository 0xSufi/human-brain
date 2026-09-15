#!/usr/bin/env bash
# Full pipeline validation. Exit 0 only if every stage passes its frozen
# thresholds; writes report/validation.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p report logs data/interim

# Thresholds must not change during the run.
THRESH_HASH_BEFORE=$(sha256sum configs/thresholds.yaml | cut -d' ' -f1)

for stage in s1_macro s2_meso s3_micro s4_dynamics s5_chemical; do
  echo "=== $stage ==="
  $PY src/$stage/run.py 2>&1 | tee logs/$stage.log
done

echo "=== end-to-end demo ==="
$PY src/demo/run_demo.py 2>&1 | tee logs/demo.log

THRESH_HASH_AFTER=$(sha256sum configs/thresholds.yaml | cut -d' ' -f1)
if [ "$THRESH_HASH_BEFORE" != "$THRESH_HASH_AFTER" ]; then
  echo "configs/thresholds.yaml changed during run — validation invalid" >&2
  exit 1
fi

$PY src/report/build_report.py
echo "run_all.sh: PASS"
