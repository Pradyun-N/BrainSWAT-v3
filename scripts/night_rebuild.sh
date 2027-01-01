#!/bin/bash
# Waits for the MiND cohort runs to finish, then rebuilds the reference bands and
# reruns the held-out accuracy, so the numbers exist without waiting on Claude.
# Finishes when the target count is reached, or when no new scan has appeared for
# 45 minutes (both runs ended), or at the hard deadline.
# Written 2026-12-31. Safe to stop: it only reads external/ and writes results/reference/.
cd /c/Users/nprad/BrainSWAT-v3 || exit 1
PY=/c/Users/nprad/TwoHemisphereBrainModel2/.venv/Scripts/python.exe
TARGET=104                              # 50 MCI + 60 controls, allowing a few to fail
DEADLINE=$(( $(date +%s) + 10*3600 ))
last=-1
stalled=0

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  n=$(ls external/mind_fc/*.npz 2>/dev/null | wc -l)
  if [ "$n" -eq "$last" ]; then stalled=$((stalled+1)); else stalled=0; fi
  last=$n
  echo "$(date +%H:%M) mind scans: $n  quiet checks: $stalled"
  if [ "$n" -ge "$TARGET" ]; then echo "target reached"; break; fi
  if [ "$stalled" -ge 3 ]; then echo "no new scan for 45 min - the runs have ended"; break; fi
  sleep 900
done

echo "=== building reference bands $(date) ==="
PYTHONPATH=src "$PY" scripts/build_reference.py
echo "=== held-out accuracy $(date) ==="
PYTHONPATH=src "$PY" scripts/evaluate_reference.py
echo "=== done $(date) ==="
