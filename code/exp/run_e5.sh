#!/bin/bash
cd "$(dirname "$0")"
export NT=2
(for s in within:8 within:23 within:32 within:33 within:34; do python -u e5_hybrid.py ../../results/e5_hybrid.jsonl "$s" 10 20 || echo "FAILED $s"; done) > ../../logs/e5_within.log 2>&1 &
(for s in "shift:32->33" "shift:33->32" "shift:32->34"; do python -u e5_hybrid.py ../../results/e5_hybrid_shift.jsonl "$s" 10 20 || echo "FAILED $s"; done) > ../../logs/e5_shift.log 2>&1 &
wait
echo E5_ALL_DONE >> ../../logs/e5_shift.log
