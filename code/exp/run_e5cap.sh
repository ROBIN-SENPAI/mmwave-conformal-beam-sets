#!/bin/bash
cd "$(dirname "$0")"
export NT=3
(for s in "within:8" "within:23" "within:32" "within:33"; do python e5_cap.py ../../results/e5_cap.jsonl "$s" 10 10; done; echo A_DONE) > ../../logs/e5cap_a.log 2>&1 &
(for s in "within:34" "shift:32->33" "shift:32->34" "shift:33->32"; do python e5_cap.py ../../results/e5_cap_b.jsonl "$s" 10 10; done; echo B_DONE) > ../../logs/e5cap_b.log 2>&1 &
wait
echo E5CAP_ALL_DONE >> ../../logs/e5cap_a.log
