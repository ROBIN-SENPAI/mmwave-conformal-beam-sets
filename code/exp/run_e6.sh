#!/bin/bash
cd "$(dirname "$0")"
export NT=3
mkdir -p ../../results ../../logs
(for s in "within:8" "within:23" "within:32" "within:33"; do python e6_radius.py ../../results/e6_radius_a.jsonl "$s" 5; done; echo A_DONE) > ../../logs/e6a.log 2>&1 &
(for s in "within:34" "shift:32->33" "shift:32->34" "shift:33->32"; do python e6_radius.py ../../results/e6_radius_b.jsonl "$s" 5; done; echo B_DONE) > ../../logs/e6b.log 2>&1 &
wait
