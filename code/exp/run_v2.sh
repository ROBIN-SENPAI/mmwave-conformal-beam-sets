#!/bin/bash
# v2 run (passes by time gap, finite inputs, ETP tuned on val + closed-loop ETP,
# served miss, audit step ablation, E1 guard 10/block 40), 10 seeds
cd "$(dirname "$0")"
export NT=3
python -u e1_offline.py ../../results/e1_offline_v2.jsonl 8,23,32,33,34 10 200 > ../../logs/e1_v2.log 2>&1 &
for s in within:32 within:33 within:34 within:8 within:23 "shift:32->33" "shift:33->32" "shift:32->34"; do
  python -u e3_online.py ../../results/e3_online_v2.jsonl "$s" 10 20 || echo "FAILED $s"
done > ../../logs/e3_v2.log 2>&1
wait
echo V2_ALL_DONE >> ../../logs/e3_v2.log
