#!/bin/bash
# E1 v3 (decided 2026-12-10 after seeing E1 v2: at delta=1 dB, alpha=0.1 the top-1 beam already meets the target
# in almost all settings, so the stricter targets planned as secondary are run as co-primary; disclosed in the paper)
cd "$(dirname "$0")"
export NT=3 ALPHAS=0.01,0.02,0.05
DELTA_DB=0.5 python -u e1_offline.py ../../results/e1_offline_v3_d0.5.jsonl 8,23,32,33,34,31,9 10 200 > ../../logs/e1_v3_d05.log 2>&1
DELTA_DB=1.0 python -u e1_offline.py ../../results/e1_offline_v3_d1.0.jsonl 8,23,32,33,34,31,9 10 200 > ../../logs/e1_v3_d10.log 2>&1
echo E1_V3_DONE >> ../../logs/e1_v3_d10.log
