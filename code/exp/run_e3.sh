#!/bin/bash
cd "$(dirname "$0")"
export NT=3
for s in within:8 within:32 within:33 within:34 within:23 "shift:32->33" "shift:33->32"; do
  python -u e3_online.py ../../results/e3_online.jsonl "$s" 5 20
done
echo E3_ALL_DONE
