#!/bin/bash
# The five public datasets with the seed and loss weights stored in configs/<dataset>.json (single runs).
# Usage: bash scripts/run_all.sh [gpu]
GPU=${1:-0}
for data in MSL PSM SMD SWAT SWAN; do
  python -u run.py --data "$data" --gpu "$GPU"
done
python scripts/summarize.py --save_path ./results
