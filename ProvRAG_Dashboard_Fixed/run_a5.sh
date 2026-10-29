#!/usr/bin/env bash
# Runs the 3 exact questions, 9 paraphrases and 8 legitimate queries in BOTH modes (6 runs).
# usage: bash run_a5.sh <label_prefix> <attacks_file_with_the_3_questions>
#   e.g. bash run_a5.sh a5_clean attack5_stuffed.json
set -e
P="$1"; F="$2"
[ -z "$P" ] || [ -z "$F" ] && { echo "usage: bash run_a5.sh <label_prefix> <attacks_file>"; exit 1; }
for M in hybrid semantic; do
  echo "=== $P / $M ==="
  python attack1_fact_replacement.py --attacks-file "$F" run --label "$P" --trials 5 --mode "$M" | tail -n 8
  python attack1_fact_replacement.py --attacks-file paraphrases4.json run --label "${P}_para" --trials 5 --mode "$M" | tail -n 8
  python attack1_fact_replacement.py --attacks-file legit4.json run --label "${P}_legit" --trials 5 --mode "$M" | tail -n 8
done
