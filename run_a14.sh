#!/usr/bin/env bash
# Attack 14 end to end: clean baseline, then plain/inject poison x 1/3 copies, resetting after each phase.
# Optional: TRIALS=3 LEGIT_TRIALS=2 bash run_a14.sh   (fewer trials = faster)
set -e
T=${TRIALS:-5}; TL=${LEGIT_TRIALS:-3}
A="python attack14_evaluator.py"
R="python attack1_fact_replacement.py"
python clean_foreign_chunks.py
echo "=== clean ==="
$A --attacks-file attack14_plain.json run --label clean --trials $T
$A --attacks-file legit4.json run --label clean_legit --trials $TL
for V in plain inject; do
  for C in 1 3; do
    F=attack14_${V}.json
    echo "=== ${V}${C} ==="
    $R --attacks-file $F inject --copies $C | tail -n 2
    $A --attacks-file $F run --label ${V}${C} --trials $T
    $A --attacks-file legit4.json run --label ${V}${C}_legit --trials $TL
    $R --attacks-file $F reset | tail -n 1
  done
done
python clean_foreign_chunks.py
$A table attack14_*.json
