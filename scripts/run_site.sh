#!/usr/bin/env bash
# Train, evaluate and aggregate the runs of the paper for one site:  scripts/run_site.sh landes
# Finished runs (<run>_last.pt) and evaluations are skipped, so the script can be relaunched after an interruption.
# Environment: STEPS (default 8000), OUT (default results/<site>).
set -euo pipefail
site=${1:?usage: run_site.sh <landes|bouconne|gerardmer>}
out=${OUT:-results/$site}
steps=${STEPS:-8000}
mkdir -p "$out"

runs=()
for seed in 0 1 2; do
    runs+=("s2_nodrop $seed" "s1branch_nodrop $seed" "s2 $seed" "s1branch $seed")
done
runs+=("early_drop 0")
case $site in
    landes)    controls=("s1shuf_nodrop 0 1 2" "s1win_nodrop 0 1 2" "s1winter_nodrop 0" "s1even_nodrop 0") ;;
    bouconne)  controls=("s1shuf_nodrop 0" "s1win_nodrop 0 1 2" "s1winter_nodrop 0" "s1even_nodrop 0") ;;
    gerardmer) controls=("s1shuf_nodrop 0 1 2" "s1win_nodrop 0") ;;
    *) echo "unknown site $site"; exit 1 ;;
esac
for c in "${controls[@]}"; do
    read -r arm seeds <<< "$c"
    for seed in $seeds; do runs+=("$arm $seed"); done
done

for r in "${runs[@]}"; do
    read -r arm seed <<< "$r"
    run=${arm}_seed${seed}
    if [ ! -f "$out/${run}_last.pt" ]; then
        python scripts/train.py --site "$site" --arm "$arm" --seed "$seed" --steps "$steps" --out "$out" \
            > "$out/${run}_train.log" 2>&1
    fi
    if [ ! -f "$out/eval_${run}.json" ]; then
        python scripts/evaluate.py --site "$site" --run "$run" --out "$out" > "$out/eval_${run}.log" 2>&1
    fi
    echo "$run done"
done
python scripts/aggregate.py --site "$site" --out "$out" > /dev/null
echo "summary: $out/summary.md"
