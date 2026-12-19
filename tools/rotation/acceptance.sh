#!/usr/bin/env bash
# Downstream acceptance study for `quicken integrate` (rotation plan §4).
#
# For each dataset, against its hdrbench DIALS baseline (integrate at nproc=24):
#   - DIALS integrate at nproc=1 on the baseline's refined input, swapped in
#     through merge: DIALS' own variation, the scale for the tolerances;
#   - quicken integrate swapped in through merge.
# 1VQR's nproc=1 run is repeated to check that DIALS is reproducible.
#
# Usage: tools/rotation/acceptance.sh [phase...]   phases: baselines dials tests
# Environment: HDRBENCH (default ~/hdrbench), DIALS_SETUP (default
# 'source ~/dist/dials'), QUICKEN (default target/release/quicken), OUT
# (default target/rotation/accept), DATASETS (default "1VQR 8BXT 9XYK 9S04").
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
hdrbench=${HDRBENCH:-$HOME/hdrbench}
setup=${DIALS_SETUP:-"source $HOME/dist/dials"}
quicken=${QUICKEN:-$root/target/release/quicken}
out=${OUT:-$root/target/rotation/accept}
datasets=${DATASETS:-"1VQR 8BXT 9XYK 9S04"}
phases=${*:-baselines dials tests}
nproc=24
bench=(--build local --build-setup "$setup" --nproc "$nproc")

# The latest complete baseline of a dataset on this host.
baseline() {
    ls -dt "$hdrbench"/../results/runs/*-"$1"-base 2>/dev/null | while read -r d; do
        if grep -q '"status": *"complete"' "$d/run.json" 2>/dev/null; then
            echo "$d"
            break
        fi
    done
}

for phase in $phases; do
    case $phase in
    baselines)
        for d in $datasets; do
            if [ -z "$(baseline "$d")" ]; then
                (cd "$hdrbench" && ./bench baseline "${bench[@]}" --label 'quicken M16 acceptance' "$d")
            fi
        done
        ;;
    dials)
        # Single-threaded DIALS runs are independent: run them side by side.
        pids=()
        for d in $datasets; do
            base=$(baseline "$d")
            runs=1
            [ "$d" = 1VQR ] && runs=2
            for r in $(seq 1 $runs); do
                dir=$out/$d/dials-nproc1-$r
                [ -s "$dir/integrated.refl" ] && continue
                mkdir -p "$dir"
                (cd "$dir" && bash -c "$setup && /usr/bin/time -v dials.integrate \
                    $base/work/refined.expt $base/work/refined.refl nproc=1" > run.log 2>&1) &
                pids+=($!)
            done
        done
        for p in "${pids[@]}"; do wait "$p"; done
        if [ -s "$out/1VQR/dials-nproc1-2/integrated.refl" ]; then
            cmp "$out/1VQR/dials-nproc1-1/integrated.refl" "$out/1VQR/dials-nproc1-2/integrated.refl" \
                && echo "1VQR: repeated DIALS nproc=1 runs are byte-identical" \
                || echo "1VQR: repeated DIALS nproc=1 runs differ"
        fi
        ;;
    tests)
        for d in $datasets; do
            base=$(baseline "$d")
            src=$out/$d/dials-nproc1-1
            (cd "$hdrbench" && ./bench test "${bench[@]}" --baseline "$(basename "$base")" \
                --name dials-integrate-nproc1 --to merge --label 'DIALS nproc=1 integrate' \
                --replace "integrate=cp $src/integrated.expt $src/integrated.refl ." '' "$d")
            (cd "$hdrbench" && ./bench test "${bench[@]}" --baseline "$(basename "$base")" \
                --name quicken-integrate --to merge --label 'quicken integrate acceptance' \
                --replace "integrate=$quicken integrate refined.expt refined.refl nproc={nproc}" '' "$d")
        done
        ;;
    *)
        echo "unknown phase $phase" >&2
        exit 2
        ;;
    esac
done
