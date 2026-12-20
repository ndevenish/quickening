#!/bin/bash
# Index and refine HDRMX sweeps natively and compare with the archived DIALS
# runs (docs/indexing.md §4.5, docs/quicken-refine-plan.md §4). Run in a DIALS
# environment: run_hdrmx.sh QUICKEN HDR_DATA OUT [IDS...]. Indexing starts from
# the archived imported.expt and strong.refl; refinement starts from the
# archived indexed pair so the two stages are compared independently.
set -u
q=$(realpath "$1")
data=$2
out=$3
shift 3
ids=("$@")
[ ${#ids[@]} -eq 0 ] && ids=(1VQR 8BXT 9XYK 36GK 9S04 6DKM 9RP2 7PD5 5SP6 9CN2 5K7M 9PBX 9HG3 3OUT 6NKQ)
here=$(dirname "$(realpath "$0")")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for id in "${ids[@]}"; do
    work=("$data"/results/runs/*-"$id"-base/work)
    w=$(realpath "${work[0]}")
    o=$out/$id
    mkdir -p "$o"
    (
        cd "$o" || exit
        PATH=/nonexistent /usr/bin/time -f '%e %M %x' -o index.time /usr/bin/taskset -c 0-7 \
            "$q" index --nproc 8 "$w/imported.expt" "$w/strong.refl" joint_indexing=False \
            output.experiments=indexed.expt output.reflections=indexed.refl >index.log 2>&1
        PATH=/nonexistent /usr/bin/time -f '%e %M %x' -o refine.time /usr/bin/taskset -c 0-7 \
            "$q" refine --nproc 8 "$w/indexed.expt" "$w/indexed.refl" \
            output.experiments=refined.expt output.reflections=refined.refl >refine.log 2>&1
    )
    echo "== $id index $(cat "$o/index.time") refine $(cat "$o/refine.time")"
    grep -h "using DIALS" "$o/index.log" "$o/refine.log"
    python "$here/compare_rotation.py" "$w/indexed" "$o/indexed" 2>&1 | grep -E "experiment|PASS|FAIL|differ"
    python "$here/../refinement/compare_hdrmx.py" --static "$w" "$o" refined 2>&1 | tail -3
done
