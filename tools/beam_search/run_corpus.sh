#!/bin/bash
# Run every case of a corpus (perturb.py's manifest) with one tool, JOBS at a time,
# each pinned to one CPU from FIRST_CPU on. In a DIALS environment for TOOL=dials:
#   run_corpus.sh TOOL CORPUS JOBS FIRST_CPU [QUICKEN] [DATASET...]
set -u
tool=$1
corpus=$(realpath "$2")
jobs=$3
first=$4
q=${5:-quicken}
shift 5 2>/dev/null || shift $#
here=$(dirname "$(realpath "$0")")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 - "$corpus" "$@" <<'PY' |
import json, sys
corpus, only = sys.argv[1], set(sys.argv[2:])
for m in json.load(open(f"{corpus}/manifest.json")):
    if not only or m["dataset"] in only:
        print(f'{corpus}/{m["dataset"]}/{m["case"]} {m["work"]}/strong.refl')
PY
    awk '{print NR-1, $0}' |
    xargs -P "$jobs" -L 1 bash -c 'cpu=$(('"$first"' + $0 % '"$jobs"')); \
        taskset -c $cpu '"$here"'/run_case.sh '"$tool"' "$1" "$2" '"$q"'; \
        echo "done $1"'
