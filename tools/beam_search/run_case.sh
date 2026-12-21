#!/bin/bash
# One corpus case (docs/quicken-beam-search-plan.md §4): search for the beam centre
# from the case's perturbed imported.expt and the dataset's strong spots, then index
# from the result. run_case.sh TOOL CASE_DIR STRONG [QUICKEN]
#   TOOL dials:   dials.search_beam_position (default settings), then dials.index
#   TOOL quicken: quicken search_beam_position (with $SEARCH_ARGS), then quicken index
# Outputs go to CASE_DIR/TOOL/ (or $OUT_NAME): optimised.expt, indexed.{expt,refl}, logs, and
# search.time / index.time (wall s, peak RSS kB, exit status).
set -u
tool=$1
case_dir=$(realpath "$2")
strong=$(realpath "$3")
q=${4:-quicken}
out=$case_dir/${OUT_NAME:-$tool}
rm -rf "$out"
mkdir -p "$out"
cd "$out" || exit 1
T() { /usr/bin/time -f '%e %M %x' -o "$1" "${@:2}"; }
case $tool in
dials)
    T search.time dials.search_beam_position "$case_dir/imported.expt" "$strong" \
        nproc=1 projection.plot=False >search.log 2>&1
    [ -f optimised.expt ] || cp "$case_dir/imported.expt" optimised.expt
    T index.time dials.index optimised.expt "$strong" joint_indexing=False nproc=1 \
        >index.log 2>&1
    ;;
quicken)
    # shellcheck disable=SC2086
    T search.time "$q" search_beam_position --nproc 1 "$case_dir/imported.expt" "$strong" ${SEARCH_ARGS:-} \
        >search.log 2>&1
    [ -f optimised.expt ] || cp "$case_dir/imported.expt" optimised.expt
    T index.time "$q" index --nproc 1 optimised.expt "$strong" joint_indexing=False \
        >index.log 2>&1
    ;;
esac
rm -f dials.index.log dials.search_beam_position.log
# Keep only what score.py reads (needs DIALS Python on PATH).
python "$(dirname "$(realpath "$0")")/slim.py" . 2>>slim.log
