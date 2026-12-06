#!/usr/bin/env bash
# Full-size merge acceptance on PAL (merge plan, packet 8): quicken merge of a full
# job's scaled output against DIALS' standalone dials.merge of the same files, and
# against xia2's in-process merges, with the read floor and stage times.
#
#   merge_full.sh <out-dir> <scaled.expt> <scaled.refl> [<dials-merge-dir> [<xia2-merge-dir> <xia2 d_min>]]
#
#   <dials-merge-dir>  dials.merge run on the same pair with A below (merged.mtz,
#                      merge.json); the step is skipped without it
#   <xia2-merge-dir>   xia2's merged.mtz and dials.merge.json for this job, and the
#                      limit xia2 cut at (table 1's "Suggested", two decimals), if any
#   QUICKEN            quicken binary (default target/release/quicken)
#   FLOOR              merge_read_floor (default target/release/examples/merge_read_floor)
#   PY                 a python with gemmi and numpy (any DIALS python)
#   NPROC              threads (default 20, xia2's nproc on PAL)
#
# Writes <out-dir>/{floor.json, quicken/, quicken-reread/, quicken-cut/, *.cmp, *.time}.
# Checks: compare_scale_merge.py against DIALS (the split's columns and statistics
# informational, as merge_parity.sh), the retained and re-read second passes
# identical, and the timings recorded. See docs/quicken-merge-parity.md, packet 8.
set -euo pipefail
out=$1 expt=$2 refl=$3 dials=${4:-} xia2=${5:-} xia2_d_min=${6:-}
quicken=${QUICKEN:-target/release/quicken}
floor=${FLOOR:-target/release/examples/merge_read_floor}
py=${PY:?set PY to a python with gemmi and numpy}
nproc=${NPROC:-20}
here=$(dirname "$0")
mkdir -p "$out"
status=0

# As the dials.merge runs in the scale parity doc (packet 7) and xia2's merges.
A=(partiality_threshold=0.25 combine_partials=False r_free_flags.generate=False)
split_items=FreeR_flag,IHALF1,SIGIHALF1,IHALF2,SIGIHALF2,NHALF1,NHALF2
split_items+=,cc_one_half,cc_one_half_significance,cc_anom,cc_anom_significance,r_split
split_items+=,completeness,anom_completeness

echo "== read floor ($nproc threads)"
"$floor" --nproc "$nproc" "$refl" | tee "$out/floor.json"

run() {  # run NAME ARGS...: quicken merge into $out/NAME
  local name=$1; shift
  mkdir -p "$out/$name"
  /usr/bin/time -v -o "$out/$name.time" "$quicken" merge --nproc "$nproc" "$expt" "$refl" \
    "${A[@]}" output.mtz="$out/$name/merged.mtz" output.json="$out/$name/merged.json" "$@" \
    > "$out/$name/quicken.log" 2>&1
  grep -E "First pass|R factors|Time:" "$out/$name/quicken.log" | sed 's/^.*INFO[^ ]* //'
  grep -E "Elapsed|Maximum resident" "$out/$name.time"
}

echo "== quicken merge"
run quicken
echo "== quicken merge, second pass re-reading the input"
run quicken-reread merging.retain_limit=0
if cmp -s <(grep -v '"version"' "$out/quicken/merged.json") \
          <(grep -v '"version"' "$out/quicken-reread/merged.json"); then
  echo "  merged.json identical"
else
  echo "  FAIL merged.json differs between the retained and re-read second passes"; status=1
fi

if [ -n "$dials" ]; then
  echo "== against dials.merge ($dials)"
  "$py" "$here/compare_scale_merge.py" "$dials" "$out/quicken" --informational "$split_items" \
    > "$out/dials.cmp" 2>&1 || status=1
  grep -v '^  ok \|^  info ' "$out/dials.cmp" || true
fi

if [ -n "$xia2" ]; then
  echo "== against xia2's merge ($xia2)"
  target=$out/quicken
  if [ -n "$xia2_d_min" ]; then
    run quicken-cut d_min="$xia2_d_min"
    target=$out/quicken-cut
  fi
  "$py" "$here/compare_scale_merge.py" "$xia2" "$target" --informational "$split_items" \
    > "$out/xia2.cmp" 2>&1 || status=1
  grep -v '^  ok \|^  info ' "$out/xia2.cmp" || true
fi
exit $status
