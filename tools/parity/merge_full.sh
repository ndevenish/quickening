#!/usr/bin/env bash
# Full-size merge acceptance on PAL (merge plan, packet 8): quicken merge of a full
# job's scaled output against DIALS' standalone dials.merge of the same files, and
# against xia2's in-process merges, with the read floor and stage times.
#
#   merge_full.sh <out-dir> <scaled.expt> <scaled.refl> [<dials-merge-dir> [<xia2-merge-dir> [<xia2 d_min>]]]
#
#   <dials-merge-dir>  dials.merge run on the same pair with A below (merged.mtz,
#                      merge.json); "" or absent skips the step
#   <xia2-merge-dir>   xia2's data_reduction/merge/<group> for this job: merged.mtz and
#                      dials.merge.log/.json (at its cut, if it cut), merged_full.mtz and
#                      dials.merge_full.json (the full range, if it cut)
#   <xia2 d_min>       the limit xia2 cut at (table 1's "Suggested", two decimals), if any
#   QUICKEN            quicken binary (default target/release/quicken)
#   FLOOR              merge_read_floor (default target/release/examples/merge_read_floor)
#   PY                 a python with gemmi and numpy (any DIALS python)
#   NPROC              threads (default 20, xia2's nproc on PAL)
#
# Writes <out-dir>/{floor.json, quicken/, quicken-reread/, quicken-xia2/, quicken-xia2-cut/,
# xia2-ref-{full,cut}/, *.cmp, *.time}.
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

# As the dials.merge runs in the scale parity doc (packet 7).
A=(partiality_threshold=0.25 combine_partials=False r_free_flags.generate=False)
# As xia2's _merge (merge parity doc, packet 1): R-free flags generated, the half
# datasets written, and the median cell xia2 computed passed as best_unit_cell.
X=(partiality_threshold=0.25 combine_partials=False assess_space_group=False
  output.additional_stats=True)
split_items=FreeR_flag,IHALF1,SIGIHALF1,IHALF2,SIGIHALF2,NHALF1,NHALF2
split_items+=,cc_one_half,cc_one_half_significance,cc_anom,cc_anom_significance,r_split
split_items+=,completeness,anom_completeness

echo "== read floor ($nproc threads)"
"$floor" --nproc "$nproc" "$refl" | tee "$out/floor.json"

run() {  # run NAME ARGS...: quicken merge into $out/NAME
  local name=$1; shift
  mkdir -p "$out/$name"
  /usr/bin/time -v -o "$out/$name.time" "$quicken" merge --nproc "$nproc" "$expt" "$refl" \
    "$@" output.mtz="$out/$name/merged.mtz" output.json="$out/$name/merged.json" \
    > "$out/$name/quicken.log" 2>&1 || { echo "  FAIL quicken merge ($name)"; tail "$out/$name/quicken.log"; return 1; }
  grep -E "First pass|R factors|Time:|CC½ resolution fit" "$out/$name/quicken.log" | sed 's/^.*INFO[^ ]* //'
  grep -E "Elapsed|Maximum resident" "$out/$name.time"
}

compare() {  # compare REF-DIR NAME: compare_scale_merge.py REF-DIR $out/NAME > $out/NAME.cmp
  "$py" "$here/compare_scale_merge.py" "$1" "$out/$2" --informational "$split_items" \
    > "$out/$2.cmp" 2>&1 || status=1
  grep -v '^  ok \|^  info ' "$out/$2.cmp" || true
}

echo "== quicken merge"
run quicken "${A[@]}" || status=1
echo "== quicken merge, second pass re-reading the input"
run quicken-reread "${A[@]}" merging.retain_limit=0 || status=1
if cmp -s <(grep -v '"version"' "$out/quicken/merged.json") \
          <(grep -v '"version"' "$out/quicken-reread/merged.json"); then
  echo "  merged.json identical"
else
  echo "  FAIL merged.json differs between the retained and re-read second passes"; status=1
fi

if [ -n "$dials" ]; then
  echo "== against dials.merge ($dials)"
  compare "$dials" quicken
fi

if [ -n "$xia2" ]; then
  echo "== against xia2's merges ($xia2)"
  # xia2 logs the cell it passes: "best_unit_cell = (a, b, c, al, be, ga)".
  cell=$(sed -n 's/^ *best_unit_cell = (\(.*\))$/\1/p' "$xia2/dials.merge.log" | head -1 | tr -d ' ')
  [ -n "$cell" ] || { echo "  FAIL no best_unit_cell in $xia2/dials.merge.log"; exit 1; }
  # compare_scale_merge.py reads merged.mtz and dials.merge.json from one directory.
  full_mtz=merged.mtz full_json=dials.merge.json
  if [ -n "$xia2_d_min" ]; then full_mtz=merged_full.mtz full_json=dials.merge_full.json; fi
  mkdir -p "$out/xia2-ref-full"
  ln -sf "$xia2/$full_mtz" "$out/xia2-ref-full/merged.mtz"
  ln -sf "$xia2/$full_json" "$out/xia2-ref-full/dials.merge.json"
  echo "-- full range (xia2's $full_mtz)"
  run quicken-xia2 "${X[@]}" best_unit_cell="$cell" || status=1
  compare "$out/xia2-ref-full" quicken-xia2
  grep -E "High resolution limit" "$out/quicken-xia2/quicken.log" | sed 's/^.*INFO[^ ]* /  quicken table 1: /' || true
  if [ -n "$xia2_d_min" ]; then
    mkdir -p "$out/xia2-ref-cut"
    ln -sf "$xia2/merged.mtz" "$out/xia2-ref-cut/merged.mtz"
    ln -sf "$xia2/dials.merge.json" "$out/xia2-ref-cut/dials.merge.json"
    echo "-- at xia2's cut, d_min=$xia2_d_min (xia2's merged.mtz)"
    run quicken-xia2-cut "${X[@]}" best_unit_cell="$cell" d_min="$xia2_d_min" || status=1
    compare "$out/xia2-ref-cut" quicken-xia2-cut
  fi
fi
exit $status
