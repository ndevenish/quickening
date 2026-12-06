#!/usr/bin/env bash
# `quicken merge` against the DIALS merge captures (merge plan, packets 2 and 4 to 7):
# the filtered rows, the merged intensities, the merging statistics, the
# French-Wilson amplitudes, the reports, Wilson B, R-free flags and the MTZ of every
# fixture and entry point, and the same output for any thread count.
#
#   QUICKEN_PARITY_ROOT  the parity bundle (fixtures/<case>/merge-1 from merge_pal.py)
#   DIALS_PYTHON         a python with numpy, h5py and hdf5plugin (any DIALS python)
#   QUICKEN              the quicken binary (default: target/debug/quicken)
#   QUICKEN_FIT          the merge_resolution example (default:
#                        target/debug/examples/merge_resolution)
#   QUICKEN_FW           the merge_french_wilson example (default:
#                        target/debug/examples/merge_french_wilson)
#   VERBOSE=1            print every check, not only failures and the summaries
#   ONLY                 the fixtures to run (default: all)
#
# For each capture, quicken runs with the capture's settings at the default block
# length and at merging.block_rows=4096 (many blocks, so the combiner is exercised),
# each on 1, 2 and 8 threads. The checkpoint directories must be byte-identical across
# thread counts and block lengths, and each block length must pass compare_merge.py.
#
# The statistics (compare_merge_stats.py, default block length): split-independent
# values against DIALS', split-dependent ones against DIALS' reseeded splits, the half
# datasets, the resolution limit against DIALS' reseeded limits, and more runs:
# merging.r_factors=False (every other value unchanged), merging.retain_limit=0 (the
# R factors' second pass re-reads the input: statistics byte-identical) and, where
# DIALS suggested a limit, merging.cut_d_min at it (the cut statistics against DIALS').
# The outputs (compare_merge_outputs.py, packet 7): Wilson B, the log's per-shell
# table, table 1 (where DIALS suggested a limit, from the run at it) and xia2's parse
# of it, merged.json's scaling_tables, and the R-free flags against cctbx's lattice
# classes; and compare_scale_merge.py on merged.mtz and merging_stats, wherever DIALS
# wrote them, with the split-dependent columns and statistics informational.
# Last, the CC½ fit itself on DIALS' per-shell CC½ (compare_merge_resolution.py), and
# the French-Wilson amplitudes on DIALS' own merged intensities, to the bit
# (compare_merge_fw.py --exact; end to end, compare_merge.py checks them within rtol 1e-10).
set -euo pipefail
: "${QUICKEN_PARITY_ROOT:?set QUICKEN_PARITY_ROOT}" "${DIALS_PYTHON:?set DIALS_PYTHON}"
quicken=${QUICKEN:-target/debug/quicken}
fit=${QUICKEN_FIT:-target/debug/examples/merge_resolution}
fw=${QUICKEN_FW:-target/debug/examples/merge_french_wilson}
root=$QUICKEN_PARITY_ROOT/fixtures
py=$DIALS_PYTHON
here=$(dirname "$0")
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
status=0

# check NAME CAPTURE ARGS...: run and compare one capture.
check() {
  local name=$1 capture=$2; shift 2
  echo "== $name"
  for block in default 4096; do
    local extra=(); [ "$block" = default ] || extra=(merging.block_rows=$block)
    for n in 1 2 8; do
      # The MTZ and merged.json of the default run (the MTZ's history has the date).
      local out=(output.mtz=None)
      if [ "$block-$n" = default-1 ]; then
        mkdir -p "$tmp/$name-out"
        out=(output.mtz="$tmp/$name-out/merged.mtz" output.json="$tmp/$name-out/merged.json")
      fi
      "$quicken" merge --nproc $n "$@" ${extra[@]+"${extra[@]}"} "${out[@]}" \
        output.checkpoints="$tmp/$name-$block-$n" > "$tmp/$name-$block-$n.log" 2>&1 ||
        { echo "  FAIL  quicken merge (block_rows=$block, nproc=$n)"; cat "$tmp/$name-$block-$n.log"; status=1; return; }
    done
    for n in 2 8; do
      if diff -rq "$tmp/$name-$block-1" "$tmp/$name-$block-$n" > /dev/null; then
        [ -z "${VERBOSE:-}" ] || echo "  ok    block_rows=$block: nproc $n identical to nproc 1"
      else
        echo "  FAIL  block_rows=$block: nproc $n differs from nproc 1"; status=1
      fi
    done
    "$py" "$here/compare_merge.py" "$capture" "$tmp/$name-$block-1" > "$tmp/$name-$block.cmp" 2>&1 || status=1
    grep -v 'Warning' "$tmp/$name-$block.cmp" | sed "s/^all /  block_rows=$block: all /" |
      { if [ -n "${VERBOSE:-}" ]; then cat; else grep -v '^  ok \|^/' || true; fi; }
  done
  # Observations are added one by one in input order (packet 8): the block length
  # changes nothing but the recorded setting.
  if diff -rq -x checkpoints.json "$tmp/$name-default-1" "$tmp/$name-4096-1" > /dev/null &&
     cmp -s <(grep -v '"block_rows"' "$tmp/$name-default-1/checkpoints.json") \
            <(grep -v '"block_rows"' "$tmp/$name-4096-1/checkpoints.json"); then
    [ -z "${VERBOSE:-}" ] || echo "  ok    block_rows=4096 identical to the default"
  else
    echo "  FAIL  block_rows=4096 differs from the default"; status=1
  fi
  # The statistics.
  local base=$tmp/$name-default-1
  cp "$tmp/$name-default-1.log" "$tmp/$name-out/merge.log"
  "$quicken" merge "$@" output.mtz=None merging.r_factors=False output.checkpoints="$tmp/$name-norf" \
    > "$tmp/$name-norf.log" 2>&1 || { echo "  FAIL  quicken merge (r_factors=False)"; status=1; return; }
  "$quicken" merge "$@" output.mtz=None merging.retain_limit=0 output.checkpoints="$tmp/$name-reread" \
    > "$tmp/$name-reread.log" 2>&1 || { echo "  FAIL  quicken merge (retain_limit=0)"; status=1; return; }
  if grep -q 'reading the input again' "$tmp/$name-reread.log" &&
     cmp -s "$base/statistics.json" "$tmp/$name-reread/statistics.json"; then
    [ -z "${VERBOSE:-}" ] || echo "  ok    R factors' second pass: re-read identical to retained"
  else
    echo "  FAIL  R factors' second pass: re-read differs from retained"; status=1
  fi
  # DIALS' suggested limit, if any: the cut statistics at it.
  local limit cut=() cut_out=()
  limit=$("$py" -c 'import json,sys; f=json.load(open(sys.argv[1]))["resolution_fits"]
print(repr(f[0]["d_min"]) if f and f[0]["d_min"] is not None else "")' "$capture/checkpoints.json")
  if [ -n "$limit" ]; then
    mkdir -p "$tmp/$name-cut-out"
    "$quicken" merge "$@" merging.cut_d_min="$limit" output.checkpoints="$tmp/$name-cut" \
      output.mtz=None output.json="$tmp/$name-cut-out/merged.json" \
      > "$tmp/$name-cut.log" 2>&1 || { echo "  FAIL  quicken merge (cut_d_min)"; status=1; return; }
    cp "$tmp/$name-cut.log" "$tmp/$name-cut-out/merge.log"
    cut=(--cut "$tmp/$name-cut")
    cut_out=(--cut "$tmp/$name-cut-out")
  fi
  "$py" "$here/compare_merge_stats.py" "$capture" "$base" --r-factors-off "$tmp/$name-norf" \
    ${cut[@]+"${cut[@]}"} ${copies:+--copies} ${VERBOSE:+-v} > "$tmp/$name-stats.cmp" 2>&1 || status=1
  sed "s/^all /  statistics: all /" "$tmp/$name-stats.cmp"
  # The outputs.
  "$py" "$here/compare_merge_outputs.py" "$capture" "$base" "$tmp/$name-out" \
    ${cut_out[@]+"${cut_out[@]}"} ${VERBOSE:+-v} > "$tmp/$name-outputs.cmp" 2>&1 || status=1
  sed "s/^all /  outputs: all /" "$tmp/$name-outputs.cmp"
  local dials=$capture; [ ! -d "$capture/work" ] || dials=$capture/work
  if [ -f "$dials/merged.mtz" ]; then
    "$py" "$here/compare_scale_merge.py" "$dials" "$tmp/$name-out" --informational "$split_items" \
      > "$tmp/$name-mtz.cmp" 2>&1 || status=1
    { if [ -n "${VERBOSE:-}" ]; then cat; else grep -v '^  ok \|^  info \|^merge' || true; fi; } \
      < "$tmp/$name-mtz.cmp" | sed "s/^all /  MTZ and merging_stats: all /"
  fi
  rm -rf "$tmp/$name"-*
}

# compare_scale_merge.py's informational items: the R-free flags (a different random
# draw; compare_merge_outputs.py checks them), the split's columns and statistics
# (compare_merge_stats.py checks them against DIALS' reseeded splits), and the
# completeness, whose complete-set ties compare_merge_stats.py rules on.
split_items=FreeR_flag,IHALF1,SIGIHALF1,IHALF2,SIGIHALF2,NHALF1,NHALF2
split_items+=,cc_one_half,cc_one_half_significance,cc_anom,cc_anom_significance,r_split
split_items+=,completeness,anom_completeness

cell() {  # the capture's best unit cell, as a PHIL value
  "$py" -c 'import json,sys; print(",".join(repr(x) for x in json.load(open(sys.argv[1]))["best_unit_cell"]))' "$1/checkpoints.json"
}

fits=()  # the captures whose CC½ fit is checked
amplitudes=()  # the captures whose French-Wilson amplitudes are checked
xia2_settings=(partiality_threshold=0.25 combine_partials=False assess_space_group=False
  output.additional_stats=True)
for f in ${ONLY:-ccp helsinki ccp-error-fit helsinki-error-fit ccp-partials ccp-centric ccp-small ccp-replicated}; do
  m=$root/$f/merge-1
  run=$root/$f/run-1
  fits+=("$m/command"); [ ! -d "$m/xia2" ] || fits+=("$m/xia2")
  for e in command combine-partials xia2 xia2/cut; do
    [ ! -f "$m/$e/checkpoints.npz" ] || amplitudes+=("$m/$e")
  done
  # ccp-replicated repeats every measurement (compare_merge_stats.py --copies).
  copies=; [ "$f" != ccp-replicated ] || copies=1
  # The dials.merge command.
  check "$f-command" "$m/command" "$run/scaled.expt" "$run/scaled.refl" "${xia2_settings[@]}"
  if [ -d "$m/combine-partials" ]; then
    check "$f-combine-partials" "$m/combine-partials" "$run/scaled.expt" "$run/scaled.refl" \
      partiality_threshold=0.25 combine_partials=True output.additional_stats=True
  fi
  # xia2's merge of its group table, and its second merge at the suggested limit.
  if [ -d "$m/xia2" ]; then
    group=("$m/xia2/work/group_0_0.expt" "$m/xia2/work/group_0_0.refl")
    check "$f-xia2" "$m/xia2" "${group[@]}" "${xia2_settings[@]}" best_unit_cell="$(cell "$m/xia2")"
    if [ -d "$m/xia2/cut" ]; then
      limit=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["applied_d_min"])' "$m/xia2/cut/checkpoints.json")
      check "$f-xia2-cut" "$m/xia2/cut" "${group[@]}" "${xia2_settings[@]}" \
        best_unit_cell="$(cell "$m/xia2")" d_min="$limit"
    fi
  fi
done
# The CC½ fit on DIALS' own per-shell CC½, every capture that fitted.
echo "== CC½ resolution fit"
"$py" "$here/compare_merge_resolution.py" "$fit" "${fits[@]}" \
  ${VERBOSE:+-v} | sed "s/^all /  all /" || status=1
echo "== French-Wilson amplitudes on DIALS' merged intensities"
"$py" "$here/compare_merge_fw.py" "$fw" "${amplitudes[@]}" --exact \
  ${VERBOSE:+-v} | sed "s/^all /  all /" || status=1
[ $status = 0 ] && echo "MERGE PARITY: all captures match" || { echo "MERGE PARITY: FAILURES"; exit 1; }
