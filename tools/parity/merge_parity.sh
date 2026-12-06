#!/usr/bin/env bash
# `quicken merge` against the DIALS merge captures (merge plan, packet 2): the filtered
# rows and the merged intensities of every fixture and entry point, and the same output
# for any thread count.
#
#   QUICKEN_PARITY_ROOT  the parity bundle (fixtures/<case>/merge-1 from merge_pal.py)
#   DIALS_PYTHON         a python with numpy, h5py and hdf5plugin (any DIALS python)
#   QUICKEN              the quicken binary (default: target/debug/quicken)
#   VERBOSE=1            print every check, not only failures and the summaries
#
# For each capture, quicken runs with the capture's settings at the default block
# length and at merging.block_rows=4096 (many blocks, so the combiner is exercised),
# each on 1, 2 and 8 threads. The checkpoint directories must be byte-identical across
# thread counts, and each block length must pass compare_merge.py.
set -euo pipefail
: "${QUICKEN_PARITY_ROOT:?set QUICKEN_PARITY_ROOT}" "${DIALS_PYTHON:?set DIALS_PYTHON}"
quicken=${QUICKEN:-target/debug/quicken}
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
      "$quicken" merge --nproc $n "$@" ${extra[@]+"${extra[@]}"} \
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
}

cell() {  # the capture's best unit cell, as a PHIL value
  "$py" -c 'import json,sys; print(",".join(repr(x) for x in json.load(open(sys.argv[1]))["best_unit_cell"]))' "$1/checkpoints.json"
}

xia2_settings=(partiality_threshold=0.25 combine_partials=False assess_space_group=False)
for f in ccp helsinki ccp-error-fit helsinki-error-fit ccp-partials ccp-centric ccp-small ccp-replicated; do
  m=$root/$f/merge-1
  run=$root/$f/run-1
  # The dials.merge command.
  check "$f-command" "$m/command" "$run/scaled.expt" "$run/scaled.refl" "${xia2_settings[@]}"
  if [ -d "$m/combine-partials" ]; then
    check "$f-combine-partials" "$m/combine-partials" "$run/scaled.expt" "$run/scaled.refl" \
      partiality_threshold=0.25 combine_partials=True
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
[ $status = 0 ] && echo "MERGE PARITY: all captures match" || { echo "MERGE PARITY: FAILURES"; exit 1; }
