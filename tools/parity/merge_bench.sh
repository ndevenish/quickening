#!/usr/bin/env bash
# Time and check quicken merge on a synthetic input from merge_synthetic (merge plan,
# packet 8): the read floor, the merge at several thread counts with the R factors,
# without them, and with the second pass re-reading the input, and the merged
# intensities against the source fixture's merge.
#
#   merge_bench.sh <synthetic-dir> <fixture merged.mtz> <out-dir> [NPROC...]
#
#   <synthetic-dir>       merge_synthetic's output (synthetic-0.{expt,refl}, synthetic.json)
#   <fixture merged.mtz>  quicken merge of the source fixture with the same settings
#   NPROC...              thread counts (default: 8 16 32 64); the no-R-factor and
#                         re-read runs use the last
#   QUICKEN, FLOOR, PY    as merge_full.sh
#
# Writes <out-dir>/{floor-N.json, rf-N/, norf-N/, reread-N/, *.time, consistency.txt}
# and prints a summary line per run. The input is read once beforehand, so every run
# finds it in the page cache, as the read floor does.
set -euo pipefail
syn=$1 fixture=$2 out=$3; shift 3
nprocs=("${@:-8 16 32 64}"); [ $# -gt 0 ] || nprocs=(8 16 32 64)
quicken=${QUICKEN:-target/release/quicken}
floor=${FLOOR:-target/release/examples/merge_read_floor}
py=${PY:?set PY to a python with gemmi and numpy}
here=$(dirname "$0")
mkdir -p "$out"
copies=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["copies"])' "$syn/synthetic.json")
A=(partiality_threshold=0.25 combine_partials=False)
status=0

cat "$syn/synthetic-0.refl" "$syn/synthetic-0.expt" > /dev/null

run() {  # run NAME NPROC ARGS...
  local name=$1 n=$2; shift 2
  mkdir -p "$out/$name"
  /usr/bin/time -v -o "$out/$name.time" "$quicken" merge --nproc "$n" \
    "$syn/synthetic-0.expt" "$syn/synthetic-0.refl" "${A[@]}" \
    output.mtz="$out/$name/merged.mtz" output.json="$out/$name/merged.json" "$@" \
    > "$out/$name/quicken.log" 2>&1
  local wall rss
  wall=$(grep Elapsed "$out/$name.time" | awk '{print $NF}')
  rss=$(grep "Maximum resident" "$out/$name.time" | awk '{printf "%.2f", $NF/1048576}')
  echo "$name: wall $wall, peak RSS $rss GiB"
  grep -E "First pass|R factors|Time:" "$out/$name/quicken.log" | sed 's/^.*INFO[^ ]* /  /'
}

for n in "${nprocs[@]}"; do
  "$floor" --nproc "$n" "$syn/synthetic-0.refl" > "$out/floor-$n.json"
  echo "floor-$n: $(cat "$out/floor-$n.json")"
  run "rf-$n" "$n"
done
last=${nprocs[${#nprocs[@]}-1]}
run "norf-$last" "$last" merging.r_factors=False
run "reread-$last" "$last" merging.retain_limit=0
if cmp -s <(grep -v '"version"' "$out/rf-$last/merged.json") \
          <(grep -v '"version"' "$out/reread-$last/merged.json"); then
  echo "second pass: retained and re-read merged.json identical"
else
  echo "FAIL second pass: retained and re-read merged.json differ"; status=1
fi
for n in "${nprocs[@]}"; do
  if ! cmp -s <(grep -v '"version"' "$out/rf-${nprocs[0]}/merged.json") \
              <(grep -v '"version"' "$out/rf-$n/merged.json"); then
    echo "FAIL merged.json differs between nproc ${nprocs[0]} and $n"; status=1
  fi
done
echo "merged.json identical across nproc ${nprocs[*]}"
"$py" "$here/compare_merge_synthetic.py" "$fixture" "$out/rf-$last/merged.mtz" "$copies" \
  | tee "$out/consistency.txt" || status=1
exit $status
