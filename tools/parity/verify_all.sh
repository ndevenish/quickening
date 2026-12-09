#!/usr/bin/env bash
# Re-run every packet's DIALS parity comparison against a relocated data bundle.
#
#   QUICKEN_PARITY_ROOT  directory holding fixtures/ and captures/ (the bundle)
#   DIALS_PYTHON         a python with dials, dxtbx, numpy, gemmi, h5py, hdf5plugin (e.g. <dialsbin>/cctbx.python);
#                        dials.merge is taken from the same directory
#   BUILD                command prefix for cargo (default: "pixi run")
#
# Needs only the bundle's own files: the comparators read input-N.{expt,refl},
# subset.json and the capture dirs (cap5a, capfits, captures/cap5b-*), never the absolute /pal paths embedded in the
# provenance files (those matter only for re-capture with scale_pal.py).
set -euo pipefail
: "${QUICKEN_PARITY_ROOT:?set QUICKEN_PARITY_ROOT}" "${DIALS_PYTHON:?set DIALS_PYTHON}"
BUILD=${BUILD:-pixi run}
root=$QUICKEN_PARITY_ROOT
py=$DIALS_PYTHON
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cases="ccp helsinki ccp-error-fit helsinki-error-fit"
# Synthetic combined partials (make_partials_fixture.py from ccp): preparation,
# grouping and end to end only.
partials=ccp-partials
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

$BUILD cargo build -p quicken --bin quicken \
  --example scale_prepared --example scale_groups --example scale_objective \
  --example scale_refine --example scale_outlier --example scale_error --example mtz_rewrite \
  --example merge_resolution --example merge_french_wilson --example reference_structure
ex=target/debug/examples

for d in $cases; do
  f=$root/fixtures/$d
  in=("$f"/input-{0.expt,0.refl,1.expt,1.refl})
  echo "== $d: prepared";  $ex/scale_prepared "${in[@]}" | $py tools/parity/compare_scale_prepared.py "$f" "$f/run-1" -
  echo "== $d: groups";    $ex/scale_groups "${in[@]}"   | $py tools/parity/compare_scale_groups.py "$f" "$f/run-1" -
  mask=$tmp/$d-cold-mask.txt
  $py tools/parity/cold_mask.py "$f" --out "$mask"
  extra=(); [ -s "$mask" ] && extra=(--drop-mask "$mask")
  for tag in initial perturbed; do
    echo "== $d: objective/$tag"
    $ex/scale_objective "${in[@]}" "$f/run-1/initial-models.json" "$f/run-1/slots.json" "$tag" ${extra[@]+"${extra[@]}"} |
      $py tools/parity/compare_scale_objective.py "$f" "$f/run-1" "$tag" -
  done
  echo "== $d: refine"
  $ex/scale_refine "${in[@]}" "$f/run-1/initial-models.json" ${extra[@]+"${extra[@]}"} |
    $py tools/parity/compare_scale_refine.py "$f" "$f/run-1" -
  echo "== $d: outlier"
  $py tools/parity/compare_scale_outlier.py "$f/cap5a" $ex/scale_outlier
done
f=$root/fixtures/$partials
in=("$f"/input-{0.expt,0.refl,1.expt,1.refl})
echo "== $partials: prepared"; $ex/scale_prepared "${in[@]}" | $py tools/parity/compare_scale_prepared.py "$f" "$f/run-1" -
echo "== $partials: groups";   $ex/scale_groups "${in[@]}"   | $py tools/parity/compare_scale_groups.py "$f" "$f/run-1" -
for c in cap5b-ccp cap5b-helsinki cap5b-ccp-error-fit-fixed2 cap5b-helsinki-error-fit-fixed2; do
  echo "== $c: error model"
  $py tools/parity/compare_scale_error_model.py "$root/captures/$c" $ex/scale_error
done
# End to end: the real command, every outlier round and refinement pass
# against the DIALS cap5a/capfits captures, then the scaled outputs.
for d in $cases $partials; do
  f=$root/fixtures/$d
  out=$tmp/scale-$d
  echo "== $d: quicken scale end to end"
  target/debug/quicken scale "$f"/input-{0.expt,0.refl,1.expt,1.refl} \
    output.experiments="$out/scaled.expt" output.reflections="$out/scaled.refl" \
    output.checkpoints="$out/checkpoints" > "$tmp/scale-$d.log" 2>&1
  $py tools/parity/compare_scale_pipeline.py "$f" "$out" | grep -v '^  ok '
  echo "== $d: dials.merge of the quicken outputs"
  (cd "$out" && "$(dirname "$py")/dials.merge" scaled.expt scaled.refl \
    partiality_threshold=0.25 combine_partials=False r_free_flags.generate=False \
    output.mtz=merged.mtz output.html=None output.json=merge.json > merge.log 2>&1)
  $py tools/parity/compare_scale_merge.py "$f/run-1" "$out" \
    --informational F,SIGF,F\(+\),SIGF\(+\),F\(-\),SIGF\(-\),DANO,SIGDANO,completeness |
    grep -v '^  ok '
done
# Scaling against a reference (packet 8): every scale_reference.py capture
# (fixtures/<case>/reference/<run>-1), final outputs and pass by pass.
for capture in "$root"/fixtures/*/reference/*-1; do
  [ -f "$capture/scale.phil" ] || continue
  f=$(dirname "$(dirname "$capture")")
  name=$(basename "$f")-$(basename "$capture")
  ref=$(awk '/reference =/{print $3}' "$capture/scale.phil")
  ref=$f/reference/$(basename "$ref")
  out=$tmp/reference-$name
  echo "== $name: quicken scale against $(basename "$ref")"
  mkdir -p "$out"
  target/debug/quicken scale "$f"/input-{0.expt,0.refl,1.expt,1.refl} \
    scaling_options.reference="$ref" \
    output.experiments="$out/scaled.expt" output.reflections="$out/scaled.refl" \
    output.checkpoints="$out/checkpoints" > "$tmp/reference-$name.log" 2>&1
  $py tools/parity/compare_scale_full.py "$capture" "$out"
  $py tools/parity/compare_scale_reference.py "$capture" "$out/checkpoints" || true
done
echo "== PDB model reading against iotbx"
$py tools/parity/compare_reference_structure.py target/debug/examples/reference_structure \
  "$root/fixtures/ccp/reference/2cyp-reset.pdb" 1.3041856288909912
# The MTZ writer: every DIALS merged.mtz of the merge captures, rewritten byte for byte.
echo "== MTZ writer against DIALS' merged.mtz files"
$py tools/parity/mtz_roundtrip.py "$root" $ex/mtz_rewrite | grep -v '^  ok '
# quicken merge: the filtered rows and merged intensities against the DIALS merge
# captures (fixtures/*/merge-1), for both entry points and any thread count.
echo "== quicken merge against the DIALS merge captures"
QUICKEN=target/debug/quicken QUICKEN_FIT=$ex/merge_resolution QUICKEN_FW=$ex/merge_french_wilson \
  tools/parity/merge_parity.sh
echo "ALL COMPARATORS RAN"
