#!/bin/bash
# Hit-classification ground truth and quicken screen tables (docs/validation.md §3).
#
# Usage: tools/parity/screen_refs.sh [OUT_DIR]
#   OUT_DIR defaults to $QUICKEN_REF_DIR or /Users/nickd/dials/data/quicken_ref, which
#   must hold the imported .expt files from make_references.sh. Needs DIALS on PATH and a
#   release build of quicken. Per dataset (albion_ssx, grid_scan_113, grid_scan_114):
#   dials.find_spots and dials.ssx_index (defaults, nproc=8; ~2–5 min each), then
#   quicken screen and screen_roc.py → roc.json.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:-${QUICKEN_REF_DIR:-/Users/nickd/dials/data/quicken_ref}}"
data="${DIALS_DATA:-/Users/nickd/dials/data/dials_data}"
albion="${ALBION_DIR:-/Users/nickd/dials/data/i24_albion_ssx}"
q="$here/../../target/release/quicken"
run() { # NAME EXPT MASTER
  local d="$out/$1"
  [ -e "$3" ] || { echo "skipping $1: $3 not found"; return; }
  mkdir -p "$d"
  (
    cd "$d"
    dials.find_spots "../$2" nproc=8 output.log=find_spots.log > /dev/null
    dials.ssx_index "../$2" strong.refl nproc=8 > ssx_index.out 2>&1
    "$q" screen "$3" output.table=screen.csv output.print_table=None output.log=screen.log
    libtbx.python "$here/screen_roc.py" screen.csv "../$2" strong.refl indexed.expt > roc.json
  )
  echo "$1: $d/roc.json"
}
run albion_ssx albion_still_sequence.expt "$albion/albion_3055.nxs"
for n in 113 114; do
  run grid_scan_$n grid_scan_$n.expt "$data/thaumatin_i03_grid_scans/thau_3_$n.nxs"
done
