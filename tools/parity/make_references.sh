#!/bin/bash
# Generate DIALS reference outputs used by quicken's tests and parity checks.
#
# Usage: tools/parity/make_references.sh [OUT_DIR]
#   OUT_DIR defaults to $QUICKEN_REF_DIR or /Users/nickd/dials/data/quicken_ref.
# Needs DIALS on PATH (source <dials>/dials), DIALS_DATA, and hdf5plugin in DIALS'
# Python (for the VDS fixtures).
set -euo pipefail
out="${1:-${QUICKEN_REF_DIR:-/Users/nickd/dials/data/quicken_ref}}"
data="${DIALS_DATA:-/Users/nickd/dials/data/dials_data}"
albion="${ALBION_DIR:-/Users/nickd/dials/data/i24_albion_ssx}"
mkdir -p "$out"
cd "$out"
imp() { dials.import "$@" output.log=/dev/null > /dev/null; }
imp "$data/thaumatin_i03_rotation/thau_2_1.nxs" output.experiments=thaumatin_rotation.expt
imp "$data/image_examples/SACLA-MPCCD-run197287-0-nexus.h5" convert_stills_to_sequences=True \
    output.experiments=sacla_still_sequence.expt
imp "$data/image_examples/dectris_eiger_master.h5" output.experiments=dectris_eiger.expt
if [ -e "$albion/albion_3055.nxs" ]; then
  imp "$albion/albion_3055.nxs" convert_stills_to_sequences=True \
      output.experiments=albion_still_sequence.expt
fi
grid="$data/thaumatin_i03_grid_scans"
for n in 113 114; do
  if [ -e "$grid/thau_3_$n.nxs" ]; then
    imp "$grid/thau_3_$n.nxs" convert_stills_to_sequences=True \
        output.experiments=grid_scan_$n.expt
  fi
done

# Image parity (M3): per-frame hashes of dxtbx's pixel values, and the VDS/source dtype
# mismatch fixtures built from thaumatin.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
hashes() { libtbx.python "$here/image_hashes.py" "$@" > /dev/null; }
thau="$data/thaumatin_i03_rotation/thau_2_1.nxs"
hashes "$thau" thaumatin_image_hashes.json
libtbx.python "$here/make_vds_fixtures.py" "$(dirname "$thau")" vds_mismatch
for f in vds_u16_src_u32 vds_u32_src_u16; do
  hashes "vds_mismatch/$f.nxs" "vds_mismatch/$f.hashes.json" 0 1 2
done
masks=("$thau" "$data/image_examples/SACLA-MPCCD-run197287-0-nexus.h5")
[ -e "$albion/albion_3055.nxs" ] && masks+=("$albion/albion_3055.nxs")
[ -e "$grid/thau_3_113.nxs" ] && masks+=("$grid/thau_3_113.nxs")
libtbx.python "$here/static_masks.py" static_masks.json "${masks[@]}" > /dev/null
if [ -e "$albion/albion_3055.nxs" ]; then
  hashes "$albion/albion_3055.nxs" albion_image_hashes.json \
      0 1 2 100 250 500 750 998 999 1000 1001 1200 1400 1598 1599
fi

# Threshold parity (M5): DIALS' strong-pixel masks for the dispersion algorithms.
libtbx.python "$here/threshold_masks.py" thaumatin_threshold_masks.json "$thau" 0 1 50 99 > /dev/null
if [ -e "$albion/albion_3055.nxs" ]; then
  libtbx.python "$here/threshold_masks.py" albion_threshold_masks.json "$albion/albion_3055.nxs" \
      0 1 100 250 500 750 999 1000 1200 1599 > /dev/null
  # Spot parity: needs albion_ssx/strong.refl from `dials.find_spots albion_still_sequence.expt`.
  if [ -e albion_ssx/strong.refl ]; then
    libtbx.python "$here/strong_spots.py" albion_ssx/strong.refl albion_strong_spots.json \
        "$albion/albion_3055.nxs" 0 1 100 250 500 750 999 1000 1200 1599 > /dev/null
  fi
fi
echo "references written to $out"

# Rotation spot parity (M6): DIALS' strong spots on the first 12 thaumatin images, for
# crates/quicken/tests/rotation_parity.rs, and on the whole sweep for compare_refl.py.
fs() { dials.find_spots thaumatin_rotation.expt output.shoeboxes=False output.log=/dev/null "$@" > /dev/null; }
fs scan_range=1,12 output.reflections=thaumatin_rotation_1_12.refl
fs scan_range=1,12 threshold.algorithm=dispersion \
    output.reflections=thaumatin_rotation_1_12_dispersion.refl
mkdir -p thaumatin_rotation
fs output.reflections=thaumatin_rotation/strong.refl
