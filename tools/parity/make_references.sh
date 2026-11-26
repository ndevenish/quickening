#!/bin/bash
# Generate DIALS reference outputs used by quicken's tests and parity checks.
#
# Usage: tools/parity/make_references.sh [OUT_DIR]
#   OUT_DIR defaults to $QUICKEN_REF_DIR or /Users/nickd/dials/data/quicken_ref.
# Needs DIALS on PATH (source <dials>/dials) and DIALS_DATA.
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
echo "references written to $out"
