#!/usr/bin/env bash
# Static DIALS fixtures for rotation integration (packet 3, §8).
# Run from the workspace with the DIALS environment active.
# Writes target/rotation/static/{50,51,full}: import, find spots, index,
# refine with scan_varying=False, then dials.integrate at nproc=1.
set -eu
data=${HDR_DATA:-"$HOME"}
master=("$data"/9XYK/data/*master.h5)
out=$PWD/target/rotation/static
for n in ${STATIC_SIZES:-50 51 full}; do
    mkdir -p "$out/$n"
    (
        cd "$out/$n"
        if [[ $n == full ]]; then
            dials.import "${master[0]}"
        else
            dials.import "${master[0]}" image_range=1,"$n"
        fi
        dials.find_spots imported.expt nproc=32
        dials.index imported.expt strong.refl joint_indexing=False
        dials.refine indexed.expt indexed.refl scan_varying=False
        /usr/bin/time -v dials.integrate refined.expt refined.refl nproc=1
    ) >"$out/$n/run.log" 2>&1
done
