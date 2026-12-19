#!/usr/bin/env bash
# Run from the workspace with the DIALS environment active.
set -eu
data=${HDR_DATA:-"$HOME"}
out=$PWD/target/rotation
for id in 8BXT 9XYK 9S04; do
    mkdir -p "$out/$id"
    (
        cd "$out/$id"
        if [[ $id == 8BXT ]]; then
            input=$(find "$data/$id/data" -name '*.nxs')
        else
            files=("$data/$id/data/"*master.h5)
            input=${files[0]}
        fi
        dials.import "$input"
        dials.find_spots imported.expt nproc=24
        dials.index imported.expt strong.refl joint_indexing=False
        dials.refine indexed.expt indexed.refl
        for n in 24 1; do
            mkdir -p "$n"
            (cd "$n" && /usr/bin/time -v dials.integrate ../refined.expt ../refined.refl nproc="$n")
        done
    ) >"$out/$id/run.log" 2>&1
done
