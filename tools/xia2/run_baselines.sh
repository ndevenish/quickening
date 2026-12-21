#!/bin/bash
# xia2 baselines for quicken xia2 (docs/quicken-xia2-plan.md §5): every dataset in
# each of $MODES (default: all three), each run on its own fixed CPU set:
#   default  xia2's defaults
#   p1       integrate_p1=True (xia2 then still re-integrates in the lattice that
#            symmetry accepts: reintegrate_correct_lattice defaults to True)
#   p1only   integrate_p1=True reintegrate_correct_lattice=False: integrate in P1
#            only, as quicken does
# Run in a DIALS environment:
#   [MODES="..."] run_baselines.sh OUT FIRST_CPU [ID...]
# Runs go to OUT/<ID>-<mode>; up to four at once, 8 CPUs each, from FIRST_CPU.
# Bulk outputs stay outside Git; extract.py summarises them.
set -u
out=$(realpath -m "$1")
first=$2
shift 2
ids=("$@")
[ ${#ids[@]} -eq 0 ] && ids=(8BXT 9XYK 9S04 1VQR)
images() {
    case $1 in
    1VQR) echo "image=$HOME/1VQR/data/12547_5_001.img image=$HOME/1VQR/data/12547_6_001.img" ;;
    8BXT) echo "image=$HOME/8BXT/data/dls/i04/data/2022/mx26803-42/FP_variant/a2/a2_2.nxs" ;;
    9XYK) echo "image=$HOME/9XYK/data/PREP_JP717_H12_2d_3668_master.h5" ;;
    9S04) echo "image=$HOME/9S04/data/PYCR1-H9_1_master.h5" ;;
    *) echo "unknown dataset $1" >&2; return 1 ;;
    esac
}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# No CCP4 on the reference host: xia2 checks these variables at start-up and needs
# CCP4 programs only to write the final MTZ files (cad, freerflag), after every
# decision the comparison uses. Point them at an empty stub unless CCP4 is set up.
if [ -z "${CCP4:-}" ]; then
    export CCP4=$HOME/xia2-ccp4-stub CCP4_SCR=$HOME/xia2-ccp4-stub/scr
fi
mkdir -p "$out"
{ python -c "from xia2.XIA2Version import Version; print(Version)" 2>/dev/null; dials.version; } >"$out/versions.txt" 2>&1
slot=0
for id in "${ids[@]}"; do
    for mode in ${MODES:-default p1 p1only}; do
        d=$out/$id-$mode
        mkdir -p "$d"
        extra=""
        [ "$mode" = p1 ] && extra="integrate_p1=True"
        [ "$mode" = p1only ] && extra="integrate_p1=True reintegrate_correct_lattice=False"
        cpus="$((first + 8 * slot))-$((first + 8 * slot + 7))"
        (
            cd "$d" || exit 1
            echo "taskset -c $cpus xia2 pipeline=dials $(images "$id") $extra nproc=8" >command.txt
            # shellcheck disable=SC2046
            /usr/bin/time -v -o time.txt taskset -c "$cpus" xia2 pipeline=dials \
                $(images "$id") $extra nproc=8 >stdout.txt 2>&1
            echo "== $id $mode exit $?"
        ) &
        slot=$(((slot + 1) % 4))
        [ "$slot" -eq 0 ] && wait
    done
done
wait
