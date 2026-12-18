# Rotation integration verification

## Guard for stills

Run from the workspace in a DIALS environment. Point ALBION_REF at the original
Albion imported.expt and strong.refl pair.

```sh
source ../dist/dials
export DIALS_DATA=$PWD/target/rotation/data
export ALBION_REF=$HOME/data/quicken_ref/albion_ssx
dials.data get cunir_serial_processed cunir_serial
cargo test --release -p quicken --test stills_guard -- --ignored
```

The test runs index and integrate on the first 350 Albion images and all five
CuNiR images. It checks the experiment bytes with paths, random UUIDs and
history timestamps and build versions normalized, verifies unique identifiers
against the reflection table and hashes decoded HDF5 datasets. A deliberate
change to the first summed intensity must change the digest. Both the original
binary and the rotation build passed on aarch64. The guard covers 51 Albion
crystals in two batches and five CuNiR crystals.

## DIALS fixtures

The following commands use hdrbench's local data layout. Run in an activated
DIALS environment with h5py and hdf5plugin. Full baselines use
`bash tools/rotation/baseline.sh` and write to target/rotation under each
dataset name. The small fixture uses a separate directory.

```sh
root=$PWD
mkdir -p target/rotation/fixture
cd target/rotation/fixture
dials.import "$HOME"/9XYK/data/*master.h5 image_range=1,50
dials.find_spots imported.expt nproc=8
dials.index imported.expt strong.refl
dials.refine indexed.expt indexed.refl
python "$root/tools/rotation/capture.py"
python "$root/tools/rotation/replay.py" assignments.tsv
cd "$root"
ROTATION_FIXTURE=$PWD/target/rotation/fixture cargo test -p quicken --bin quicken prediction_fixture -- --ignored --nocapture
```

The capture script instruments the single-sweep DIALS 3D integrator at
nproc=1. Its predictions.refl contains the initialized table. The script
retains sampled post-fit shoeboxes, unfiltered rows, grid profiles and the
candidate profile assignments. Off-panel or padded out-of-scan centres have
profile -1. Each assignments.tsv row holds the six box bounds, nearest
profile, then all candidate contributions for reference spots.

The 50-image capture had 120,983 predictions and 111,895 integrated rows.
Replaying candidate contributions, including rejected ones, gave at most
110,883 simultaneous boxes and a longest lifetime of 50 images. Padded
storage at 13 bytes per pixel gave 21,087,129,856 bytes for a single pass
and 11,538,924,592 for two passes. These are box estimates only. Replay
assumes a profile can be finalized after its last direct contributor.
Sparse profile dependencies and the full-sweep memory target remain open.

To exercise all three varying models, run the following in the full 8BXT
baseline directory.

```sh
mkdir -p varying
cd varying
dials.refine ../indexed.expt ../indexed.refl beam.force_static=False goniometer.fix=None goniometer.force_static=False
python - <<'PY'
from dials.array_family import flex
from dxtbx.model.experiment_list import ExperimentListFactory
e = ExperimentListFactory.from_json_file("refined.expt", check_format=False)
flex.reflection_table.from_predictions_multi(e, margin=1, padding=1.).as_file("predictions.refl")
PY
```

Run the prediction test again with ROTATION_FIXTURE pointing to the
varying directory. Each of the crystal, beam and goniometer had 721
boundary values.
