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
