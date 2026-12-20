# HDRMX rotation import parity

The original HDRMX benchmark has 15 rotation datasets. Quicken imports 14
with the benchmark's arguments, and all 14 match the DIALS models for every
experiment. Eleven also match the serialized model tables. The remaining
dataset, 36GK, needs both a legacy Eiger reader and multi-master import.
After the numbered-template compatibility change, a rebuilt Quicken CLI
matched all 14 importable baselines, including the serialized model tables.

## Original benchmark inputs at the time of the audit

| Datasets | Result |
| --- | --- |
| 5K7M, 5SP6, 6DKM, 7PD5, 8BXT, 9CN2, 9HG3, 9PBX, 9RP2, 9S04, 9XYK | Serialized experiment lists match after removing history and experiment identifiers and applying the numeric tolerance below. |
| 1VQR, 3OUT, 6NKQ | Each experiment's referenced models match. Quicken interns equal beams, detectors and goniometers across sweeps. DIALS stores separate models for these sweeps. |
| 36GK | The two-master invocation fails with “only one input file is supported per invocation”. Each master also fails format detection when passed alone. DIALS selects `FormatHDF5EigerNearlyNexus`. |

## Work required

1. **Read the original 36GK masters.** Both masters have an `NXentry` and a
   Dectris Eiger detector description. They lack the `definition=NXmx`
   field required by Quicken's NXmx detection. Add narrowly scoped detection
   and derive the models using dxtbx's
   `FormatHDF5EigerNearlyNexus` as the reference. Its fixer supplies detector
   axes and translation from legacy geometry, panel size and image count from
   external data links, saturation from the count cutoff, and omega from
   the legacy goniometer metadata when necessary. Match its float precision,
   trusted range, detector gap masks, scan timings and image indices. The
   reference has two 1,800-frame sweeps, each with its original master as the
   imageset template. Preserve those links and use the same legacy format
   in image-source reopening so downstream commands can read those sweeps.
   Check the start, end and an external-link boundary, including masks.
2. **Accept multiple HDF5 masters in one import.** The CLI already receives a
   list of paths. Extend the importer to build one experiment list in input
   order, remapping each appended experiment's model and imageset indices.
   Validate each 36GK master against its corresponding DIALS experiment and
   then compare the combined invocation against the full baseline. The
   existing numbered-image grouping needs to retain its sweep behavior.
3. **Preserve model identity for numbered templates (implemented).**
   Quicken now stores separate beam, detector and goniometer models per
   numbered template sweep for compatibility with `dials.import template=`.
   DIALS reads each template independently and appends its experiment. For
   individual filename inputs, DIALS can compare adjacent image metadata;
   Quicken continues to intern equal models among filename inputs.
   In DIALS, `combine_experiments` can explicitly share chosen models after
   import through `reference_from_experiment`. Its default comparison checks
   each selected model before replacing it. This leaves the scans separate.

## Converted NXmx inputs

The `*_NXS` directories add 23 individual files. The conversion manifests
for 8BXT, 9S04 and 9XYK point back to the original files, already covered above.

- Both programs import 16 of the 23 files individually. Four match within
  tolerance. The other 12 differ only in sensor thickness: both 36GK sweeps,
  all seven 6NKQ sweeps, and the 5SP6, 7PD5 and 9PBX sweeps. For example,
  a float32 thickness of 450 micrometres becomes 0.45 mm in Quicken and
  0.45000001788139343 mm in DIALS. To match these values at the existing
  tolerance, reproduce dxtbx's float32 unit conversion for the affected
  detector field. Cover float64 separately to preserve its precision.
- Both programs reject the seven files from 1VQR, 3OUT and 6DKM. The
  converted detectors report empty sensor material and zero thickness.
  Establish a DIALS reference for these CCD conversions first, using a
  writer/reader fix that preserves the original detector's simple pixel
  strategy and absent parallax metadata. A Quicken-only fallback could
  make the files readable, but would leave no DIALS output to compare.
- For the four datasets with multiple converted files, the combined import
  hits Quicken's single-input limit. DIALS imports the combined 36GK and 6NKQ
  files and hits the same sensor-material error for 1VQR and 3OUT.

## Verification

The audit used the existing `../quicken-target/release/quicken`
(`0.1.0+gb273df9de0fa.dirty`). The committed changes between that revision
and the audited checkout (`af379bd`) leave the importer and format readers
unchanged. The binary's dirty state prevents verifying its exact source.

For each original dataset, the audit replayed the `import_args` array
from `../hdrmx/results/runs/*-base/run.json` through
`quicken import --nproc 1` in a scratch directory and compared the resulting
`imported.expt` with that baseline's `work/imported.expt`. For each
converted file, it ran both importers on the same input using the local
DIALS environment in `../hdrmx/dials/dials` (DIALS `ac15cbd8d`, dxtbx
`dcc141fbc`). It also ran both importers on each multi-file converted set.

The comparison used the tolerance from `crates/dx2rs/tests/import_parity.rs`
(`1e-9 * max(abs(a), abs(b)) + 1e-12`). It compared parsed JSON with history
and generated identifiers removed, then compared models dereferenced per
experiment to isolate table sharing differences. The audit covered import
metadata and did not decode or compare image pixels.

Use a clean build for the acceptance run. Require all 15 original benchmark
invocations to succeed and compare their full normalized experiment lists,
including model indices and imageset references. Apply the same gate to the
converted files individually and in their dataset groups once the CCD
reference imports are available. An HDRMX-specific test run should fail on
missing inputs or references so an incomplete corpus cannot pass.
