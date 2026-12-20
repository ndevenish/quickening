# Image ingest

Detailed design for getting pixels from Nexus/HDF5 files into the spotfinding kernels. This
is the critical path for hit-finding. The top-level plan is [PLAN.md](../PLAN.md); the
`ImageSource` trait is PLAN §4.4; the bitshuffle/LZ4 chunk format is
[formats.md §4](formats.md#4-eiger-image-chunks-bitshuffle--lz4).

---

## 1. Pipeline

For Eiger data (bitshuffle + LZ4, one chunk per image), the HDF5 filter pipeline is
single-threaded and is the bottleneck. Instead:

```
[reader thread per file] --H5Dread_chunk--> raw bytes
      │  bounded channel (backpressure; caps memory)
      ▼
[rayon workers]  bitshuffle+LZ4 decode, block-streamed into the threshold's row band
      ▼          → threshold → label → spot moments (same worker, band stays in cache)
      ▼
[collector]  orders results by image index, aggregates, writes outputs
```

- Buffer pools mean steady-state processing does no allocation.
- The HDF5 C library is not reentrant (the crate serialises calls through a global lock).
  So all HDF5 calls happen on the reader threads, and all CPU work happens off the lock.
- Frame chunks are read without HDF5 (2026-12-20). At its first read, each source
  dataset lists its chunks' file addresses once (`H5Dchunk_iter`, `ChunkIndex`), and
  `read_raw` then reads them with positional reads of the file, so any number of
  threads can read at once. The first read is checked against `H5Dread_chunk`; if
  the bytes differ, or the index cannot be built, that source stays on
  `H5Dread_chunk`. `find_spots` and `integrate` read frames from every worker, and
  queued on the lock: galileo `find_spots` went from 68 s to 36 s on 72 threads
  ([validation](validation.md#lock-free-frame-reads-2026-12-20)).
- Later, `ImageSource` can also take images from a live stream (shared memory or ZeroMQ
  from the detector), using the same downstream pipeline.

---

## 2. Streamed decode

**Stream the decode; don't materialise the frame.** The reason is memory bandwidth, not
latency. Parallelism across frames already hides the time spent waiting for one frame to
decode. But an Eiger2 16M frame (4148 × 4362 ≈ 18 Mpx) is 72 MB decoded as u32,
far larger than any cache. Decoding the whole frame and then thresholding it costs ≥ 72 MB
written and ≥ 72 MB read per frame through DRAM, more than 72 GB/s at 500 Hz, a large
share of an M3 Pro's ~150 GB/s. Streaming the decode into the threshold's row band (±10 rows of context,
[spotfinding §1](spotfinding.md#1-threshold-algorithms)) keeps decoded pixels in cache, so
DRAM only sees the compressed input (about 1–5 MB per serial frame). For a GPU this matters
even more ([spotfinding §3](spotfinding.md#3-kernel-structure-and-acceleration)).

The bitshuffle/LZ4 chunk format ([formats.md §4](formats.md#4-eiger-image-chunks-bitshuffle--lz4))
supports this directly: after the header come independently decodable blocks. The default
block is about half a row of a 16M frame for u32, or one row for u16.

- **Streaming:** decode blocks in order into the band ring buffer. Block and row
  boundaries don't align, so carry a partial row over to the next block. Release each row
  once it is complete.
- **Parallel within a frame:** walking the size prefixes gives every block's offset. A
  band's blocks can then be decoded on several cores or GPU workgroups.
  This is for latency (few frames, live streams) and the GPU. Batch throughput already comes
  from parallelism across frames.
- **API:** `codecs` decodes block ranges from the start (`decode_blocks(chunk, range,
  out)` plus a block-offset index). Whole-frame decode is built on top of that. Whole-frame decode
  is the staged reference ([spotfinding §3.1](spotfinding.md#31-kernel-structure-staged-references-fused-production-kernels)).
  A fused decode+threshold path must be bit-identical to it, which is easy because decoding
  is exact.
- Tile skip ([spotfinding §4](spotfinding.md#4-quicken-screen-rapid-feedback)) does not save
  decode work: a tile must be decoded to know its maximum.

---

## 3. Supported image layouts (Phase 1)

The fast path handles exactly these layouts, and `ImageSource` checks for them when it
opens the file:

- A chunked dataset `(N, H, W)` with chunk `(1, H, W)` (one chunk per frame), filtered by
  bitshuffle/LZ4 ([formats.md §4](formats.md#4-eiger-image-chunks-bitshuffle--lz4)) or
  unfiltered (no filter pipeline; each chunk is read as raw pixels, as written by the PAL
  serial runs). u16 and u32 both occur: thaumatin is u16, albion u32.
- A **whole-frame VDS** whose every mapping maps complete frames: virtual and source
  selections are regular hyperslabs with stride 1, spanning the full `H × W`, with
  frame ranges starting at `(k, 0, 0)`. Each source is a dataset of the kind above,
  usually reached through an external link (`FILE "."` + `data_00000N → file.h5//data`).
  This is the DLS master-file pattern, used by both reference sets. The mapping is
  resolved once at open into a table frame → (source file, dataset, local frame), and
  reader threads read raw chunks directly from the sources.
  A source selection of `ALL` covers the source's current extent (the mapping does not
  record it, so it is taken from the opened source). Frames no mapping covers, and
  chunks never written, are errors when read, not zeros.
- Chunks that a writer stored unfiltered (the filter mask's bit set, allowed when the
  filter is optional, as on thaumatin) are read as raw pixels.
- **Eiger filewriter masters** (`detectorSpecific/eiger_fw_version`, dxtbx's
  `FormatNXmxEigerFilewriter`; non-DLS Eigers such as MAX IV's and NSLS-II's) hold no
  VDS: NXdata has `data_000001`, `data_000002`, … (names matching `data_\d{6}`), each
  usually an external link to one data file. They are concatenated in name order,
  each a dataset of the first kind or a whole-frame VDS, all of one frame size and
  type. As dxtbx does for these files, a missing `underload_value` is 0, a module
  `data_size` that is a known Eiger module shape written (fast, slow) by some firmware
  is swapped, and an unknown module shape is an error. Checked 2026-12-11 on the HDRMX
  sets 9S04 (MAX IV Eiger1 16M, 18 data files) and 9XYK (NSLS-II Eiger1 9M):
  `quicken import` identical to `dials.import`, `find_spots` identical to DIALS
  (979,398 and 81,264 spots).

Not handled: pre-NXmx Eiger files without an NXmx `definition` (e.g. HDRMX 36GK,
firmware 1.6.6), which dxtbx reads with `FormatHDF5EigerNearlyNexus`.

**Anything else aborts with a clear error** naming the dataset and the rule it breaks.
That covers VDS mappings that split a frame across sources (e.g. Jungfrau modules assembled
into one frame), unlimited or printf-style (`%b`) VDS mappings, chunks other than one per
frame, contiguous/compact layouts, and filters other than bitshuffle/LZ4 (an empty
filter pipeline is fine). There is no
silent slow fallback through the HDF5 filter pipeline. Tests build a small HDF5 file
for each rejected layout and assert the error.

Supporting these layouts is **essential but late (after the GPU backend, M9)**. Split-frame
VDS needs a band to gather rows from several sources, each with its own chunking. The
band-streaming design ([spotfinding §1](spotfinding.md#1-threshold-algorithms)) suits this,
since each module covers a range of rows and columns, but nothing before M9 is built for it
beyond keeping `ImageSource` behind a trait.

---

## 4. Pixel type and bit depth

The declared types can be wrong: sometimes the VDS has the
right data type and the source is mislabelled, sometimes the reverse. dxtbx copes because
it reads through the VDS (HDF5 converts source values to the VDS's declared type), then
applies a separately determined bit depth (`dxtbx/nexus/__init__.py` `_dataset_as_flex`,
`FormatNXmx*.get_raw_data`). Raw chunk reads bypass HDF5's conversion, so quicken must
settle this explicitly:

1. **Storage element size (how to decode the bytes):** take it from the chunk itself,
   i.e. the bitshuffle header's uncompressed byte count ÷ (H·W). Cross-check it against the
   filter's `elem_size` parameter and the source and VDS dtypes. A disagreement is logged
   with all values; a chunk whose size is inconsistent with the frame shape aborts.
2. **Bit depth (what the values mean):** the one the dxtbx format class that reads the
   file uses (`Nxmx::bit_depth`), not one fixed order of precedence:
   - DLS files (`FormatNXmxDLS`): `bit_depth_readout`. For legacy DLS files, the meta
     file's `/_dectris/bit_depth_image`, else 16. DLS files carry both, and dxtbx uses
     the readout value.
   - Eiger filewriter files (`FormatNXmxEigerFilewriter`, recognised by
     `detectorSpecific/eiger_fw_version`): `bit_depth_image` if present and non-zero,
     else `bit_depth_readout`.
   - Other NXmx: `bit_depth_readout`; none means no `−1`/`−2` mapping.
3. **Values, as dxtbx produces them:** convert to `i32` (u32 wraps). Then with
   `top = 2^31` for 32-bit, else `2^bit_depth`, map `top−1 → −1` (masked/bad) and
   `top−2 → −2`. Where the VDS's declared type is narrower than the stored elements,
   emulate HDF5's conversion to the VDS type first, because that is what dxtbx sees.
   Test this against dxtbx on a fixture.

   The pipeline keeps pixels in their stored type (u16/u32) rather than converting to
   `i32`, to avoid the extra memory traffic. This step defines the values the kernels
   must behave as if they saw; it is applied as comparisons on the raw values (sentinels
   → masked), not as a converted copy.
4. The M3 pixel-identical test covers a deliberately mismatched VDS/source pair
   (both directions), compared against dxtbx (`crates/dx2rs/tests/image_parity.rs`;
   fixtures from `tools/parity/make_vds_fixtures.py`). dxtbx raises `TypeError` reading
   u32 data unless the bit depth is 32, so the u32-VDS fixture sets it to 32.
