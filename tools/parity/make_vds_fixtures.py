"""Build VDS/source dtype-mismatch fixtures from thaumatin_i03_rotation (ingest §4).

Usage: libtbx.python make_vds_fixtures.py THAUMATIN_DIR OUT_DIR

Writes two copies of the thaumatin master whose /entry/data/data VDS points at a new
source file holding the first three frames (the rest unwritten), bitshuffle/LZ4
compressed, one chunk per frame:

  vds_u16_src_u32.nxs  VDS u16, source u32, with values above 65535 injected (HDF5 clamps)
  vds_u32_src_u16.nxs  VDS u32, source u16, with bit_depth_readout set to 32 (dxtbx only
                       reads u32 data at bit depth 32; it raises TypeError otherwise)

The meta file is symlinked next to them (read-only), as the masters link into it; the
bit depths are written as local datasets in each master.
"""

import os
import shutil
import sys

import h5py
import hdf5plugin
import numpy as np

N_WRITTEN = 3
INJECT = [70000, 65536, 65535, 65534, 65533, 0xFFFFFFFF, 0xFFFFFFFE, 0x7FFFFFFF, 0x80000000]


def build(src_dir, out_dir, name, vds_dtype, src_dtype, bit_depth):
    master = os.path.join(out_dir, f"{name}.nxs")
    data_file = f"{name}_000001.h5"
    shutil.copy(os.path.join(src_dir, "thau_2_1.nxs"), master)
    with h5py.File(os.path.join(src_dir, "thau_2_1_000001.h5"), "r") as f:
        orig = f["data"]
        n, h, w = orig.shape
        frames = [orig[i] for i in range(N_WRITTEN)]
    with h5py.File(os.path.join(out_dir, data_file), "w") as f:
        ds = f.create_dataset(
            "data",
            shape=(n, h, w),
            dtype=src_dtype,
            chunks=(1, h, w),
            **hdf5plugin.Bitshuffle(cname="lz4"),
        )
        for i, fr in enumerate(frames):
            fr = fr.astype(src_dtype)
            if np.dtype(src_dtype).itemsize == 4:
                # Values only a u32 can hold, in a row of the first module.
                for k, v in enumerate(INJECT):
                    fr[100 + i, 100 + k] = v
            ds[i] = fr
    with h5py.File(master, "r+") as f:
        g = f["/entry/data"]
        del g["data"]
        del g["data_000001"]
        g["data_000001"] = h5py.ExternalLink(data_file, "data")
        layout = h5py.VirtualLayout(shape=(n, h, w), dtype=vds_dtype)
        layout[:] = h5py.VirtualSource(".", "/entry/data/data_000001", shape=(n, h, w), dtype=src_dtype)
        g.create_virtual_dataset("data", layout)
        # The bit depths are external links into the (shared, read-only) meta file:
        # replace the links with local datasets, never write through them.
        d = f["/entry/instrument/detector"]
        for k in ("bit_depth_readout", "bit_depth_image"):
            if k in d:
                del d[k]
            d[k] = np.array([bit_depth], dtype="i4")
    print("wrote", master)


def main():
    src_dir, out_dir = sys.argv[1:]
    os.makedirs(out_dir, exist_ok=True)
    meta = os.path.join(out_dir, "thau_2_1_meta.h5")
    if not os.path.lexists(meta):
        os.symlink(os.path.abspath(os.path.join(src_dir, "thau_2_1_meta.h5")), meta)
    build(src_dir, out_dir, "vds_u16_src_u32", "u2", "u4", bit_depth=16)
    build(src_dir, out_dir, "vds_u32_src_u16", "u4", "u2", bit_depth=32)


if __name__ == "__main__":
    main()
