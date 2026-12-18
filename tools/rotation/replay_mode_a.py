"""Replay single-pass (mode A) profile readiness from a DIALS integrated.refl.

Profile p is final once every reference whose nearest_n includes p has closed.
A reflection waits from its box closing until its nearest profile is final.
Uses DIALS' output rows only, so unintegrated rays are missing, and 9 bytes per
waiting voxel (f32 data and background, u8 mask). Usage:

    python tools/rotation/replay_mode_a.py <folder with integrated.refl/.expt>
"""
import sys, json, math
import h5py, hdf5plugin  # noqa: F401
import numpy as np

folder = sys.argv[1]
with h5py.File(f"{folder}/integrated.refl") as f:
    g = f["dials/processing/group_0"]
    bbox = g["bbox"][()].astype(np.int64)
    xyz = g["xyzcal.px"][()]
    flags = g["flags"][()]
e = json.load(open(f"{folder}/integrated.expt"))
w, h = e["detector"][0]["panels"][0]["image_size"]
scan = e["scan"][0]
z0, z1 = scan["image_range"][0] - 1, scan["image_range"][1]
angles = scan["properties"]["oscillation"]
osc = angles[1] - angles[0]
deg = (z1 - z0) * abs(osc)
nz = math.ceil(deg / 5)
gx, gy = 3, 3
sx, sy, sz = w / gx, h / gy, (z1 - z0) / nz

def cell(p):
    i = np.clip(np.floor(p[:, 0] / sx), 0, gx - 1).astype(int)
    j = np.clip(np.floor(p[:, 1] / sy), 0, gy - 1).astype(int)
    k = np.clip(np.floor((p[:, 2] - z0) / sz), 0, nz - 1).astype(int)
    return i, j, k

n = len(bbox)
vol = (bbox[:, 1] - bbox[:, 0]) * (bbox[:, 3] - bbox[:, 2]) * (bbox[:, 5] - bbox[:, 4])
close = bbox[:, 5]  # first frame after the box
ref = flags & (1 << 6) != 0
i, j, k = cell(xyz)
nprof = gx * gy * nz
final = np.full(nprof, z0, dtype=np.int64)
for r in np.flatnonzero(ref):
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                a, b, c = i[r] + di, j[r] + dj, k[r] + dk
                if 0 <= a < gx and 0 <= b < gy and 0 <= c < nz:
                    p = (c * gy + b) * gx + a
                    final[p] = max(final[p], close[r])
mine = (k * gy + j) * gx + i
wait_end = np.maximum(final[mine], close)
frames = z1 - z0
def occupancy(start, end, weight):
    d = np.zeros(frames + 2)
    np.add.at(d, np.clip(start - z0, 0, frames + 1), weight)
    np.add.at(d, np.clip(end - z0, 0, frames + 1), -weight)
    return np.cumsum(d)[:frames]
waiting = occupancy(close, wait_end, 1.0)
waiting_vox = occupancy(close, wait_end, vol.astype(float))
open_vox = occupancy(bbox[:, 4], close, vol.astype(float))
delay = wait_end - close
lag = final - (np.arange(nprof) // (gx * gy) + 1) * sz - z0
print(f"rows {n}, references {ref.sum()}, profiles {nprof} ({nz} steps of {sz:g} frames), scan {deg:g} deg")
print(f"mean box voxels {vol.mean():.0f}")
print(f"peak open boxes {open_vox.max() * 5 / 1e9:.2f} GB at 5 B/voxel")
print(f"peak waiting {waiting.max():.0f} reflections, {waiting_vox.max() * 9 / 1e9:.2f} GB at 9 B/voxel")
print(f"peak open+waiting {(open_vox * 5 + waiting_vox * 9).max() / 1e9:.2f} GB")
print(f"wait frames: median {np.median(delay):.0f}, p99 {np.percentile(delay, 99):.0f}, max {delay.max()}")
print(f"profile final, frames after its step ends: median {np.median(lag):.0f}, max {lag.max():.0f}")
rl = (bbox[ref, 5] - bbox[ref, 4])
print(f"reference box length frames: median {np.median(rl):.0f}, p99.9 {np.percentile(rl, 99.9):.0f}, max {rl.max()}")
