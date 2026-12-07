"""Check an EMC frame store against dxtbx (docs/quicken-emc-plan.md, packet 1).

1. q: for a sample of detector-table entries, q_i against dxtbx's
   s1 − s0 = unit(panel.get_pixel_lab_coord(centre)) / λ − beam.get_s0() at the pixel
   centre (x + 0.5, y + 0.5) (dxtbx's px→mm, parallax included), and the correction
   c_i's ingredients are not checked here (no dxtbx counterpart).
2. Photons: for the given frames, the store's total counts against the sum of
   imageset.get_raw_data(i) over imageset.get_mask(i) (static mask and trusted range),
   inside the table's resolution limits, and the non-zero pixel counts likewise.

Run with the DIALS python (dxtbx, h5py, numpy):

    python tools/emc/check_store.py imported.expt frames.h5 [--frames 0,283,1599]
        [--sample 200000]
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np
from dxtbx.model.experiment_list import ExperimentListFactory


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("expt")
    p.add_argument("store")
    p.add_argument("--frames", default="0")
    p.add_argument("--sample", type=int, default=200_000)
    a = p.parse_args()

    el = ExperimentListFactory.from_json_file(a.expt, check_format=True)
    imageset = el[0].imageset
    beam, detector = el[0].beam, el[0].detector
    panel = detector[0]
    w, h = panel.get_image_size()

    with h5py.File(a.store, "r") as f:
        pixel = f["detector/pixel"][()]
        q = f["detector/q"][()]
        images = f["frames/image"][()]
        ones_o = f["frames/ones_offset"][()]
        multi_o = f["frames/multi_offset"][()]
        ones = f["frames/ones"]
        multi = f["frames/multi"]
        multi_count = f["frames/multi_count"]
        rows = {}
        for k in [int(s) for s in a.frames.split(",")]:
            k_store = int(np.flatnonzero(images == k)[0])
            o = ones[ones_o[k_store] : ones_o[k_store + 1]]
            m = multi[multi_o[k_store] : multi_o[k_store + 1]]
            c = multi_count[multi_o[k_store] : multi_o[k_store + 1]]
            rows[k] = (len(o) + c.sum(), len(o) + len(m))

    # 1. q against dxtbx.
    rng = np.random.default_rng(0)
    sample = rng.choice(len(pixel), size=min(a.sample, len(pixel)), replace=False)
    wl = beam.get_wavelength()
    s0 = np.array(beam.get_s0())
    worst = 0.0
    for i in sample:
        y, x = divmod(int(pixel[i]), w)
        lab = np.array(panel.get_pixel_lab_coord((x + 0.5, y + 0.5)))
        s1 = lab / np.linalg.norm(lab) / wl
        worst = max(worst, float(np.abs(s1 - s0 - q[i]).max()))
    print(f"q: {len(sample)} entries, max |Δ| = {worst:.3e} Å⁻¹")

    # 2. Photons per frame over the mask and the table's resolution limits.
    in_table = np.zeros(w * h, dtype=bool)
    in_table[pixel] = True
    for k, (photons, entries) in rows.items():
        data = imageset.get_raw_data(k)[0].as_numpy_array().ravel()
        mask = imageset.get_mask(k)[0].as_numpy_array().ravel()
        # The table holds the static mask; the trusted range is per frame.
        sel = mask & in_table
        ref = int(data[sel].sum())
        nz = int((data[sel] > 0).sum())
        status = "ok" if (ref, nz) == (photons, entries) else "DIFFER"
        print(
            f"frame {k}: store {photons} photons, {entries} entries; "
            f"dxtbx {ref} photons, {nz} entries: {status}"
        )


if __name__ == "__main__":
    main()
