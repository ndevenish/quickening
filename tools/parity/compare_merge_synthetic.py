"""Check a merge of synthetic copies against the merge of their source fixture
(merge plan, packet 8).

  compare_merge_synthetic.py <fixture merged.mtz> <synthetic merged.mtz> <copies>

`merge_synthetic` copies each crystal of a fixture `copies` times and adds
N(0, σ²) to every intensity. Merged over all copies, a reflection's mean is
then the fixture's mean plus noise of variance 1/Σw, and Σw is the fixture's
times `copies`. So, with both merged by quicken with the same settings:

- the same reflections, normal and anomalous;
- N, N(+), N(-): exactly `copies` times the fixture's;
- SIGIMEAN, SIGI(±): the fixture's / sqrt(copies), to the MTZ's float32;
- z = (IMEAN − fixture IMEAN) / SIGIMEAN, and the same for I(±): a standard
  normal over the reflections, so its mean within 5/sqrt(n) of 0 and its sd
  within 5/sqrt(2n) of 1.

French–Wilson amplitudes, R-free flags and the half datasets are not compared:
they depend on the merged intensities' noise. Prints one line per check and
exits 1 if any fails. Runs under any python with gemmi and numpy.
"""

import sys

import gemmi
import numpy as np


def columns(path, labels):
    mtz = gemmi.read_mtz_file(path)
    data = np.array(mtz, copy=False)
    names = [c.label for c in mtz.columns]
    out = {name: data[:, names.index(name)].astype(np.float64) for name in ["H", "K", "L"] + labels}
    return out


def main():
    source, synthetic, copies = sys.argv[1], sys.argv[2], int(sys.argv[3])
    failures = 0

    def check(name, ok, detail):
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
        failures += 0 if ok else 1

    for value, sigma, count in [("IMEAN", "SIGIMEAN", "N"), ("I(+)", "SIGI(+)", "N(+)"), ("I(-)", "SIGI(-)", "N(-)")]:
        a = columns(source, [value, sigma, count])
        b = columns(synthetic, [value, sigma, count])
        # Rows with a value (the anomalous columns are missing where a sign has none).
        def present(c):
            keep = ~np.isnan(c[value])
            return {k: v[keep] for k, v in c.items()}

        a, b = present(a), present(b)
        ka = np.stack([a["H"], a["K"], a["L"]], axis=1)
        kb = np.stack([b["H"], b["K"], b["L"]], axis=1)
        same = ka.shape == kb.shape and bool(np.all(ka == kb))
        check(f"{value} reflections", same, f"{len(ka)} fixture, {len(kb)} synthetic")
        if not same:
            continue
        n_ok = bool(np.all(b[count] == copies * a[count]))
        check(f"{count}", n_ok, f"synthetic = {copies} × fixture on {len(ka)} reflections")
        want = a[sigma] / np.sqrt(copies)
        rel = np.abs(b[sigma] - want) / want
        check(f"{sigma}", float(rel.max()) <= 2e-6, f"max relative difference from fixture/√{copies}: {rel.max():.2e}")
        z = (b[value] - a[value]) / b[sigma]
        n = len(z)
        mean, sd = float(z.mean()), float(z.std())
        check(
            f"{value} noise",
            abs(mean) <= 5 / np.sqrt(n) and abs(sd - 1) <= 5 / np.sqrt(2 * n),
            f"z mean {mean:+.4f} (|·| ≤ {5 / np.sqrt(n):.4f}), sd {sd:.4f} (1 ± {5 / np.sqrt(2 * n):.4f}), "
            f"max |z| {np.abs(z).max():.2f}",
        )
    print("ALL PASS" if failures == 0 else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
