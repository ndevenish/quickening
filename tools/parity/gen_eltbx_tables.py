"""Capture cctbx's element tables (n_gaussian, Sasaki, van der Waals) and an oracle.

Run with the DIALS python (`cctbx.python tools/parity/gen_eltbx_tables.py`).

Writes:
  crates/quicken/src/reference/data/n_gaussian.txt
      One line per (table entry, term count), in cctbx table order, 6 terms
      first: `label n_terms max_stol max_relative_error a1 b1 ... an bn`, from
      `n_gaussian_table_entry(label, n_terms)` (floats as Python repr, which
      round-trips the f64 exactly).
  crates/quicken/src/reference/data/sasaki_index.txt
      One line per element, in cctbx table order:
      `label z wide k_first k l1_first l1 l2_first l2 l3_first l3`, where each
      table field is a 280-point block index into sasaki.bin (-1: no table) and
      the `*_first` fields are the edge-table starts as cctbx's generated
      sasaki.cpp spells them ("%.4f").
  crates/quicken/src/reference/data/sasaki.bin
      The raw (fp, fdp) pairs, little-endian f32, 280 pairs per block: the
      values of cctbx's `struct raw { float fp; float fdp; }`, i.e. the .tbl
      decimal parsed as a double literal and narrowed to float.
  crates/quicken/src/reference/data/vdw_radii.txt
      `symbol radius` per entry of `cctbx.eltbx.van_der_waals_radii.vdw.table`.
  crates/quicken/tests/data/eltbx_oracle.txt
      The oracle for the unit tests in reference/eltbx.rs (see the line tags).

The Sasaki tables are parsed with cctbx's own build-time generator
(`cctbx.source_generators.eltbx.generate_sasaki_cpp`).
"""

import struct
from pathlib import Path

from cctbx import crystal, xray
from cctbx.array_family import flex
from cctbx.eltbx import sasaki, van_der_waals_radii
from cctbx.eltbx import xray_scattering as xs
from cctbx.masks import vdw_radii_from_xray_structure
from cctbx.source_generators.eltbx import generate_sasaki_cpp as gs

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "crates/quicken/src/reference/data"
ORACLE = ROOT / "crates/quicken/tests/data/eltbx_oracle.txt"

D_MINS = [0.0, -1.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.3, 1.6, 2.0, 3.0, 5.0]

WAVELENGTHS = [0.5, 0.9762, 1.0, 1.3041856288909912, 1.54, 1.7433, 2.0, 0.1, 2.89, 3.5]

# Labels for the label-handling oracle: get_standard_label (exact and not),
# n_gaussian lookup, Sasaki lookup and vdW radius.
LABELS = [
    "H", "D", "T", "h", "d", "Hiso", "HISO", "H1-", "D1-", "T1-", "C", "c", "N",
    "O", "o", "S", "Se", "SE", "se", "Fe", "FE", "fe", "Fe2+", "FE2+", "Fe+2",
    "Fe3+", "Fe4+", "Fe2-", "Fe2", "Fe+", "O1-", "O2-", "O-", "O-1", "O2+",
    "Zn2+", "ZN2+", "Zn+2", "Zn1+", "Cu1+", "Cu2+", "Cu3+", "S2-", "Cl1-",
    "Cl-", "CL", "Na1+", "Na+", "Mg2+", "K1+", "Ca2+", "Mn2+", "Co2+", "Ni2+",
    "Hg", "Hg2+", "Pt", "Au", "U", "U6+", "Cval", "Sival", "Si4+", "X", "Q",
    "Es", "Lr", "He", "Li", "Be", "B", "Bi", "Po", "Ac", "Cf", "Cm", "Am", "Pu",
    "Np", "Pa", "Th", "Ra", "Fr", "At", "Rn", "Xe", "I1-", "Br1-", "Br",
    " Fe", "Fe ", " Fe2+ ", "", " ", "1", "+", "2+", "Ca 2+", "SE1", "C1", "C12",
    "N1+", "Pb", "Pb2+", "Pb4+", "W", "W6+", "Ir3+", "Yb2+",
    "const", "AX", "TX", "XX", "unknown",
]


def r(x):
    return repr(float(x))


def write_n_gaussian():
    lines = []
    for i in range(xs.n_gaussian_table_size()):
        for n in range(6, 0, -1):
            e = xs.n_gaussian_table_entry(label_of(i), n)
            g = e.gaussian()
            assert g.c() == 0 and not g.use_c()
            ab = []
            for a, b in zip(g.array_of_a(), g.array_of_b()):
                ab += [r(a), r(b)]
            lines.append(
                " ".join([e.label(), str(n), r(e.max_stol()), r(e.max_relative_error())] + ab)
            )
    (DATA / "n_gaussian.txt").write_text("\n".join(lines) + "\n")


_LABELS = None


def label_of(i):
    """The i-th n_gaussian table label (cctbx exposes no direct accessor)."""
    global _LABELS
    if _LABELS is None:
        _LABELS = []
        # Every n_gaussian label is a standard label, or is reached from one.
        cands = list(xs.standard_labels_list())
        by_index = {}
        for c in cands:
            try:
                j = xs.n_gaussian_table_index(c)
            except RuntimeError:
                continue
            by_index.setdefault(j, xs.n_gaussian_table_entry(c, 6).label())
        n = xs.n_gaussian_table_size()
        assert sorted(by_index) == list(range(n)), "unreached n_gaussian entries"
        _LABELS = [by_index[j] for j in range(n)]
    return _LABELS[i]


def write_sasaki():
    d = Path(gs.reference_tables_directory)
    with open(d / "fpwide.tbl") as f:
        wide = gs.collect_tables(f, 0)
    with open(d / "fpk.tbl") as f:
        k = gs.collect_tables(f, 1)
    with open(d / "fpl.tbl") as f:
        l_ = gs.collect_tables(f, 1)
    combined = gs.combine_tables(wide, k, l_)
    blocks = []
    index = []
    for ct in combined:
        fields = [ct.wide.atomic_symbol, str(ct.wide.atomic_number)]
        for j, edge in enumerate((ct.wide, ct.k, ct.l1, ct.l2, ct.l3)):
            if j > 0:
                fields.append("%.4f" % (edge.first,) if edge else "0.")
            if edge:
                blocks.append(edge)
                fields.append(str(len(blocks) - 1))
            else:
                fields.append("-1")
        index.append(" ".join(fields))
    out = bytearray()
    for b in blocks:
        assert len(b.fp) == len(b.fdp) == 280
        for fp, fdp in zip(b.fp, b.fdp):
            # A C++ double literal narrowed to float: (float)strtod(s).
            out += struct.pack("<ff", float(fp), float(fdp))
    (DATA / "sasaki_index.txt").write_text("\n".join(index) + "\n")
    (DATA / "sasaki.bin").write_bytes(bytes(out))
    return combined


def write_vdw():
    lines = [f"{k} {r(v)}" for k, v in van_der_waals_radii.vdw.table.items()]
    (DATA / "vdw_radii.txt").write_text("\n".join(lines) + "\n")


def fnv(values):
    """FNV-1a 64 over the little-endian f64 bytes of `values`."""
    h = 0xCBF29CE484222325
    for v in values:
        for byte in struct.pack("<d", v):
            h ^= byte
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def structure(labels):
    cs = crystal.symmetry(unit_cell=(50, 60, 70, 90, 90, 90), space_group_symbol="P1")
    sc = flex.xray_scatterer()
    for lb in labels:
        sc.append(xray.scatterer(label="X", site=(0.1, 0.2, 0.3), u=0.1, scattering_type=lb))
    return xray.structure(crystal_symmetry=cs, scatterers=sc)


def sasaki_via_structure(label, wl):
    """What DIALS gets: xray_structure.set_inelastic_form_factors(photon=wl, table='sasaki')."""
    xrs = structure([label])
    try:
        xrs.set_inelastic_form_factors(photon=wl, table="sasaki")
    except Exception:
        return "ERR"
    s = xrs.scatterers()[0]
    return f"{r(s.fp)} {r(s.fdp)} {int(s.flags.use_fp_fdp())}"


def write_oracle(combined):
    out = ["stdlabels " + " ".join(xs.standard_labels_list())]
    # n_gaussian selection: label d_min -> n_terms and a hash of a then b.
    for i in range(xs.n_gaussian_table_size()):
        lb = label_of(i)
        for d in D_MINS:
            try:
                g = xs.n_gaussian_table_entry(lb, d, 0).gaussian()
            except RuntimeError:
                out.append(f"ng {lb} {r(d)} ERR")
                continue
            a = list(g.array_of_a())
            b = list(g.array_of_b())
            out.append(f"ng {lb} {r(d)} {len(a)} {fnv(a + b + [g.c()])}")
    # A few entries in full, as the DIALS path builds them.
    for lb in ["C", "N", "O", "S", "Fe", "Zn2+", "H", "D", "Hg"]:
        for d in [0.0, 1.3, 2.0]:
            std = xs.get_standard_label(label=lb, exact=True, optional=True)
            g = xs.n_gaussian_table_entry(std, d, 0).gaussian()
            ab = " ".join(r(x) for x in list(g.array_of_a()) + list(g.array_of_b()))
            out.append(f"ngfull {lb} {r(d)} {g.n_terms()} {r(g.c())} {ab}")
    # Labels.
    for lb in LABELS:
        q = lb.replace(" ", "_")
        for exact in (True, False):
            try:
                s = xs.get_standard_label(label=lb, exact=exact, optional=True)
                s = "NONE" if s is None else s
            except Exception:
                s = "ERR"
            out.append(f"std {q} {int(exact)} {s}")
        try:
            std = xs.get_standard_label(label=lb, exact=True, optional=True)
            if std is None:
                ng = "NONE"
            else:
                g = xs.n_gaussian_table_entry(std, 1.3, 0).gaussian()
                ng = f"{g.n_terms()} {fnv(list(g.array_of_a()) + list(g.array_of_b()) + [g.c()])}"
        except Exception:
            ng = "ERR"
        out.append(f"nglabel {q} {ng}")
        out.append(f"sasakilabel {q} {sasaki_via_structure(lb, 1.0)}")
        try:
            v = vdw_radii_from_xray_structure(xray_structure=structure([lb]))
            vd = r(v[0])
        except Exception:
            vd = "ERR"
        out.append(f"vdw {q} {vd}")
    for lb in van_der_waals_radii.vdw.table:
        try:
            vd = r(vdw_radii_from_xray_structure(xray_structure=structure([lb]))[0])
        except Exception:
            vd = "ERR"
        out.append(f"vdw {lb} {vd}")
    # Sasaki: every element at the fixed wavelengths.
    for ct in combined:
        lb = ct.wide.atomic_symbol
        for wl in WAVELENGTHS:
            out.append(f"sasaki {lb} {r(wl)} {sasaki_via_structure(lb, wl)}")
    # Around the edges of a few elements: the edge, the table ends, steps.
    for ct in combined:
        lb = ct.wide.atomic_symbol
        if lb not in ("S", "Fe", "Zn", "Se", "Hg", "U", "Be"):
            continue
        for edge in (ct.k, ct.l1, ct.l2, ct.l3):
            if not edge:
                continue
            e = float(edge.edge_wave_length)
            first = edge.first
            last = first + 279 * 0.0001
            pts = [e, e - 1e-5, e + 1e-5, e - 0.0003, e + 0.0007, first, last,
                   first - 1e-6, last + 1e-6, first - 1e-3, last + 1e-3,
                   first + 0.01234567, (first + last) / 2]
            for wl in pts:
                out.append(f"sasaki {lb} {r(wl)} {sasaki_via_structure(lb, wl)}")
    # Direct table at_angstrom (no f32 wavelength cast), for a few points.
    for lb in ("Fe", "Se", "Hg", "S"):
        t = sasaki.table(lb)
        for wl in (0.9762, 1.3041856288909912, 1.7433, 1.0):
            v = t.at_angstrom(wl)
            out.append(f"sasakidirect {lb} {r(wl)} {r(v.fp())} {r(v.fdp())}")
    ORACLE.parent.mkdir(parents=True, exist_ok=True)
    ORACLE.write_text("\n".join(out) + "\n")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    write_n_gaussian()
    combined = write_sasaki()
    write_vdw()
    write_oracle(combined)


if __name__ == "__main__":
    main()
