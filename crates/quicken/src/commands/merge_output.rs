//! `quicken merge`'s outputs: the merged MTZ (as DIALS' `MergedMTZCreator`
//! fills it) and `merged.json` (DIALS' statistics layout).

use std::collections::HashMap;

use quicken::merging::french_wilson::{Amplitudes, Truncated};
use quicken::merging::mtz::mtz_symmetry;
use quicken::merging::report;
use quicken::merging::state::Merged;
use quicken::merging::statistics::{HalfDatasets, Statistics};
use quicken_reflection::mtz::{MISSING, Mtz, MtzColumn, MtzDataset};
use serde_json::{Map, Value, json};

/// The rows of the MTZ and every column, by name, before the file is laid out.
pub struct MtzContents<'a> {
    pub title: String,
    pub history: Vec<String>,
    pub cell: [f64; 6],
    pub hall: &'a str,
    pub dataset: MtzDataset,
    /// The merged intensities, one row per reflection: the file's rows.
    pub normal: &'a Merged,
    /// With Friedel mates apart, the minus side at the negated index.
    pub anomalous: Option<&'a Merged>,
    pub truncated: Option<&'a Truncated>,
    pub half_datasets: Option<&'a HalfDatasets>,
    /// FreeR_flag, one per row of `normal`.
    pub free: Option<&'a [i32]>,
}

/// Values at `hkl`'s rows of the file: `rows` maps an index to its row.
struct Filler<'a> {
    rows: &'a HashMap<[i32; 3], usize>,
    n: usize,
}

impl Filler<'_> {
    fn column(&self, hkl: &[[i32; 3]], values: impl Iterator<Item = f64>, sign: i32) -> Vec<f32> {
        let mut out = vec![MISSING; self.n];
        for (h, v) in hkl.iter().zip(values) {
            if let Some(&row) = self.rows.get(&h.map(|x| x * sign)) {
                out[row] = v as f32;
            }
        }
        out
    }
}

/// The MTZ, as DIALS writes it: rows in increasing (h, k, l) of the merged
/// intensities; FreeR_flag in the base dataset; then IMEAN, SIGIMEAN, N, F,
/// SIGF, I(±), SIGI(±), N(±), F(±), SIGF(±), DANO, SIGDANO, IHALF1/2,
/// SIGIHALF1/2 and NHALF1/2, each where it exists, missing values NaN.
pub fn build_mtz(c: &MtzContents) -> Result<Mtz, String> {
    let mut order: Vec<usize> = (0..c.normal.hkl.len()).collect();
    order.sort_by_key(|&i| c.normal.hkl[i]);
    let hkl: Vec<[i32; 3]> = order.iter().map(|&i| c.normal.hkl[i]).collect();
    let rows: HashMap<[i32; 3], usize> = hkl.iter().enumerate().map(|(r, &h)| (h, r)).collect();
    let fill = Filler {
        rows: &rows,
        n: hkl.len(),
    };
    let mut columns = Vec::new();
    let mut push = |label: &str, kind: char, dataset: usize, values: Vec<f32>| {
        columns.push(MtzColumn {
            label: label.into(),
            kind,
            dataset,
            values,
        });
    };
    if let Some(free) = c.free {
        push(
            "FreeR_flag",
            'I',
            0,
            order.iter().map(|&i| free[i] as f32).collect(),
        );
    }
    let normal = c.normal;
    push(
        "IMEAN",
        'J',
        1,
        fill.column(&normal.hkl, normal.intensity.iter().copied(), 1),
    );
    push(
        "SIGIMEAN",
        'Q',
        1,
        fill.column(&normal.hkl, normal.sigma.iter().copied(), 1),
    );
    push(
        "N",
        'I',
        1,
        fill.column(&normal.hkl, normal.n.iter().map(|&n| n as f64), 1),
    );
    let amplitudes = |a: &Amplitudes, sign: i32| {
        (
            fill.column(&a.hkl, a.f.iter().copied(), sign),
            fill.column(&a.hkl, a.sigma.iter().copied(), sign),
        )
    };
    if let Some(t) = c.truncated {
        let (f, s) = amplitudes(&t.amplitudes, 1);
        push("F", 'F', 1, f);
        push("SIGF", 'Q', 1, s);
    }
    if let Some(a) = c.anomalous {
        // The minus side is stored at −h, so looking up h · sign puts each
        // side on its reflection's row: h and −h are never both in the ASU.
        let side = |sign: i32, values: &[f64]| fill.column(&a.hkl, values.iter().copied(), sign);
        push("I(+)", 'K', 1, side(1, &a.intensity));
        push("SIGI(+)", 'M', 1, side(1, &a.sigma));
        push("I(-)", 'K', 1, side(-1, &a.intensity));
        push("SIGI(-)", 'M', 1, side(-1, &a.sigma));
        let n: Vec<f64> = a.n.iter().map(|&n| n as f64).collect();
        push("N(+)", 'I', 1, side(1, &n));
        push("N(-)", 'I', 1, side(-1, &n));
    }
    if let Some(t) = c.truncated {
        if let Some(a) = &t.anomalous {
            let side =
                |sign: i32, values: &[f64]| fill.column(&a.hkl, values.iter().copied(), sign);
            push("F(+)", 'G', 1, side(1, &a.f));
            push("SIGF(+)", 'L', 1, side(1, &a.sigma));
            push("F(-)", 'G', 1, side(-1, &a.f));
            push("SIGF(-)", 'L', 1, side(-1, &a.sigma));
        }
        if let Some(d) = &t.dano {
            let (f, s) = amplitudes(d, 1);
            push("DANO", 'D', 1, f);
            push("SIGDANO", 'Q', 1, s);
        }
    }
    if let Some(h) = c.half_datasets {
        let opt = |v: &[Option<f64>]| v.iter().map(|x| x.unwrap_or(f64::NAN)).collect::<Vec<_>>();
        for k in 0..2 {
            let n = k + 1;
            push(
                &format!("IHALF{n}"),
                'J',
                1,
                fill.column(&h.hkl, opt(&h.intensity[k]).into_iter(), 1),
            );
            push(
                &format!("SIGIHALF{n}"),
                'Q',
                1,
                fill.column(&h.hkl, opt(&h.sigma[k]).into_iter(), 1),
            );
        }
        for k in 0..2 {
            push(
                &format!("NHALF{}", k + 1),
                'R',
                1,
                fill.column(&h.hkl, h.n[k].iter().map(|&n| n as f64), 1),
            );
        }
    }
    Ok(Mtz {
        title: c.title.clone(),
        history: c.history.clone(),
        cell: c.cell,
        symmetry: mtz_symmetry(c.hall)?,
        datasets: vec![c.dataset.clone()],
        hkl,
        columns,
    })
}

/// `merged.json`: DIALS' statistics for one wavelength (`"%.5f"` key):
/// `scaling_tables`, `merging_stats`, `merging_stats_anom` and
/// `table_1_stats`, and quicken's additions under `quicken`.
pub fn merged_json(
    wavelength: f64,
    stats: Option<&Statistics>,
    table_1: Option<&str>,
    centric: bool,
    quicken: Value,
) -> Value {
    let mut d = Map::new();
    if let Some(s) = stats {
        d.insert(
            "scaling_tables".into(),
            report::scaling_tables(&s.normal, s.anomalous.as_ref(), centric),
        );
        d.insert("merging_stats".into(), report::as_dict(&s.normal));
        if let Some(t) = table_1 {
            d.insert("table_1_stats".into(), json!(t));
        }
        if let Some(a) = &s.anomalous {
            d.insert("merging_stats_anom".into(), report::as_dict(a));
        }
    }
    d.insert("quicken".into(), quicken);
    let mut out = Map::new();
    out.insert(format!("{wavelength:.5}"), Value::Object(d));
    Value::Object(out)
}
