//! Rotation spot parity with `dials.find_spots` (PLAN M6, docs/validation.md §2): per-image
//! thresholds and 2D labels, merged across images ([`Merger`]), measured and filtered,
//! give exactly DIALS' `strong.refl` for the first 12 images of the thaumatin sweep,
//! column for column and in file order, for both dispersion algorithms.
//!
//! Needs the thaumatin data and the `thaumatin_rotation_1_12*.refl` references from
//! `tools/parity/make_references.sh`; skipped when absent.

mod common;

use std::path::Path;

use common::{Input, ref_dir};
use quicken_reflection::refl;
use quicken_spotfinder::filter::SpotFilter;
use quicken_spotfinder::measure::{DialsFilter, Measured, measure, raster_key};
use quicken_spotfinder::merge::Merger;
use quicken_spotfinder::{Dispersion, reference};

const IMAGES: u32 = 12;

fn check(reference_file: &str, extended: bool) {
    let path = ref_dir().join(reference_file);
    let data = std::env::var_os("DIALS_DATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Users/nickd/dials/data/dials_data".into());
    let master = data.join("thaumatin_i03_rotation/thau_2_1.nxs");
    if !path.exists() || !master.exists() {
        eprintln!(
            "skipping: {} or {} not found",
            path.display(),
            master.display()
        );
        return;
    }
    let input = Input::open(Path::new(&master));
    let filter = DialsFilter {
        min_spot_size: SpotFilter::auto_min_spot_size(&input.panel_type),
        max_spot_size: 1000,
        max_separation: Some(2.0),
    };
    let p = Dispersion::default();
    let mut merger = Merger::new();
    let mut done = Vec::new();
    for z in 0..IMAGES {
        let values = input.values(z as usize);
        let strong = if extended {
            reference::dispersion_extended_mask(&values, input.width, &input.mask(), &p)
        } else {
            reference::dispersion_mask(&values, input.width, &input.mask(), &p)
        };
        done.extend(merger.push(z, reference::label_pixels(&strong, &values, input.width, z)));
    }
    done.extend(merger.finish());
    done.sort_by_key(|s| raster_key(&s[0]));
    let spots: Vec<(i32, Measured)> = done
        .iter()
        .filter(|s| filter.size_ok(s.len()))
        .map(|s| (0, measure(s)))
        .filter(|(_, m)| filter.accepts(m))
        .collect();
    let got = common::refl_table(&spots);
    let [want] = &refl::read(&path).unwrap()[..] else {
        panic!("one table expected");
    };
    let names = |t: &quicken_reflection::ReflectionTable| {
        t.columns().map(|(n, _)| n.to_string()).collect::<Vec<_>>()
    };
    assert_eq!(names(&got), names(want));
    assert_eq!(got.nrows(), want.nrows(), "spots");
    for (name, col) in want.columns() {
        assert!(
            got.get(name) == Some(col),
            "{reference_file}: column {name} differs"
        );
    }
    assert!(spots.iter().any(|(_, m)| m.bbox[5] - m.bbox[4] > 1));
    eprintln!("{reference_file}: {} spots identical", got.nrows());
}

#[test]
fn thaumatin_dispersion_extended() {
    check("thaumatin_rotation_1_12.refl", true);
}

#[test]
fn thaumatin_dispersion() {
    check("thaumatin_rotation_1_12_dispersion.refl", false);
}
