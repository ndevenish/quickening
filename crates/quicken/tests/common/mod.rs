//! Shared setup for the parity tests (each test binary uses a different part).
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use dx2rs::format::nxmx::Nxmx;
use dx2rs::image::{ImageSource, NexusImageSource, ValueMap};

pub fn ref_dir() -> PathBuf {
    std::env::var_os("QUICKEN_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/quicken_ref"))
}

/// A single-panel NXmx file opened as `dials.find_spots` sees it: the image source,
/// value map, panel static mask (pixel mask + mask rectangles), trusted range and
/// panel type.
pub struct Input {
    pub source: NexusImageSource,
    pub map: ValueMap,
    pub width: usize,
    pub static_mask: Option<Vec<bool>>,
    pub trusted_range: (f64, f64),
    pub panel_type: String,
}

impl Input {
    pub fn open(master: &Path) -> Input {
        let nx = Nxmx::open(master).unwrap();
        let list = nx.experiments().unwrap();
        let panel = &list.detectors[0].panels[0];
        let pixel_mask = nx.static_mask().unwrap().map(|mut m| m.swap_remove(0));
        let static_mask = panel.static_mask(pixel_mask).unwrap();
        let source = NexusImageSource::open(master).unwrap();
        Input {
            map: source.value_map(),
            width: source.shape().1,
            source,
            static_mask,
            trusted_range: (panel.trusted_range[0], panel.trusted_range[1]),
            panel_type: panel.kind.clone(),
        }
    }

    pub fn mask(&self) -> quicken_spotfinder::PixelMask<'_> {
        quicken_spotfinder::PixelMask {
            static_mask: self.static_mask.as_deref(),
            trusted_range: self.trusted_range,
        }
    }

    pub fn values(&self, frame: usize) -> Vec<i32> {
        self.map.values(&self.source.image(frame).unwrap())
    }
}

/// The reflection table `dials.find_spots` writes (without shoeboxes) for measured spots
/// `(experiment id, spot)`.
pub fn refl_table(
    spots: &[(i32, quicken_spotfinder::measure::Measured)],
) -> quicken_reflection::ReflectionTable {
    use quicken_reflection::{Column, ReflectionTable, flags};
    let n = spots.len();
    let mut t = ReflectionTable::new();
    let mut put = |name: &str, c: Column| t.insert(name, c).unwrap();
    put(
        "bbox",
        Column::Int6(
            spots
                .iter()
                .map(|(_, m)| m.bbox.map(|v| v as i32))
                .collect(),
        ),
    );
    put("flags", Column::SizeT(vec![flags::STRONG; n]));
    put("id", Column::Int(spots.iter().map(|s| s.0).collect()));
    put(
        "intensity.sum.value",
        Column::Double(spots.iter().map(|(_, m)| m.intensity).collect()),
    );
    put(
        "intensity.sum.variance",
        Column::Double(spots.iter().map(|(_, m)| m.intensity_variance()).collect()),
    );
    put(
        "n_signal",
        Column::Int(spots.iter().map(|(_, m)| m.n_signal as i32).collect()),
    );
    put("panel", Column::SizeT(vec![0; n]));
    put(
        "xyzobs.px.value",
        Column::Vec3Double(spots.iter().map(|(_, m)| m.centroid).collect()),
    );
    put(
        "xyzobs.px.variance",
        Column::Vec3Double(spots.iter().map(|(_, m)| m.variance).collect()),
    );
    t
}
