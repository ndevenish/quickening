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
