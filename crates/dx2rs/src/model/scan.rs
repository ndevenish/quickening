//! Scans (dxtbx `Scan`), `properties` form only.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// One per-image property column. dxtbx writes keys sorted by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Column {
    Int(Vec<i64>),
    Float(Vec<f64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    Other(Vec<Value>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scan {
    /// 1-based inclusive `[first, last]`.
    pub image_range: [i64; 2],
    pub batch_offset: i64,
    pub properties: BTreeMap<String, Column>,
    pub valid_image_ranges: Map<String, Value>,
}

impl Scan {
    pub fn num_images(&self) -> usize {
        (self.image_range[1] - self.image_range[0] + 1).max(0) as usize
    }

    fn floats(&self, name: &str) -> Option<&[f64]> {
        match self.properties.get(name)? {
            Column::Float(v) => Some(v),
            _ => None,
        }
    }

    /// Per-image start angles in degrees.
    pub fn oscillation(&self) -> Option<&[f64]> {
        self.floats("oscillation")
    }

    /// Per-image oscillation width in degrees; derived from consecutive starts when the
    /// column is missing (as in DIALS-written rotation scans).
    pub fn oscillation_width(&self) -> f64 {
        if let Some(w) = self.floats("oscillation_width") {
            return w.first().copied().unwrap_or(0.0);
        }
        match self.oscillation() {
            Some([a, b, ..]) => b - a,
            _ => 0.0,
        }
    }

    pub fn exposure_times(&self) -> Option<&[f64]> {
        self.floats("exposure_time")
    }

    pub fn epochs(&self) -> Option<&[f64]> {
        self.floats("epochs")
    }

    /// A still: a single image with zero oscillation width.
    pub fn is_still(&self) -> bool {
        self.num_images() == 1 && self.oscillation_width() == 0.0
    }

    /// Change the image range as dxtbx `set_image_range` then
    /// `set_oscillation((start, width))` do. Oscillation starts are regenerated
    /// (dxtbx's partial fix for cctbx/dxtbx#497), but other per-image
    /// properties such as epochs are only truncated to the new length, keeping
    /// the first entries rather than those of the retained images. This
    /// reproduces that open bug deliberately, to match DIALS' trimmed scans.
    pub fn set_image_range(&mut self, image_range: [i64; 2], oscillation: [f64; 2]) {
        self.image_range = image_range;
        let n = self.num_images().max(1);
        for c in self.properties.values_mut() {
            match c {
                Column::Int(v) => v.truncate(n),
                Column::Float(v) => v.truncate(n),
                Column::Bool(v) => v.truncate(n),
                Column::Str(v) => v.truncate(n),
                Column::Other(v) => v.truncate(n),
            }
        }
        let starts = (0..n)
            .map(|i| oscillation[0] + oscillation[1] * i as f64)
            .collect();
        self.properties
            .insert("oscillation".into(), Column::Float(starts));
        if n == 1 {
            self.properties.insert(
                "oscillation_width".into(),
                Column::Float(vec![oscillation[1]]),
            );
        } else {
            self.properties.remove("oscillation_width");
        }
    }

    /// A still scan for one image (1-based `image`).
    pub fn still(image: i64, epoch: f64, exposure_time: f64) -> Self {
        let mut p = BTreeMap::new();
        p.insert("epochs".into(), Column::Float(vec![epoch]));
        p.insert("exposure_time".into(), Column::Float(vec![exposure_time]));
        p.insert("oscillation".into(), Column::Float(vec![0.0]));
        p.insert("oscillation_width".into(), Column::Float(vec![0.0]));
        Scan {
            image_range: [image, image],
            batch_offset: 0,
            properties: p,
            valid_image_ranges: Map::new(),
        }
    }
}
