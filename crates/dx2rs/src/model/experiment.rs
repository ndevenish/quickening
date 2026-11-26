//! `Experiment` and `ExperimentList`.

use serde_json::Value;

use super::{Beam, Detector, Goniometer, ImageSequence, Scan};

/// One experiment: indices into the list's model arenas.
#[derive(Debug, Clone, PartialEq)]
pub struct Experiment {
    pub identifier: String,
    pub beam: Option<usize>,
    pub detector: Option<usize>,
    pub goniometer: Option<usize>,
    pub scan: Option<usize>,
    pub crystal: Option<usize>,
    pub profile: Option<usize>,
    pub scaling_model: Option<usize>,
    pub imageset: Option<usize>,
}

/// Serial (still) or rotation, decided from the scan (PLAN §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExperimentKind {
    Still,
    Rotation,
}

/// An experiment list with arena storage for shared models.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExperimentList {
    pub experiments: Vec<Experiment>,
    pub history: Vec<String>,
    pub imagesets: Vec<ImageSequence>,
    pub beams: Vec<Beam>,
    pub detectors: Vec<Detector>,
    pub goniometers: Vec<Goniometer>,
    pub scans: Vec<Scan>,
    /// Crystals, profiles and scaling models are opaque in Phase 1: kept and written back.
    pub crystals: Vec<Value>,
    pub profiles: Vec<Value>,
    pub scaling_models: Vec<Value>,
}

impl ExperimentList {
    pub fn len(&self) -> usize {
        self.experiments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.experiments.is_empty()
    }

    pub fn beam(&self, e: &Experiment) -> Option<&Beam> {
        e.beam.map(|i| &self.beams[i])
    }
    pub fn detector(&self, e: &Experiment) -> Option<&Detector> {
        e.detector.map(|i| &self.detectors[i])
    }
    pub fn goniometer(&self, e: &Experiment) -> Option<&Goniometer> {
        e.goniometer.map(|i| &self.goniometers[i])
    }
    pub fn scan(&self, e: &Experiment) -> Option<&Scan> {
        e.scan.map(|i| &self.scans[i])
    }
    pub fn imageset(&self, e: &Experiment) -> Option<&ImageSequence> {
        e.imageset.map(|i| &self.imagesets[i])
    }

    /// Still if the scan is absent or a single zero-width image; rotation otherwise.
    pub fn kind(&self, e: &Experiment) -> ExperimentKind {
        match self.scan(e) {
            Some(s) if !s.is_still() => ExperimentKind::Rotation,
            _ => ExperimentKind::Still,
        }
    }

    /// Add `beam` unless an identical one is already stored; returns its index.
    pub fn intern_beam(&mut self, beam: Beam) -> usize {
        intern(&mut self.beams, beam)
    }
    pub fn intern_detector(&mut self, d: Detector) -> usize {
        intern(&mut self.detectors, d)
    }
    pub fn intern_goniometer(&mut self, g: Goniometer) -> usize {
        intern(&mut self.goniometers, g)
    }

    /// Check that every index is in range and identifiers are unique.
    pub fn validate(&self) -> Result<(), String> {
        let check = |what: &str, i: Option<usize>, n: usize| match i {
            Some(i) if i >= n => Err(format!("experiment {what} index {i} out of range ({n})")),
            _ => Ok(()),
        };
        let mut ids = std::collections::HashSet::new();
        for e in &self.experiments {
            check("beam", e.beam, self.beams.len())?;
            check("detector", e.detector, self.detectors.len())?;
            check("goniometer", e.goniometer, self.goniometers.len())?;
            check("scan", e.scan, self.scans.len())?;
            check("crystal", e.crystal, self.crystals.len())?;
            check("profile", e.profile, self.profiles.len())?;
            check("scaling_model", e.scaling_model, self.scaling_models.len())?;
            check("imageset", e.imageset, self.imagesets.len())?;
            if !e.identifier.is_empty() && !ids.insert(e.identifier.as_str()) {
                return Err(format!("duplicate experiment identifier {}", e.identifier));
            }
        }
        Ok(())
    }
}

fn intern<T: PartialEq>(v: &mut Vec<T>, x: T) -> usize {
    // Only the most recent models are searched: consecutive serial images usually share
    // the last model, and a full search would be quadratic for 100k-image lists.
    let start = v.len().saturating_sub(8);
    if let Some(k) = v[start..].iter().rposition(|y| *y == x) {
        return start + k;
    }
    v.push(x);
    v.len() - 1
}
