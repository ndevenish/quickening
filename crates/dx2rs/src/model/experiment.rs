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

    /// Move every experiment of `other` to the end of this list, with its own models:
    /// nothing is shared between the two lists, as `dials.import` keeps the models of
    /// separate NXmx files apart. History lines are appended.
    pub fn append(&mut self, other: ExperimentList) {
        fn shift(i: Option<usize>, by: usize) -> Option<usize> {
            i.map(|i| i + by)
        }
        let (b, d, g, s) = (
            self.beams.len(),
            self.detectors.len(),
            self.goniometers.len(),
            self.scans.len(),
        );
        let (c, p, m, im) = (
            self.crystals.len(),
            self.profiles.len(),
            self.scaling_models.len(),
            self.imagesets.len(),
        );
        self.experiments
            .extend(other.experiments.into_iter().map(|e| Experiment {
                identifier: e.identifier,
                beam: shift(e.beam, b),
                detector: shift(e.detector, d),
                goniometer: shift(e.goniometer, g),
                scan: shift(e.scan, s),
                crystal: shift(e.crystal, c),
                profile: shift(e.profile, p),
                scaling_model: shift(e.scaling_model, m),
                imageset: shift(e.imageset, im),
            }));
        self.history.extend(other.history);
        self.imagesets.extend(other.imagesets);
        self.beams.extend(other.beams);
        self.detectors.extend(other.detectors);
        self.goniometers.extend(other.goniometers);
        self.scans.extend(other.scans);
        self.crystals.extend(other.crystals);
        self.profiles.extend(other.profiles);
        self.scaling_models.extend(other.scaling_models);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn one(id: &str, crystal: &str) -> ExperimentList {
        ExperimentList {
            experiments: vec![Experiment {
                identifier: id.into(),
                beam: None,
                detector: None,
                goniometer: None,
                scan: None,
                crystal: Some(0),
                profile: None,
                scaling_model: None,
                imageset: None,
            }],
            history: vec![format!("made {id}")],
            crystals: vec![Value::String(crystal.into())],
            ..Default::default()
        }
    }

    #[test]
    fn append_offsets_model_indices() {
        let mut a = one("a", "first");
        a.append(one("b", "second"));
        assert_eq!(a.len(), 2);
        assert_eq!(a.experiments[1].identifier, "b");
        assert_eq!(a.experiments[1].crystal, Some(1));
        assert_eq!(a.experiments[1].profile, None);
        assert_eq!(a.crystals[1], Value::String("second".into()));
        assert_eq!(a.history, ["made a", "made b"]);
        a.validate().unwrap();
    }
}
