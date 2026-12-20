//! Numbered miniCBF, ADSC SMV and Rayonix MMX rotation sweeps.
mod header;
mod models;
pub(crate) use header::{Encoding, Layout};

use super::{Format, FormatError, Result, attenuation};
use crate::model::{
    detector::{Group, HierarchyChild},
    scan::Column,
    *,
};
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Template {
    dir: PathBuf,
    prefix: String,
    width: usize,
    suffix: String,
}

pub fn accepts(path: &Path) -> bool {
    path.extension().and_then(|x| x.to_str()).is_some_and(|x| {
        ["img", "smv", "cbf", "mccd", "tif", "tiff"]
            .iter()
            .any(|s| x.eq_ignore_ascii_case(s))
            || (!x.is_empty()
                && (x.bytes().all(|b| b.is_ascii_digit()) || x.bytes().all(|b| b == b'#')))
    })
}

impl Template {
    pub fn parse(path: &Path) -> Result<(Self, Option<usize>)> {
        let invalid = || {
            FormatError(format!(
                "{}: expected a numbered image or # template",
                path.display()
            ))
        };
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(invalid)?;
        let stem = if name.ends_with('#') || name.ends_with(|c: char| c.is_ascii_digit()) {
            name
        } else {
            name.rsplit_once('.').ok_or_else(invalid)?.0
        };
        let prefix = if stem.ends_with('#') {
            stem.trim_end_matches('#')
        } else {
            stem.trim_end_matches(|c: char| c.is_ascii_digit())
        };
        let width = stem.len() - prefix.len();
        if !(1..=10).contains(&width) || prefix.contains('#') {
            return Err(invalid());
        }
        let index = if stem.ends_with('#') {
            None
        } else {
            let n = stem[prefix.len()..].parse::<i32>().map_err(|_| invalid())?;
            if n <= 0 {
                return Err(invalid());
            }
            Some(n as usize)
        };
        let dir = std::path::absolute(path.parent().unwrap_or(Path::new(".")).join("."))
            .map_err(|e| FormatError(e.to_string()))?;
        Ok((
            Self {
                dir,
                prefix: prefix.into(),
                width,
                suffix: name[stem.len()..].into(),
            },
            index,
        ))
    }
    fn name(&self, number: &str) -> PathBuf {
        self.dir
            .join(format!("{}{}{}", self.prefix, number, self.suffix))
    }
    pub fn path(&self, n: usize) -> PathBuf {
        self.name(&format!("{n:0width$}", width = self.width))
    }
    fn pattern(&self) -> PathBuf {
        self.name(&"#".repeat(self.width))
    }
    fn discover(&self, frames: &mut BTreeSet<usize>) -> Result<()> {
        let err = |e| FormatError(format!("{}: {e}", self.dir.display()));
        for entry in fs::read_dir(&self.dir).map_err(err)? {
            let name = entry.map_err(err)?.file_name();
            if let Some(digits) = name
                .to_str()
                .and_then(|s| s.strip_prefix(&self.prefix))
                .and_then(|s| s.strip_suffix(&self.suffix))
                && digits.len() == self.width
                && digits.bytes().all(|b| b.is_ascii_digit())
            {
                let n = digits
                    .parse::<i32>()
                    .ok()
                    .filter(|&i| i > 0)
                    .ok_or_else(|| FormatError(format!("invalid image number {digits}")))?;
                frames.insert(n as usize);
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Sequence(pub PathBuf);
impl Format for Sequence {
    fn experiments(&self) -> Result<ExperimentList> {
        import(std::slice::from_ref(&self.0))
    }
}

/// Preserve the order in which templates first occurred. Explicit paths select
/// exactly those images. Each gap starts a new scan, never an invented frame.
pub fn import(inputs: &[PathBuf]) -> Result<ExperimentList> {
    let mut groups = Vec::<(Template, BTreeSet<usize>, bool)>::new();
    let mut indices = HashMap::new();
    for path in inputs {
        let (template, index) = Template::parse(path)?;
        let i = *indices.entry(template.clone()).or_insert_with(|| {
            groups.push((template, BTreeSet::new(), false));
            groups.len() - 1
        });
        let (t, frames, from_template) = &mut groups[i];
        if let Some(n) = index {
            frames.insert(n);
        } else {
            *from_template = true;
            t.discover(frames)?;
        }
    }
    let mut list = ExperimentList::default();
    let mut filename_models = FilenameModels::default();
    for (t, frames, from_template) in groups {
        if frames.is_empty() {
            return Err(FormatError(format!(
                "no images match {}",
                t.pattern().display()
            )));
        }
        let mut iter = frames.into_iter().peekable();
        while let Some(first) = iter.next() {
            let mut last = first;
            while iter.next_if_eq(&(last + 1)).is_some() {
                last += 1;
            }
            // DIALS template= imports build models independently for each
            // sequence. Keep those models out of filename-list interning.
            let share = (!from_template).then_some(&mut filename_models);
            add_sweep(&mut list, &t, first, last, share)?;
        }
    }
    Ok(list)
}

#[derive(Default)]
struct FilenameModels {
    beams: Vec<usize>,
    detectors: Vec<usize>,
    goniometers: Vec<usize>,
}

fn store_model<T: PartialEq>(
    pool: &mut Vec<T>,
    model: T,
    shared: Option<&mut Vec<usize>>,
) -> usize {
    let index = pool.len();
    if let Some(indices) = shared {
        if let Some(existing) = indices.iter().copied().find(|&i| pool[i] == model) {
            return existing;
        }
        indices.push(index);
    }
    pool.push(model);
    index
}

fn add_sweep(
    list: &mut ExperimentList,
    t: &Template,
    first: usize,
    last: usize,
    share: Option<&mut FilenameModels>,
) -> Result<()> {
    let path = t.path(first);
    let m = models::Metadata::read(&path)
        .map_err(|e| FormatError(format!("{}: {e}", path.display())))?;
    let detector = Detector {
        panels: vec![m.panel],
        hierarchy: Group {
            data: Panel::template(String::new(), ""),
            children: vec![HierarchyChild::Panel { panel: 0 }],
        },
    };
    let (beams, detectors, goniometers) = match share {
        Some(models) => (
            Some(&mut models.beams),
            Some(&mut models.detectors),
            Some(&mut models.goniometers),
        ),
        None => (None, None, None),
    };
    let beam = store_model(&mut list.beams, m.beam, beams);
    let detector = store_model(&mut list.detectors, detector, detectors);
    let gon = store_model(
        &mut list.goniometers,
        Goniometer::single_axis([m.axis, 0., 0.]),
        goniometers,
    );
    let n = last - first + 1;
    // Like dials.import template=, only the first frame supplies timing.
    let mut scan = Scan::still(first as i64, m.epoch, m.exposure);
    scan.image_range[1] = last as i64;
    scan.batch_offset = first as i64 - 1;
    for column in scan.properties.values_mut() {
        if let Column::Float(v) = column {
            v.resize(n, 0.)
        }
    }
    scan.properties.insert(
        "oscillation".into(),
        Column::Float((0..n).map(|i| m.start + i as f64 * m.step).collect()),
    );
    if n == 1 {
        scan.properties
            .insert("oscillation_width".into(), Column::Float(vec![m.step]));
    } else {
        scan.properties.remove("oscillation_width");
    }
    let iset = list.imagesets.len();
    list.experiments.push(Experiment {
        identifier: crate::identifier::new(),
        beam: Some(beam),
        detector: Some(detector),
        goniometer: Some(gon),
        scan: Some(list.scans.len()),
        imageset: Some(iset),
        crystal: None,
        profile: None,
        scaling_model: None,
    });
    list.scans.push(scan);
    list.imagesets.push(ImageSequence::new(
        t.pattern().to_string_lossy().into_owned(),
        None,
    ));
    Ok(())
}
