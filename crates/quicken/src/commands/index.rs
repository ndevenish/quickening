//! `quicken index`: index still sequences as `dials.ssx_index` does (docs/indexing.md
//! §4.1, M11). Each image is indexed on its own; the output keeps the still-sequence
//! shape (one experiment per lattice, sharing the input's imageset, beam, detector and
//! the image's scan), never DIALS' `ImageSet` conversion.

use std::path::{Path, PathBuf};

use dx2rs::{ExperimentKind, ExperimentList, PxMmStrategy};
use quicken_index::cell::UnitCell;
use quicken_index::detector::{Geometry, Observation, Panel};
use quicken_index::known::KnownSymmetry;
use quicken_index::max_cell::{self, Spot};
use quicken_index::stills::{self, Method, StillResult};
use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::refl;
use quicken_reflection::table::{Column, ReflectionTable, flags};
use rayon::prelude::*;
use tracing::{debug, info, warn};

use super::CommandResult;
use crate::params::index::Params;
use phil_rs::Auto;

/// The input files: one `.expt` and one `.refl`.
fn inputs_of(inputs: &[PathBuf]) -> Result<(&Path, &Path), String> {
    let ext = |p: &PathBuf, e: &str| p.extension().is_some_and(|x| x.eq_ignore_ascii_case(e));
    let expts: Vec<_> = inputs.iter().filter(|p| ext(p, "expt")).collect();
    let refls: Vec<_> = inputs.iter().filter(|p| ext(p, "refl")).collect();
    match (&expts[..], &refls[..]) {
        ([e], [r]) if inputs.len() == 2 => Ok((e, r)),
        _ => Err("index needs one .expt and one .refl file".into()),
    }
}

/// The beam and detector of experiment `i` as indexing geometry.
fn geometry(list: &ExperimentList, i: usize) -> Result<Geometry, String> {
    let e = &list.experiments[i];
    let beam = list
        .beam(e)
        .ok_or_else(|| format!("experiment {i} has no beam"))?;
    let det = list
        .detector(e)
        .ok_or_else(|| format!("experiment {i} has no detector"))?;
    detector_geometry(det, beam.s0())
}

/// A detector and beam (`s0`) as indexing geometry.
pub(crate) fn detector_geometry(det: &dx2rs::Detector, s0: [f64; 3]) -> Result<Geometry, String> {
    let panels = det
        .panels
        .iter()
        .map(|p| {
            let parallax = match p.px_mm_strategy {
                PxMmStrategy::ParallaxCorrectedPxMmStrategy => Some((p.mu, p.thickness)),
                PxMmStrategy::SimplePxMmStrategy => None,
            };
            Panel::new(
                p.origin,
                p.fast_axis,
                p.slow_axis,
                p.pixel_size,
                p.image_size,
                parallax,
            )
        })
        .collect::<Result<_, _>>()?;
    Ok(Geometry { s0, panels })
}

fn col<'a>(t: &'a ReflectionTable, name: &str) -> Result<&'a Column, String> {
    t.get(name)
        .ok_or_else(|| format!("the reflections have no {name} column"))
}

/// One image to index: its experiment, geometry and spots (rows of the input table).
struct Frame {
    expt: usize,
    geom: Geometry,
    rows: Vec<usize>,
    obs: Vec<Observation>,
    bbox: Vec<[i32; 6]>,
}

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let profile = std::env::var_os("QUICKEN_INDEX_PROFILE").is_some();
    let started = profile.then(std::time::Instant::now);
    let (expt_path, refl_path) = inputs_of(inputs)?;
    let list =
        dx2rs::serialize::read(expt_path).map_err(|e| format!("{}: {e}", expt_path.display()))?;
    if list
        .experiments
        .iter()
        .any(|e| list.kind(e) == ExperimentKind::Rotation)
    {
        return Err("index handles still sequences only (rotation data: not yet)".into());
    }
    let read_started = profile.then(std::time::Instant::now);
    let tables = refl::read(refl_path).map_err(|e| e.to_string())?;
    if let Some(t) = read_started {
        info!(
            "index profile read_reflections_s={:.6}",
            t.elapsed().as_secs_f64()
        );
    }
    let [table] = &tables[..] else {
        return Err(format!(
            "{}: expected one reflection table, found {}",
            refl_path.display(),
            tables.len()
        ));
    };
    let (Column::Int(ids), Column::SizeT(panels), Column::Vec3Double(xyz), Column::Vec3Double(var)) = (
        col(table, "id")?,
        col(table, "panel")?,
        col(table, "xyzobs.px.value")?,
        col(table, "xyzobs.px.variance")?,
    ) else {
        return Err("unexpected column types in the reflections".into());
    };
    let bbox = match table.get("bbox") {
        Some(Column::Int6(b)) => Some(b),
        _ => None,
    };

    // Spots by experiment.
    let mut rows_of: Vec<Vec<usize>> = vec![Vec::new(); list.len()];
    for (row, &id) in ids.iter().enumerate() {
        match usize::try_from(id).ok().and_then(|i| rows_of.get_mut(i)) {
            Some(r) => r.push(row),
            None => {
                return Err(format!(
                    "reflection {row} has experiment id {id}, not in the experiment list"
                ));
            }
        }
    }
    let mut frames = Vec::new();
    let mut n_too_few = 0;
    for (expt, rows) in rows_of.into_iter().enumerate() {
        if rows.len() < params.min_spots {
            n_too_few += 1;
            continue;
        }
        let geom = geometry(&list, expt)?;
        let obs = rows
            .iter()
            .map(|&r| {
                let p = panels[r] as usize;
                if p >= geom.panels.len() {
                    return Err(format!("reflection {r} is on panel {p}"));
                }
                Ok(geom.observe(p, [xyz[r][0], xyz[r][1]], [var[r][0], var[r][1]]))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let bbox = rows
            .iter()
            .map(|&r| bbox.map_or([0; 6], |b| b[r]))
            .collect();
        frames.push(Frame {
            expt,
            geom,
            rows,
            obs,
            bbox,
        });
    }
    info!(
        "{} images with ≥ {} spots to index ({} with fewer)",
        frames.len(),
        params.min_spots,
        n_too_few
    );

    let nproc = nproc.or(match params.nproc {
        Some(Auto::Value(n)) => Some(n),
        _ => None,
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(nproc.unwrap_or(0))
        .build()
        .map_err(|e| e.to_string())?;

    let ix = &params.indexing;
    let symmetry = known_symmetry(&ix.known_symmetry)?;
    let max_cell = match (
        ix.max_cell,
        symmetry.as_ref().and_then(KnownSymmetry::max_cell),
    ) {
        (Some(Auto::Value(v)), _) => v,
        (_, Some(v)) => {
            info!("Using max_cell: {v:.1} Å");
            v
        }
        _ => {
            let per_frame: Vec<f64> = pool.install(|| {
                frames
                    .par_iter()
                    .filter_map(|f| {
                        let spots: Vec<Spot> = f
                            .obs
                            .iter()
                            .zip(&f.bbox)
                            .map(|(o, b)| Spot {
                                rlp: o.rlp,
                                panel: o.panel,
                                bbox: *b,
                            })
                            .collect();
                        max_cell::max_cell(&spots)
                    })
                    .collect()
            });
            let v = max_cell::dataset_max_cell(&per_frame)
                .ok_or("Unable to find a max cell for any images")?;
            info!("Setting max cell to {v:.1} Å");
            v
        }
    };
    let mut sp = stills::Params::new(max_cell);
    sp.max_lattices = ix.multiple_lattice_search.max_lattices;
    sp.recycle_cutoff = ix
        .multiple_lattice_search
        .recycle_unindexed_reflections_cutoff;
    sp.min_angular_separation = ix.multiple_lattice_search.minimum_angular_separation;
    sp.hkl_tolerance = ix.index_assignment.simple.hkl_tolerance;
    if let Some(Auto::Value(v)) = ix.basis_vector_combinations.max_refine {
        sp.max_refine = v;
    }
    if let Some(Auto::Value(v)) = ix.basis_vector_combinations.xy_rmsd_threshold {
        sp.xy_rmsd_threshold = v;
    }

    sp.symmetry = symmetry.map(std::sync::Arc::new);
    let mut methods = Vec::new();
    for m in &params.method {
        match m.as_str() {
            "fft1d" => methods.push(Method::Fft1d),
            "real_space_grid_search"
                if sp.symmetry.as_ref().is_some_and(|s| s.unit_cell.is_some()) =>
            {
                methods.push(Method::RealSpaceGridSearch);
            }
            "real_space_grid_search" => {}
            other => return Err(format!("method={other}: not supported by quicken")),
        }
    }
    if methods.is_empty() {
        return Err("no indexing method to try (real_space_grid_search needs a unit cell)".into());
    }
    info!(
        "Attempting indexing with {} method{}",
        methods
            .iter()
            .map(|m| method_name(*m))
            .collect::<Vec<_>>()
            .join(", "),
        if methods.len() > 1 { "s" } else { "" }
    );
    let per_method: Vec<stills::Params> = methods
        .iter()
        .map(|&m| stills::Params {
            method: m,
            ..sp.clone()
        })
        .collect();

    if let Some(t) = started {
        info!("index profile setup_s={:.6}", t.elapsed().as_secs_f64());
    }
    let t0 = std::time::Instant::now();
    // Groups of dense frames can dominate the cost. Dispatch those frames first
    // and let each worker pull one frame at a time, independent of image order.
    let mut order: Vec<_> = (0..frames.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(frames[i].obs.len()));
    let mut results: Vec<_> = pool.install(|| {
        order
            .into_iter()
            .par_bridge()
            .map(|i| {
                let f = &frames[i];
                // Try each method in order until one succeeds.
                let mut last = Err(String::new());
                for p in &per_method {
                    let result = if profile {
                        let mut work = stills::Profile::default();
                        let t = std::time::Instant::now();
                        let result = stills::index_still_profiled(&f.geom, &f.obs, p, Some(&mut work));
                        info!(
                            "index attempt frame={} spots={} method={} success={} total_s={:.6} basis_s={:.6} candidates_s={:.6} candidate_refine_s={:.6} joint_refine_s={:.6}",
                            f.expt, f.obs.len(), method_name(p.method), result.is_ok(),
                            t.elapsed().as_secs_f64(), work.basis_search.as_secs_f64(),
                            work.candidate_selection.as_secs_f64(), work.candidate_refinement.as_secs_f64(),
                            work.joint_refinement.as_secs_f64(),
                        );
                        result
                    } else {
                        stills::index_still(&f.geom, &f.obs, p)
                    };
                    match result {
                        Ok(r) => return (i, Ok((r, p.method))),
                        Err(e) => last = Err(format!("{}: {e}", method_name(p.method))),
                    }
                }
                (i, last)
            })
            .collect()
    });
    results.sort_unstable_by_key(|(i, _)| *i);
    let elapsed = t0.elapsed().as_secs_f64();

    // Output experiments: one per lattice, in image order.
    let mut out = ExperimentList {
        history: list.history.clone(),
        imagesets: list.imagesets.clone(),
        beams: list.beams.clone(),
        detectors: list.detectors.clone(),
        goniometers: list.goniometers.clone(),
        scans: list.scans.clone(),
        ..Default::default()
    };
    let mut columns = Columns::default();
    let mut n_images = 0;
    let mut by_method = vec![0usize; per_method.len()];
    let hall = sp.symmetry.as_ref().map(|s| s.hall_symbol());
    // `dials.ssx_index`'s per-image summary: images not indexed (or with fewer than
    // `min_spots` spots, which DIALS records with `n_strong` 0) get one entry with
    // `n_indexed` 0, indexed images one per lattice.
    let mut summary: Vec<Vec<serde_json::Value>> = (0..list.len())
        .map(|i| {
            vec![serde_json::json!({
                "Image": image_name(&list, i),
                "n_indexed": 0,
                "n_strong": 0,
            })]
        })
        .collect();
    let strong_flags = match table.get("flags") {
        Some(Column::SizeT(v)) => Some(v),
        _ => None,
    };
    for (f, (_, r)) in frames.iter().zip(&results) {
        let name = image_name(&list, f.expt);
        let n_strong = strong_flags.map_or(f.rows.len(), |fl| {
            f.rows
                .iter()
                .filter(|&&row| fl[row] & flags::STRONG != 0)
                .count()
        });
        summary[f.expt][0]["n_strong"] = n_strong.into();
        let r = match r {
            Ok((r, m)) => {
                if let Some(k) = methods.iter().position(|x| x == m) {
                    by_method[k] += 1;
                }
                r
            }
            Err(e) => {
                debug!("{name}: {e}");
                continue;
            }
        };
        n_images += 1;
        let first = out.len();
        summary[f.expt].clear();
        for (l, c) in r.lattices.iter().enumerate() {
            let mut e = list.experiments[f.expt].clone();
            e.identifier = dx2rs::identifier::new();
            e.crystal = Some(out.crystals.len());
            out.crystals.push(match (&hall, c.symmetric) {
                (Some(h), true) => c.to_json_with_hall(h),
                _ => c.to_json(),
            });
            out.experiments.push(e);
            let n = r.spots.iter().flatten().filter(|s| s.lattice == l).count();
            let [rx, ry, rz] = r.rmsds(&f.obs, l);
            summary[f.expt].push(serde_json::json!({
                "Image": name,
                "identifier": out.experiments[out.experiments.len() - 1].identifier,
                "n_indexed": n,
                "n_strong": n_strong,
                "RMSD_X": rx,
                "RMSD_Y": ry,
                "RMSD_dPsi": rz.to_degrees(),
            }));
            debug!(
                "{name} lattice {l}: {n}/{} indexed, RMSD {rx:.3} {ry:.3} px, {rz:.4} rad; cell {:.2?}",
                f.obs.len(),
                c.unit_cell()
            );
        }
        columns.add(table, f, r, first);
    }
    let n_spots = columns.id.len();
    if methods.len() > 1 {
        for (m, n) in methods.iter().zip(&by_method) {
            info!("{n} images indexed with {}", method_name(*m));
        }
    }
    info!(
        "{n_spots} spots indexed on {n_images} images ({:.2} s)",
        elapsed
    );
    report_cells(&out);

    if let Some(path) = &params.output.summary {
        let map: serde_json::Map<String, serde_json::Value> = summary
            .into_iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v.into()))
            .collect();
        let text = serde_json::to_string_pretty(&map).map_err(|e| e.to_string())?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{path}: {e}"))?;
        info!("Saved the per-image summary to {path}");
    }
    if let Some(path) = &params.output.experiments {
        dx2rs::serialize::write(&mut out, Path::new(path), "quicken.index", crate::VERSION)
            .map_err(|e| format!("{path}: {e}"))?;
        info!("Saved {} indexed experiments to {path}", out.len());
    }
    if let Some(path) = &params.output.reflections {
        if n_spots == 0 {
            warn!("No reflections indexed");
            return Ok(());
        }
        let mut t = columns.into_table(table)?;
        t.identifiers = out
            .experiments
            .iter()
            .enumerate()
            .map(|(i, e)| (i as u64, e.identifier.clone()))
            .collect();
        refl::write(Path::new(path), &[t]).map_err(|e| e.to_string())?;
        info!("Saved {n_spots} indexed reflections to {path}");
    }
    Ok(())
}

fn method_name(m: Method) -> &'static str {
    match m {
        Method::Fft1d => "fft1d",
        Method::RealSpaceGridSearch => "real_space_grid_search",
    }
}

/// The target symmetry from `indexing.known_symmetry`.
fn known_symmetry(
    p: &crate::params::index::KnownSymmetry,
) -> Result<Option<KnownSymmetry>, String> {
    let (cell, sg) = match (&p.unit_cell, &p.space_group) {
        (None, None) => return Ok(None),
        (c, Some(g)) => (c, g),
        (Some(_), None) => return Err("unit_cell needs space_group".into()),
    };
    let cell = cell.as_deref().map(UnitCell::parse).transpose()?;
    let sg = SpaceGroup::from_name(sg)?;
    let mut ks = KnownSymmetry::new(cell.map(|c| c.params), sg)?;
    ks.relative_length_tolerance = p.relative_length_tolerance;
    ks.absolute_angle_tolerance = p.absolute_angle_tolerance;
    ks.max_delta = p.max_delta;
    info!(
        "Target symmetry: {} ({}), unit cell {}",
        ks.space_group.xhm,
        ks.hall_symbol().trim(),
        ks.unit_cell
            .map_or("not given".into(), |c| format!("{c:?}"))
    );
    Ok(Some(ks))
}

/// `template-N`, as DIALS names images in its summary table (`N` the image number).
fn image_name(list: &ExperimentList, expt: usize) -> String {
    let e = &list.experiments[expt];
    let template = list
        .imageset(e)
        .map(|s| {
            Path::new(&s.template)
                .file_name()
                .map_or(s.template.clone(), |n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_default();
    let image = list.scan(e).map_or(expt as i64 + 1, |s| s.image_range[0]);
    format!("{template}-{image}")
}

/// The median cell of the indexed crystals (P1 Niggli, or the target setting).
fn report_cells(list: &ExperimentList) {
    let mut cells: Vec<[f64; 6]> = Vec::new();
    for c in &list.crystals {
        let v = |k: &str| -> Option<[f64; 3]> {
            let a = c.get(k)?.as_array()?;
            Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
        };
        if let (Some(a), Some(b), Some(cc)) =
            (v("real_space_a"), v("real_space_b"), v("real_space_c"))
        {
            cells.push(quicken_index::crystal::Crystal::new(a, b, cc).unit_cell());
        }
    }
    if cells.is_empty() {
        return;
    }
    let median = |k: usize| {
        let mut v: Vec<f64> = cells.iter().map(|c| c[k]).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    info!(
        "Median unit cell of {} crystals: {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
        cells.len(),
        median(0),
        median(1),
        median(2),
        median(3),
        median(4),
        median(5)
    );
}

/// The indexed reflection table, built row by row.
#[derive(Default)]
struct Columns {
    /// Input row of each output row.
    rows: Vec<usize>,
    id: Vec<i32>,
    miller_index: Vec<[i32; 3]>,
    xyzobs_mm: Vec<[f64; 3]>,
    xyzobs_mm_var: Vec<[f64; 3]>,
    xyzcal_mm: Vec<[f64; 3]>,
    xyzcal_px: Vec<[f64; 3]>,
    rlp: Vec<[f64; 3]>,
    s1: Vec<[f64; 3]>,
    delpsi: Vec<f64>,
}

impl Columns {
    fn add(&mut self, _input: &ReflectionTable, f: &Frame, r: &StillResult, first: usize) {
        for (k, s) in r.spots.iter().enumerate() {
            let Some(s) = s else { continue };
            let o = &f.obs[k];
            self.rows.push(f.rows[k]);
            self.id.push((first + s.lattice) as i32);
            self.miller_index.push(s.hkl);
            self.xyzobs_mm.push([o.mm[0], o.mm[1], 0.0]);
            self.xyzobs_mm_var.push([o.mm_var[0], o.mm_var[1], 0.0]);
            self.xyzcal_mm.push([s.pred.mm[0], s.pred.mm[1], 0.0]);
            self.xyzcal_px.push([s.px[0], s.px[1], 0.0]);
            self.rlp.push(o.rlp);
            self.s1.push(s.pred.s1);
            self.delpsi.push(s.pred.delpsi);
        }
    }

    fn into_table(self, input: &ReflectionTable) -> Result<ReflectionTable, String> {
        let n = self.rows.len();
        let mut t = ReflectionTable::new();
        // The input's columns, for the indexed rows (`id` and `flags` are replaced).
        for (name, c) in input.columns() {
            t.insert(name, c.select(&self.rows))?;
        }
        let old_flags = match input.get("flags") {
            Some(Column::SizeT(v)) => self.rows.iter().map(|&r| v[r]).collect(),
            _ => vec![flags::STRONG; n],
        };
        let set = flags::PREDICTED | flags::INDEXED | flags::USED_IN_REFINEMENT;
        t.insert(
            "flags",
            Column::SizeT(old_flags.into_iter().map(|f: u64| f | set).collect()),
        )?;
        t.insert("id", Column::Int(self.id))?;
        t.insert("imageset_id", Column::Int(vec![0; n]))?;
        t.insert("entering", Column::Bool(vec![false; n]))?;
        t.insert("miller_index", Column::MillerIndex(self.miller_index))?;
        let resid = |k: usize| -> Vec<f64> {
            self.xyzcal_mm
                .iter()
                .zip(&self.xyzobs_mm)
                .map(|(c, o)| c[k] - o[k])
                .collect()
        };
        let (xr, yr) = (resid(0), resid(1));
        t.insert(
            "x_resid2",
            Column::Double(xr.iter().map(|v| v * v).collect()),
        )?;
        t.insert(
            "y_resid2",
            Column::Double(yr.iter().map(|v| v * v).collect()),
        )?;
        t.insert("x_resid", Column::Double(xr))?;
        t.insert("y_resid", Column::Double(yr))?;
        t.insert(
            "delpsical2",
            Column::Double(self.delpsi.iter().map(|v| v * v).collect()),
        )?;
        t.insert("delpsical.rad", Column::Double(self.delpsi))?;
        t.insert("xyzobs.mm.value", Column::Vec3Double(self.xyzobs_mm))?;
        t.insert("xyzobs.mm.variance", Column::Vec3Double(self.xyzobs_mm_var))?;
        t.insert("xyzcal.mm", Column::Vec3Double(self.xyzcal_mm))?;
        t.insert("xyzcal.px", Column::Vec3Double(self.xyzcal_px))?;
        t.insert("rlp", Column::Vec3Double(self.rlp))?;
        t.insert("s1", Column::Vec3Double(self.s1))?;
        Ok(t)
    }
}
