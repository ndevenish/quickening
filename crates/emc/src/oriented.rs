//! Per-frame MAP orientations and handoff to still integration.

use std::collections::BTreeMap;

use dx2rs::ExperimentList;
use quicken_index::{assign::assign, crystal::Crystal, symmetry::SpaceGroup};
use quicken_reflection::table::{Column, ReflectionTable, flags};
use serde::Serialize;

use crate::{
    detector::index_geometry,
    quaternion::{Quat, angle, mat_mul, matrix, mul, transpose},
    reference::FrameFit,
    sampling::Sampling,
    store::FrameStore,
    symmetry::b_matrix,
};

#[derive(Clone, Debug, Serialize)]
pub struct FrameOrientation {
    pub image: u32,
    pub scale: f32,
    pub map_probability: Option<f32>,
    /// Lab-to-crystal quaternion.
    pub map_rotation: Option<Quat>,
    pub multi_crystal: bool,
}

pub fn orientations(
    store: &FrameStore,
    sampling: &Sampling,
    fits: &[FrameFit],
) -> Result<Vec<FrameOrientation>, String> {
    if fits.len() != store.frames.len() {
        return Err("orientation fits and frame count differ".into());
    }
    store
        .frames
        .iter()
        .zip(fits)
        .map(|(frame, fit)| {
            let mut best = None::<(Quat, f32)>;
            let mut distinct = Vec::new();
            for p in &fit.posterior {
                let &q = sampling
                    .quats
                    .get(p.orientation as usize)
                    .ok_or("posterior orientation out of range")?;
                if best.is_none_or(|(_, prob)| p.probability > prob) {
                    best = Some((q, p.probability));
                }
                if p.probability > 0.05
                    && !distinct.iter().any(|&old| {
                        sampling
                            .group
                            .iter()
                            .any(|&g| angle(q, mul(g, old)) <= 1e-7)
                    })
                {
                    distinct.push(q);
                }
            }
            Ok(FrameOrientation {
                image: frame.image,
                scale: fit.scale,
                map_probability: best.map(|(_, p)| p),
                map_rotation: best.map(|(q, _)| q),
                multi_crystal: distinct.len() > 1,
            })
        })
        .collect()
}

/// Attach the known cell to sharp, single-lattice MAP orientations. Preserve
/// the original experiment identifiers and geometry for still integration.
pub fn experiments(
    source: &ExperimentList,
    frames: &[FrameOrientation],
    cell: [f64; 6],
    group: &SpaceGroup,
    min_probability: f32,
) -> Result<ExperimentList, String> {
    if !(0. ..=1.).contains(&min_probability) {
        return Err("MAP sharpness must be a probability".into());
    }
    let b = b_matrix(cell)?;
    let [imageset] = source.imagesets.as_slice() else {
        return Err("MAP exports require one source imageset".into());
    };
    let mut by_image = BTreeMap::new();
    for e in &source.experiments {
        let scan = source
            .scan(e)
            .filter(|s| s.is_still())
            .ok_or("need the imported still experiments")?;
        let image = usize::try_from(
            scan.image_range[0]
                .checked_sub(1)
                .ok_or("invalid still image number")?,
        )
        .map_err(|_| "invalid still image number")?;
        if by_image.insert(image, e).is_some() {
            return Err(format!("more than one source experiment for frame {image}"));
        }
    }
    let mut out = source.clone();
    out.experiments.clear();
    out.crystals.clear();
    out.profiles.clear();
    out.scaling_models.clear();
    for f in frames.iter().filter(|f| {
        !f.multi_crystal && f.scale > 0. && f.map_probability.is_some_and(|p| p >= min_probability)
    }) {
        let q = f.map_rotation.ok_or("MAP probability without a rotation")?;
        let image = match &imageset.single_file_indices {
            Some(indices) => *indices
                .get(f.image as usize)
                .ok_or("MAP frame is outside the source imageset")?,
            None => f.image as usize,
        };
        let mut e = (*by_image
            .get(&image)
            .ok_or_else(|| format!("missing source experiment for frame {}", f.image))?)
        .clone();
        let a = mat_mul(&transpose(&matrix(q)), &b);
        let crystal = Crystal::from_a_matrix(&a).ok_or("singular MAP crystal")?;
        if e.identifier.is_empty() {
            e.identifier = dx2rs::identifier::new();
        }
        e.profile = None;
        e.scaling_model = None;
        e.crystal = Some(out.crystals.len());
        out.crystals.push(crystal.to_json_with_hall(&group.hall));
        out.experiments.push(e);
    }
    out.validate()?;
    Ok(out)
}

/// Assign indexed HKLs to the source's existing strong spots and preserve
/// their shoeboxes for `quicken integrate`. The orientation stays fixed.
pub fn assign_strong(
    source: &ExperimentList,
    oriented: &ExperimentList,
    strong: &ReflectionTable,
    group: &SpaceGroup,
    tolerance: f64,
) -> Result<ReflectionTable, String> {
    if !tolerance.is_finite() || tolerance <= 0. {
        return Err("invalid strong-spot HKL tolerance".into());
    }
    let (
        Some(Column::Int(ids)),
        Some(Column::SizeT(panels)),
        Some(Column::Vec3Double(xyz)),
        Some(Column::Shoebox(_)),
    ) = (
        strong.get("id"),
        strong.get("panel"),
        strong.get("xyzobs.px.value"),
        strong.get("shoebox"),
    )
    else {
        return Err("strong reflections require id, panel, pixel centroids and shoeboxes".into());
    };
    let source_ids: BTreeMap<_, _> = source
        .experiments
        .iter()
        .enumerate()
        .filter_map(|(i, e)| source.scan(e).map(|s| (s.image_range[0], i)))
        .collect();
    let mut rows_by_source = vec![Vec::new(); source.len()];
    for (row, &id) in ids.iter().enumerate() {
        if id < 0 {
            continue;
        }
        let exp = source
            .experiments
            .get(id as usize)
            .ok_or("strong spot experiment ID out of range")?;
        if strong
            .identifiers
            .get(&(id as u64))
            .is_some_and(|s| s != &exp.identifier)
        {
            return Err("strong reflections and source experiment identifiers differ".into());
        }
        rows_by_source[id as usize].push(row);
    }

    let mut selected = Vec::new();
    let mut out_ids = Vec::new();
    let mut hkls = Vec::new();
    let mut out = ReflectionTable::new();
    for (i, e) in oriented.experiments.iter().enumerate() {
        let scan = oriented.scan(e).ok_or("oriented experiment has no scan")?;
        let source_id = *source_ids
            .get(&scan.image_range[0])
            .ok_or("oriented frame missing from source")?;
        let c = &oriented.crystals[e.crystal.ok_or("oriented experiment has no crystal")?];
        let vector = |name: &str| {
            serde_json::from_value(c[name].clone()).map_err(|e| format!("invalid {name}: {e}"))
        };
        let crystal = Crystal::new(
            vector("real_space_a")?,
            vector("real_space_b")?,
            vector("real_space_c")?,
        );
        let rows = &rows_by_source[source_id];
        let det = oriented
            .detector(e)
            .ok_or("oriented experiment has no detector")?;
        let beam = oriented.beam(e).ok_or("oriented experiment has no beam")?;
        let geometry = index_geometry(det, beam)?;
        let rlps: Vec<_> = rows
            .iter()
            .map(|&row| {
                let panel = panels[row] as usize;
                if panel >= geometry.panels.len() {
                    return Err("strong spot panel out of range");
                }
                Ok(geometry
                    .observe(panel, [xyz[row][0], xyz[row][1]], [1.; 2])
                    .rlp)
            })
            .collect::<Result<_, _>>()?;
        out.identifiers.insert(i as u64, e.identifier.clone());
        for (&row, assignment) in rows.iter().zip(assign(&rlps, &[crystal], tolerance)) {
            if let Some((_, hkl)) = assignment.filter(|&(_, h)| !group.is_absent(h)) {
                selected.push(row);
                out_ids.push(i32::try_from(i).map_err(|_| "too many oriented experiments")?);
                hkls.push(hkl);
            }
        }
    }
    for (name, column) in strong.columns() {
        out.insert(name, column.select(&selected))?;
    }
    let indexed_flags = match out.get("flags") {
        Some(Column::SizeT(v)) => v
            .iter()
            .map(|f| f | flags::INDEXED | flags::STRONG)
            .collect(),
        _ => vec![flags::INDEXED | flags::STRONG; selected.len()],
    };
    out.insert("id", Column::Int(out_ids))?;
    out.insert("miller_index", Column::MillerIndex(hkls))?;
    out.insert("flags", Column::SizeT(indexed_flags))?;
    Ok(out)
}
