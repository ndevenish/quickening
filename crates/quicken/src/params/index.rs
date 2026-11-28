//! `index` parameters (`dials.ssx_index`).

use phil_rs::Auto;
use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.ssx_index",
    text: include_str!("index.phil"),
    dials_paths: include_str!("dials_ssx_index.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub output: Output,
    pub method: Vec<String>,
    pub min_spots: usize,
    pub nproc: Option<Auto<usize>>,
    pub indexing: Indexing,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub experiments: Option<String>,
    pub reflections: Option<String>,
    pub log: Option<String>,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Indexing {
    pub max_cell: Option<Auto<f64>>,
    pub known_symmetry: KnownSymmetry,
    pub index_assignment: IndexAssignment,
    pub multiple_lattice_search: MultipleLatticeSearch,
    pub basis_vector_combinations: BasisVectorCombinations,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct KnownSymmetry {
    pub space_group: Option<String>,
    pub unit_cell: Option<String>,
    pub relative_length_tolerance: f64,
    pub absolute_angle_tolerance: f64,
    pub max_delta: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct IndexAssignment {
    pub simple: Simple,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Simple {
    pub hkl_tolerance: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct MultipleLatticeSearch {
    pub recycle_unindexed_reflections_cutoff: f64,
    pub minimum_angular_separation: f64,
    pub max_lattices: usize,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct BasisVectorCombinations {
    pub max_refine: Option<Auto<usize>>,
    pub xy_rmsd_threshold: Option<Auto<f64>>,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.output.reflections.as_deref(), Some("indexed.refl"));
        assert_eq!(p.min_spots, 10);
        assert_eq!(p.indexing.multiple_lattice_search.max_lattices, 1);
        assert!(matches!(p.indexing.max_cell, Some(Auto::Auto) | None));
        let r = MASTER
            .resolve(&[], &["max_lattices=3".into(), "max_cell=120".into()])
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.indexing.multiple_lattice_search.max_lattices, 3);
        assert_eq!(p.indexing.max_cell, Some(Auto::Value(120.0)));
        assert_eq!(p.method, ["fft1d", "real_space_grid_search"]);
        let r = MASTER
            .resolve(
                &[],
                &[
                    "unit_cell=96.4,96.4,96.4,90,90,90".into(),
                    "space_group=P213".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        let ks = &p.indexing.known_symmetry;
        assert_eq!(ks.space_group.as_deref(), Some("P213"));
        assert!(ks.unit_cell.as_deref().unwrap().starts_with("96.4"));
        let e = MASTER
            .resolve(&[], &["A_matrix=1,0,0,0,1,0,0,0,1".into()])
            .unwrap_err();
        assert!(e.0.contains("not supported by quicken"), "{e}");
    }
}
