//! The merge's MTZ symmetry: `quicken-index`'s CCP4 description of a space group, as
//! the MTZ writer (`quicken_reflection::mtz`) takes it.

use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::mtz::MtzSymmetry;

/// The `SYMINF` and `SYMM` contents for a space group given by its Hall symbol (as a
/// `.expt` holds it): gemmi's description of the first table setting with the same
/// operations, which is what DIALS' merged MTZ carries.
pub fn mtz_symmetry(hall: &str) -> Result<MtzSymmetry, String> {
    let group = SpaceGroup::from_name(&format!("hall:{hall}"))?;
    let c = group
        .ccp4_symmetry()
        .ok_or_else(|| format!("space group '{hall}' has no CCP4 setting for an MTZ file"))?;
    Ok(MtzSymmetry {
        number: c.number,
        lattice_type: c.lattice_type,
        hm: c.hm,
        point_group: c.point_group,
        n_primitive: c.n_primitive,
        symops: c.ops.iter().map(|o| o.triplet()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cctbx_hall_symbols() {
        let s = mtz_symmetry(" P 2ac 2ab").unwrap();
        assert_eq!(
            (s.number, s.hm.as_str(), s.point_group.as_str()),
            (19, "P 21 21 21", "222")
        );
        assert_eq!(s.symops[1], "-x+1/2,-y,z+1/2");
        let c = mtz_symmetry("-P 2 2").unwrap();
        assert_eq!(
            (c.number, c.hm.as_str(), c.symops.len()),
            (47, "P m m m", 8)
        );
        assert!(mtz_symmetry("Q").is_err());
    }
}
