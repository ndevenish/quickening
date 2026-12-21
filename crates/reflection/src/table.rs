//! A columnar reflection table with DIALS' column types and the experiment identifier
//! map (PLAN §6.2).

use std::collections::BTreeMap;

/// One column. The variants are the flex types quicken writes; each maps to one HDF5
/// shape and dtype (docs/formats.md §2.1).
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    /// `flex.int`: `(N,)` int32.
    Int(Vec<i32>),
    /// `flex.size_t`: `(N,)` uint64.
    SizeT(Vec<u64>),
    /// `flex.double`: `(N,)` float64.
    Double(Vec<f64>),
    /// `flex.vec3_double`: `(N, 3)` float64.
    Vec3Double(Vec<[f64; 3]>),
    /// `flex.int6`: `(N, 6)` int32.
    Int6(Vec<[i32; 6]>),
    /// `flex.miller_index`: `(N, 3)` int32.
    MillerIndex(Vec<[i32; 3]>),
    /// `flex.bool`: `(N,)` h5py boolean (8-bit enum).
    Bool(Vec<bool>),
    /// `flex.shoebox`: a group of flat arrays (docs/formats.md §2.1).
    Shoebox(Vec<Shoebox>),
}

/// One shoebox: a panel, a bounding box `[x0, x1, y0, y1, z0, z1]` (upper bounds
/// exclusive), and per-pixel data, background and mask in `(z, y, x)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct Shoebox {
    pub panel: u64,
    pub bbox: [i32; 6],
    pub data: Vec<f32>,
    pub background: Vec<f32>,
    pub mask: Vec<u8>,
}

impl Shoebox {
    /// Pixels in the bounding box.
    pub fn size(&self) -> usize {
        let [x0, x1, y0, y1, z0, z1] = self.bbox;
        [(x0, x1), (y0, y1), (z0, z1)]
            .iter()
            .map(|(a, b)| (b - a).max(0) as usize)
            .product()
    }
}

/// `MaskCode`: the pixel is valid.
pub const MASK_VALID: u8 = 1;
/// `MaskCode`: the pixel is in the foreground.
pub const MASK_FOREGROUND: u8 = 4;

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Column::Int(v) => v.len(),
            Column::SizeT(v) => v.len(),
            Column::Double(v) => v.len(),
            Column::Vec3Double(v) => v.len(),
            Column::Int6(v) => v.len(),
            Column::MillerIndex(v) => v.len(),
            Column::Bool(v) => v.len(),
            Column::Shoebox(v) => v.len(),
        }
    }

    /// The rows `rows`, in that order.
    pub fn select(&self, rows: &[usize]) -> Column {
        fn pick<T: Clone>(v: &[T], rows: &[usize]) -> Vec<T> {
            rows.iter().map(|&r| v[r].clone()).collect()
        }
        match self {
            Column::Int(v) => Column::Int(pick(v, rows)),
            Column::SizeT(v) => Column::SizeT(pick(v, rows)),
            Column::Double(v) => Column::Double(pick(v, rows)),
            Column::Vec3Double(v) => Column::Vec3Double(pick(v, rows)),
            Column::Int6(v) => Column::Int6(pick(v, rows)),
            Column::MillerIndex(v) => Column::MillerIndex(pick(v, rows)),
            Column::Bool(v) => Column::Bool(pick(v, rows)),
            Column::Shoebox(v) => Column::Shoebox(pick(v, rows)),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The flex type name, for messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Column::Int(_) => "int",
            Column::SizeT(_) => "size_t",
            Column::Double(_) => "double",
            Column::Vec3Double(_) => "vec3_double",
            Column::Int6(_) => "int6",
            Column::MillerIndex(_) => "miller_index",
            Column::Bool(_) => "bool",
            Column::Shoebox(_) => "shoebox",
        }
    }
}

/// Reflection flags (`flex.reflection_table.flags`).
pub mod flags {
    pub const INTEGRATED_SUM: u64 = 1 << 8;
    pub const INTEGRATED_PRF: u64 = 1 << 9;
    pub const USER_EXCLUDED_IN_SCALING: u64 = 1 << 22;
    pub const OUTLIER_IN_SCALING: u64 = 1 << 23;
    pub const EXCLUDED_FOR_SCALING: u64 = 1 << 24;
    pub const SCALED: u64 = 1 << 26;
    pub const NOT_SUITABLE_FOR_REFINEMENT: u64 = 1 << 27;
    /// `strong`: found by spotfinding.
    pub const STRONG: u64 = 1 << 5;
    /// `predicted`.
    pub const PREDICTED: u64 = 1 << 0;
    /// `indexed`.
    pub const INDEXED: u64 = 1 << 2;
    /// `used_in_refinement`.
    pub const USED_IN_REFINEMENT: u64 = 1 << 3;
}

/// A reflection table: named columns of equal length, and the map from experiment id
/// (the `id` column's values) to experiment identifier. Columns iterate in name order,
/// as in DIALS' `std::map`-backed table.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReflectionTable {
    columns: BTreeMap<String, Column>,
    /// Experiment id → identifier (`experiment_identifiers()`).
    pub identifiers: BTreeMap<u64, String>,
}

impl ReflectionTable {
    pub fn new() -> ReflectionTable {
        ReflectionTable::default()
    }

    /// Number of rows (0 for a table without columns).
    pub fn nrows(&self) -> usize {
        self.columns.values().next().map_or(0, Column::len)
    }

    /// Add or replace a column. Errors if its length differs from the table's.
    pub fn insert(&mut self, name: impl Into<String>, column: Column) -> Result<(), String> {
        let name = name.into();
        let others = self.columns.iter().find(|(k, _)| **k != name);
        if let Some((k, c)) = others
            && c.len() != column.len()
        {
            return Err(format!(
                "column {name} has {} rows but {k} has {}",
                column.len(),
                c.len()
            ));
        }
        self.columns.insert(name, column);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Column> {
        self.columns.get(name)
    }

    pub fn remove(&mut self, name: &str) -> Option<Column> {
        self.columns.remove(name)
    }

    /// The columns in name order.
    pub fn columns(&self) -> impl Iterator<Item = (&str, &Column)> {
        self.columns.iter().map(|(k, v)| (k.as_str(), v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_must_have_equal_lengths() {
        let mut t = ReflectionTable::new();
        t.insert("id", Column::Int(vec![0, 0])).unwrap();
        assert!(t.insert("panel", Column::SizeT(vec![0])).is_err());
        t.insert("panel", Column::SizeT(vec![0, 0])).unwrap();
        // Replacing a column may change nothing else.
        t.insert("id", Column::Int(vec![1, 1])).unwrap();
        assert_eq!(t.nrows(), 2);
        let names: Vec<_> = t.columns().map(|(k, _)| k).collect();
        assert_eq!(names, ["id", "panel"]);
    }
}
