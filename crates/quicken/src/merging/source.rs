//! The observation stream: blocks of observations that have passed the
//! filter, from any [`Source`]. The merge reads nothing else.
//!
//! Two sources: a scaled `.refl` ([`ScaledSource`], filtered as
//! `dials.merge` filters it) and the minimal `group_*` table xia2's `_merge`
//! writes ([`GroupSource`], already filtered).

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quicken_reflection::refl::TableReader;
use quicken_reflection::{Column, flags};

use super::state::{Counts, Selection};

/// `bad_for_scaling`: excluded by the user, excluded by the scaler, or a
/// scaling outlier.
const BAD_FOR_SCALING: u64 =
    flags::USER_EXCLUDED_IN_SCALING | flags::OUTLIER_IN_SCALING | flags::EXCLUDED_FOR_SCALING;

/// Partials below this partiality are candidates for combining (DIALS'
/// `sum_partial_reflections`).
const FULL_PARTIALITY: f64 = 0.99;

/// One observation that passed the filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    pub hkl: [i32; 3],
    /// The scaled intensity, I / inverse scale.
    pub intensity: f64,
    /// Its standard deviation.
    pub sigma: f64,
    /// The half dataset (0 or 1): the crystal's with `merging.split=crystal`;
    /// with the balanced split, where the block placed it until the block is
    /// absorbed, then the half (`accumulate`).
    pub half: u8,
}

/// Where an observation came from, kept only on request (checkpoints).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Origin {
    /// The row of the source's table. For combined partials, the first row.
    pub row: u64,
    /// The (combined) partiality; 1 where the table has none.
    pub partiality: f64,
}

/// One block of a source.
#[derive(Debug, Clone, Default)]
pub struct Block {
    pub observations: Vec<Observation>,
    /// One per observation when origins were asked for, else empty.
    pub origins: Vec<Origin>,
    pub counts: Counts,
    /// The first and last crystal number of the block, where the source needs
    /// its crystals' rows to be contiguous: [`Source::read`]'s caller checks
    /// that these increase from block to block.
    pub crystals: Option<(i32, i32)>,
}

/// A re-readable sequence of blocks of filtered observations. Block
/// boundaries are fixed when the source is opened, so they do not depend on
/// who reads which block, or when.
pub trait Source: Send + Sync + std::fmt::Debug {
    /// A name for messages (the file path).
    fn name(&self) -> &str;
    /// The number of blocks.
    fn blocks(&self) -> usize;
    /// Read and filter block `block`, with each observation's origin if
    /// `origins` is set.
    fn read(&self, block: usize, origins: bool) -> Result<Block, String>;
    /// Release what reading holds (an open file). Called once every block
    /// has been read; a later read takes it up again.
    fn close(&self) {}
}

/// A table that is open only while it is being read: HDF5 keeps megabytes
/// per open file, and a merge may have hundreds of inputs.
#[derive(Debug)]
struct Table {
    path: PathBuf,
    columns: &'static [&'static str],
    open: Mutex<Option<Arc<TableReader>>>,
}

impl Table {
    fn new(path: &Path, columns: &'static [&'static str]) -> Self {
        Self {
            path: path.to_owned(),
            columns,
            open: Mutex::new(None),
        }
    }

    /// The reader, opened if it is not.
    fn reader(&self) -> Result<Arc<TableReader>, String> {
        let mut open = self.open.lock().expect("table lock");
        if let Some(reader) = &*open {
            return Ok(reader.clone());
        }
        let columns = self.columns;
        let reader = Arc::new(
            TableReader::open(&self.path, |c| columns.contains(&c)).map_err(|e| e.to_string())?,
        );
        *open = Some(reader.clone());
        Ok(reader)
    }

    fn close(&self) {
        *self.open.lock().expect("table lock") = None;
    }
}

/// The half dataset of a crystal: a fixed hash of its identifier, so every
/// observation of a crystal is in the same half, whatever the input order.
/// `seed` (`merging.split_seed`, 0 by default) picks another fixed split.
pub fn half_of_identifier(identifier: &str, seed: u64) -> u8 {
    // FNV-1a, then a finaliser: FNV's low bit alone is the parity of the bytes.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in identifier.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (mix(h ^ salt(seed)) & 1) as u8
}

/// The half dataset of row `row` of input `file`, for tables without crystal
/// identifiers.
pub fn half_of_row(file: usize, row: u64, seed: u64) -> u8 {
    (mix(mix(file as u64 ^ 0x9E37_79B9_7F4A_7C15 ^ salt(seed)).wrapping_add(row)) & 1) as u8
}

/// What a split seed adds to the hash: nothing for seed 0.
fn salt(seed: u64) -> u64 {
    if seed == 0 {
        0
    } else {
        mix(seed.wrapping_mul(0xD6E8_FEB8_6659_FD93))
    }
}

/// The splitmix64 finaliser.
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The sum of `values` as Python's `sum()` gives it (3.12 on: Neumaier's
/// compensated sum after the first value), for combined partialities.
fn python_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut values = values.into_iter();
    let Some(mut total) = values.next() else {
        return 0.0;
    };
    let mut c = 0.0;
    for x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            c += (total - t) + x;
        } else {
            c += (x - t) + total;
        }
        total = t;
    }
    if c != 0.0 && c.is_finite() {
        total + c
    } else {
        total
    }
}

macro_rules! column {
    ($reader:expr, $name:expr, $rows:expr, $kind:ident) => {
        match $reader.read($name, $rows).map_err(|e| e.to_string())? {
            Column::$kind(values) => values,
            other => {
                return Err(format!(
                    "{}: column {} is {}, expected {}",
                    $reader.path(),
                    $name,
                    other.type_name(),
                    stringify!($kind)
                ))
            }
        }
    };
}

/// Not `x > 0`: zero, negative or NaN.
fn not_positive(x: f64) -> bool {
    x.is_nan() || x <= 0.0
}

/// One row of a scaled table between the row filters and the partiality cut.
struct Row {
    row: usize,
    id: i32,
    hkl: [i32; 3],
    intensity: f64,
    variance: f64,
    partiality: f64,
    partial_id: u64,
    /// Summed into another row.
    absorbed: bool,
}

/// A scaled `.refl` (`dials.scale` or `quicken scale` output), filtered as
/// `dials.merge` does: DIALS' `filter_reflection_table` with
/// `intensity_choice=scale`, without its d limits (those select reflections
/// afterwards, [`super::state::State::merged`]). In DIALS' order:
///
/// 1. drop rows not assigned to an experiment (`id < 0`);
/// 2. drop rows with any `bad_for_scaling` flag, then with inverse scale ≤ 0;
/// 3. drop rows with `intensity.scale.variance` ≤ 0;
/// 4. drop rows whose partiality is not > 0, then divide the intensity by the
///    inverse scale and the variance by its square;
/// 5. with `combine_partials`, within each crystal sum the rows with
///    partiality < 0.99 that share a `partial_id` into the first of them:
///    the inverse-variance weighted mean, variance 1/Σw, partialities added;
/// 6. drop rows with partiality below the threshold.
///
/// Steps 4 to 6 need the `partiality` column, and step 5 `partial_id`.
#[derive(Debug)]
pub struct ScaledSource {
    name: String,
    table: Table,
    selection: Selection,
    /// Block `k` is rows `bounds[k]..bounds[k + 1]`.
    bounds: Vec<usize>,
    /// The half dataset of each crystal number.
    halves: HashMap<i32, u8>,
    /// The rows left to other wavelength groups.
    skip: Skip,
    has_partiality: bool,
    /// Whether step 5 applies.
    combine: bool,
}

/// The crystals of one wavelength group, for [`ScaledSource::open`].
#[derive(Debug, Clone, Copy)]
pub struct Wave<'a> {
    /// The identifiers of the group's crystals.
    pub identifiers: &'a HashSet<String>,
    /// Whether this group counts the rows with no experiment (`id` < 0), so
    /// that each is counted once over the groups.
    pub unassigned: bool,
}

/// The rows of a table that belong to another wavelength group. They are
/// dropped before any counting. A row whose `id` has no identifier belongs to
/// none, and fails as it does without groups.
#[derive(Debug, Default)]
struct Skip {
    crystals: HashSet<i32>,
    unassigned: bool,
}

impl Skip {
    fn skips(&self, id: i32) -> bool {
        if id < 0 {
            self.unassigned
        } else {
            self.crystals.contains(&id)
        }
    }
}

/// The columns [`ScaledSource`] reads.
pub const SCALED_COLUMNS: &[&str] = &[
    "id",
    "flags",
    "miller_index",
    "intensity.scale.value",
    "intensity.scale.variance",
    "inverse_scale_factor",
    "partiality",
    "partial_id",
];

/// The columns [`GroupSource`] reads.
pub const GROUP_COLUMNS: &[&str] = &["miller_index", "intensity", "sigma"];

/// The rows to search at a time for the end of a crystal.
const BOUNDARY_SEARCH_ROWS: usize = 4096;

impl ScaledSource {
    /// Open `path`, whose crystals must be among `identifiers` (those of the
    /// paired `.expt`). `block_rows` is the nominal block length.
    ///
    /// `wave`, when given, leaves out the rows of the other wavelength
    /// groups' crystals, so the counts describe the wave, not the file.
    ///
    /// Blocks are fixed row ranges. When partials are combined each block is
    /// extended to the end of its last crystal, so a block holds all the rows
    /// of each of its crystals; a crystal's rows must then be contiguous.
    pub fn open(
        path: &Path,
        identifiers: &[String],
        selection: Selection,
        block_rows: usize,
        wave: Option<Wave<'_>>,
    ) -> Result<Self, String> {
        let name = path.display().to_string();
        let table = Table::new(path, SCALED_COLUMNS);
        let reader = table.reader()?;
        for required in &SCALED_COLUMNS[..6] {
            if !reader.has(required) {
                return Err(format!(
                    "{name}: no {required} column; quicken merge needs scaled reflections"
                ));
            }
        }
        let known: std::collections::HashSet<&str> =
            identifiers.iter().map(String::as_str).collect();
        let mut halves = HashMap::with_capacity(reader.identifiers.len());
        let mut skip = Skip {
            crystals: HashSet::new(),
            unassigned: wave.is_some_and(|w| !w.unassigned),
        };
        for (&id, identifier) in &reader.identifiers {
            if !known.contains(identifier.as_str()) {
                return Err(format!(
                    "{name}: crystal {identifier:?} is not in the experiment list"
                ));
            }
            let id = i32::try_from(id)
                .map_err(|_| format!("{name}: experiment id {id} is out of range"))?;
            halves.insert(id, half_of_identifier(identifier, selection.split_seed));
            if wave.is_some_and(|w| !w.identifiers.contains(identifier)) {
                skip.crystals.insert(id);
            }
        }
        let has_partiality = reader.has("partiality");
        let combine = selection.combine_partials && has_partiality && reader.has("partial_id");
        let bounds = block_bounds(&reader, block_rows.max(1), combine)?;
        drop(reader);
        table.close();
        Ok(Self {
            name,
            table,
            selection,
            bounds,
            halves,
            skip,
            has_partiality,
            combine,
        })
    }
}

/// The block boundaries of a table of `reader.nrows()` rows: multiples of
/// `block_rows`, each moved forward to the next change of `id` when
/// `whole_crystals` is set.
fn block_bounds(
    reader: &TableReader,
    block_rows: usize,
    whole_crystals: bool,
) -> Result<Vec<usize>, String> {
    let nrows = reader.nrows();
    let blocks = nrows.div_ceil(block_rows);
    let mut bounds = Vec::with_capacity(blocks + 1);
    bounds.push(0);
    for k in 1..blocks {
        let nominal = k * block_rows;
        let previous = *bounds.last().expect("not empty");
        if !whole_crystals || nominal <= previous {
            bounds.push(nominal.max(previous));
            continue;
        }
        // The first row at or after `nominal` whose id differs from the row
        // before it.
        let mut bound = nrows;
        let mut start = nominal - 1;
        'search: while start + 1 < nrows {
            let end = (start + 1 + BOUNDARY_SEARCH_ROWS).min(nrows);
            let ids = column!(reader, "id", start..end, Int);
            for (i, pair) in ids.windows(2).enumerate() {
                if pair[0] != pair[1] {
                    bound = start + i + 1;
                    break 'search;
                }
            }
            start = end - 1;
        }
        bounds.push(bound);
    }
    if blocks > 0 {
        bounds.push(nrows);
    }
    Ok(bounds)
}

impl Source for ScaledSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn blocks(&self) -> usize {
        self.bounds.len().saturating_sub(1)
    }

    fn read(&self, block: usize, origins: bool) -> Result<Block, String> {
        let range: Range<usize> = self.bounds[block]..self.bounds[block + 1];
        let mut out = Block::default();
        if range.is_empty() {
            return Ok(out);
        }
        let reader = &*self.table.reader()?;
        let id = column!(reader, "id", range.clone(), Int);
        let row_flags = column!(reader, "flags", range.clone(), SizeT);
        let hkl = column!(reader, "miller_index", range.clone(), MillerIndex);
        let value = column!(reader, "intensity.scale.value", range.clone(), Double);
        let variance = column!(reader, "intensity.scale.variance", range.clone(), Double);
        let scale = column!(reader, "inverse_scale_factor", range.clone(), Double);
        let partiality = if self.has_partiality {
            Some(column!(reader, "partiality", range.clone(), Double))
        } else {
            None
        };
        let partial_id = if self.combine {
            Some(column!(reader, "partial_id", range.clone(), SizeT))
        } else {
            None
        };
        let rows = filter_rows(
            range.start,
            &Columns {
                id: &id,
                flags: &row_flags,
                hkl: &hkl,
                value: &value,
                variance: &variance,
                scale: &scale,
                partiality: partiality.as_deref(),
                partial_id: partial_id.as_deref(),
            },
            self.selection.partiality_threshold,
            &self.skip,
            &mut out.counts,
        )
        .map_err(|e| format!("{}: {e}", self.name))?;
        if self.combine {
            out.crystals = rows.first().zip(rows.last()).map(|(a, b)| (a.id, b.id));
        }
        out.observations.reserve(rows.len());
        if origins {
            out.origins.reserve(rows.len());
        }
        // A crystal's rows are usually contiguous: look its half up once.
        let mut current = (i32::MIN, 0u8);
        for row in &rows {
            if row.id != current.0 {
                let half = *self.halves.get(&row.id).ok_or_else(|| {
                    format!(
                        "{}: row {} has id {} with no experiment identifier",
                        self.name, row.row, row.id
                    )
                })?;
                current = (row.id, half);
            }
            out.observations.push(Observation {
                hkl: row.hkl,
                intensity: row.intensity,
                sigma: row.variance.sqrt(),
                half: current.1,
            });
            if origins {
                out.origins.push(Origin {
                    row: row.row as u64,
                    partiality: row.partiality,
                });
            }
        }
        out.counts.observations = rows.len() as u64;
        Ok(out)
    }

    fn close(&self) {
        self.table.close();
    }
}

/// The columns of one block of a scaled table.
struct Columns<'a> {
    id: &'a [i32],
    flags: &'a [u64],
    hkl: &'a [[i32; 3]],
    value: &'a [f64],
    variance: &'a [f64],
    scale: &'a [f64],
    partiality: Option<&'a [f64]>,
    /// Present when partials are to be combined.
    partial_id: Option<&'a [u64]>,
}

/// [`ScaledSource`]'s filter on one block whose first row is `first_row`.
/// The comparisons are written as DIALS writes them, so NaNs fall the same
/// way.
fn filter_rows(
    first_row: usize,
    c: &Columns<'_>,
    partiality_threshold: f64,
    skip: &Skip,
    counts: &mut Counts,
) -> Result<Vec<Row>, String> {
    let n = c.id.len();
    let mut kept = 0u64;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        if skip.skips(c.id[i]) {
            continue;
        }
        kept += 1;
        if c.id[i] < 0 {
            counts.unassigned += 1;
        } else if c.flags[i] & BAD_FOR_SCALING != 0 {
            counts.bad_for_scaling += 1;
        } else if c.scale[i] <= 0.0 {
            counts.nonpositive_scale += 1;
        } else if c.variance[i] <= 0.0 {
            counts.nonpositive_variance += 1;
        } else if c.partiality.is_some_and(|p| not_positive(p[i])) {
            counts.zero_partiality += 1;
        } else {
            let scale = c.scale[i];
            rows.push(Row {
                row: first_row + i,
                id: c.id[i],
                hkl: c.hkl[i],
                intensity: c.value[i] / scale,
                variance: c.variance[i] / (scale * scale),
                partiality: c.partiality.map_or(1.0, |p| p[i]),
                partial_id: c.partial_id.map_or(0, |p| p[i]),
                absorbed: false,
            });
        }
    }
    if c.partial_id.is_some() {
        combine_partials(&mut rows)?;
        let before = rows.len();
        rows.retain(|r| !r.absorbed);
        counts.combined_partials += (before - rows.len()) as u64;
    }
    if c.partiality.is_some() {
        let before = rows.len();
        // DIALS deletes `partiality < threshold`: a NaN stays.
        rows.retain(|r| r.partiality >= partiality_threshold || r.partiality.is_nan());
        counts.below_partiality += (before - rows.len()) as u64;
    }
    counts.rows += kept;
    Ok(rows)
}

/// DIALS' `sum_partial_reflections` on scaled intensities, one crystal at a
/// time: rows with partiality < 0.99 that share a `partial_id` become the
/// first of them, with the inverse-variance weighted mean, variance 1/Σw and
/// the summed partiality. The others are marked absorbed.
fn combine_partials(rows: &mut [Row]) -> Result<(), String> {
    let mut groups: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut start = 0;
    while start < rows.len() {
        let id = rows[start].id;
        let len = rows[start..].iter().take_while(|r| r.id == id).count();
        if rows[start + len..].first().is_some_and(|next| next.id < id) {
            return Err(format!(
                "row {}: the rows of a crystal are not together (id {} follows {id}); \
                 combine_partials needs them contiguous and in id order",
                rows[start + len].row,
                rows[start + len].id
            ));
        }
        groups.clear();
        for (i, row) in rows[start..start + len].iter().enumerate() {
            if row.partiality < FULL_PARTIALITY {
                groups.entry(row.partial_id).or_default().push(start + i);
            }
        }
        for parts in groups.values().filter(|parts| parts.len() > 1) {
            let first = parts[0];
            let mut value = rows[first].intensity / rows[first].variance;
            let mut weight = 1.0 / rows[first].variance;
            for &i in &parts[1..] {
                value += rows[i].intensity / rows[i].variance;
                weight += 1.0 / rows[i].variance;
                rows[i].absorbed = true;
            }
            rows[first].intensity = value / weight;
            rows[first].variance = 1.0 / weight;
            rows[first].partiality = python_sum(parts.iter().map(|&i| rows[i].partiality));
        }
        start += len;
    }
    Ok(())
}

/// A `group_*` table as xia2's `save_scaled_array_for_merge` writes it:
/// `miller_index`, `intensity` and `sigma` of rows that xia2 has already
/// filtered and scaled (`flags` and `d` are not read). Every row is an
/// observation, except a σ that is not > 0, which cannot be weighted.
///
/// The table has no crystal identifiers: the half split is by a hash of the
/// input's ordinal and the row.
#[derive(Debug)]
pub struct GroupSource {
    name: String,
    table: Table,
    nrows: usize,
    /// The input's ordinal among the merge's inputs.
    file: usize,
    block_rows: usize,
    split_seed: u64,
}

impl GroupSource {
    /// Whether `path` is a group table: it has `intensity` and `sigma`, and
    /// no `intensity.scale.value`.
    pub fn matches(path: &Path) -> Result<bool, String> {
        let reader = TableReader::open(path, |c| {
            matches!(c, "intensity" | "sigma" | "intensity.scale.value")
        })
        .map_err(|e| e.to_string())?;
        Ok(reader.has("intensity") && reader.has("sigma") && !reader.has("intensity.scale.value"))
    }

    pub fn open(
        path: &Path,
        file: usize,
        block_rows: usize,
        split_seed: u64,
    ) -> Result<Self, String> {
        let name = path.display().to_string();
        let table = Table::new(path, GROUP_COLUMNS);
        let reader = table.reader()?;
        for required in GROUP_COLUMNS {
            if !reader.has(required) {
                return Err(format!("{name}: no {required} column"));
            }
        }
        let nrows = reader.nrows();
        drop(reader);
        table.close();
        Ok(Self {
            name,
            table,
            nrows,
            file,
            block_rows: block_rows.max(1),
            split_seed,
        })
    }
}

impl Source for GroupSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn blocks(&self) -> usize {
        self.nrows.div_ceil(self.block_rows)
    }

    fn close(&self) {
        self.table.close();
    }

    fn read(&self, block: usize, origins: bool) -> Result<Block, String> {
        let start = block * self.block_rows;
        let range = start..(start + self.block_rows).min(self.nrows);
        let reader = &*self.table.reader()?;
        let hkl = column!(reader, "miller_index", range.clone(), MillerIndex);
        let intensity = column!(reader, "intensity", range.clone(), Double);
        let sigma = column!(reader, "sigma", range.clone(), Double);
        let mut out = Block::default();
        out.counts.rows = range.len() as u64;
        out.observations.reserve(range.len());
        for i in 0..range.len() {
            if not_positive(sigma[i]) {
                out.counts.nonpositive_variance += 1;
                continue;
            }
            let row = (start + i) as u64;
            out.observations.push(Observation {
                hkl: hkl[i],
                intensity: intensity[i],
                sigma: sigma[i],
                half: half_of_row(self.file, row, self.split_seed),
            });
            if origins {
                out.origins.push(Origin {
                    row,
                    partiality: 1.0,
                });
            }
        }
        out.counts.observations = out.observations.len() as u64;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK: u64 = flags::SCALED | flags::INTEGRATED_SUM;

    /// A block of `n` good rows of crystal 0 to edit.
    struct Fixture {
        id: Vec<i32>,
        flags: Vec<u64>,
        hkl: Vec<[i32; 3]>,
        value: Vec<f64>,
        variance: Vec<f64>,
        scale: Vec<f64>,
        partiality: Vec<f64>,
        partial_id: Vec<u64>,
    }

    impl Fixture {
        fn new(n: usize) -> Self {
            Self {
                id: vec![0; n],
                flags: vec![OK; n],
                hkl: (0..n as i32).map(|i| [i, 1, 2]).collect(),
                value: (0..n).map(|i| 100.0 + i as f64).collect(),
                variance: vec![4.0; n],
                scale: vec![2.0; n],
                partiality: vec![1.0; n],
                partial_id: (0..n as u64).collect(),
            }
        }

        fn filter(&self, combine: bool, partiality: bool, threshold: f64) -> (Vec<Row>, Counts) {
            let mut counts = Counts::default();
            let rows = filter_rows(
                1000,
                &Columns {
                    id: &self.id,
                    flags: &self.flags,
                    hkl: &self.hkl,
                    value: &self.value,
                    variance: &self.variance,
                    scale: &self.scale,
                    partiality: partiality.then_some(&self.partiality[..]),
                    partial_id: combine.then_some(&self.partial_id[..]),
                },
                threshold,
                &Skip::default(),
                &mut counts,
            )
            .unwrap();
            (rows, counts)
        }
    }

    #[test]
    fn row_filters_in_dials_order() {
        let mut f = Fixture::new(9);
        f.id[1] = -1;
        f.flags[2] = OK | flags::OUTLIER_IN_SCALING;
        f.flags[3] = OK | flags::EXCLUDED_FOR_SCALING;
        f.scale[4] = 0.0;
        f.variance[5] = 0.0;
        f.partiality[6] = 0.0;
        f.partiality[7] = 0.3;
        // Counted once, by the first filter that drops it.
        f.id[8] = -1;
        f.scale[8] = -1.0;
        let (rows, counts) = f.filter(false, true, 0.4);
        assert_eq!(rows.iter().map(|r| r.row).collect::<Vec<_>>(), [1000]);
        assert_eq!(rows[0].intensity, 50.0);
        assert_eq!(rows[0].variance, 1.0);
        assert_eq!(
            counts,
            Counts {
                rows: 9,
                unassigned: 2,
                bad_for_scaling: 2,
                nonpositive_scale: 1,
                nonpositive_variance: 1,
                zero_partiality: 1,
                combined_partials: 0,
                below_partiality: 1,
                observations: 0,
            }
        );
        // Without a partiality column nothing is cut on it.
        let (rows, counts) = f.filter(false, false, 0.4);
        assert_eq!(rows.len(), 3);
        assert_eq!(counts.zero_partiality + counts.below_partiality, 0);
        // The threshold itself passes.
        f.partiality[7] = 0.4;
        assert_eq!(f.filter(false, true, 0.4).0.len(), 2);
    }

    #[test]
    fn partials_combine_within_a_crystal() {
        let mut f = Fixture::new(7);
        f.scale = vec![1.0; 7];
        // Rows 0, 2 and 5 are parts of one reflection of crystal 0.
        for i in [0, 2, 5] {
            f.partial_id[i] = 77;
            f.hkl[i] = [3, 4, 5];
        }
        f.partiality[0] = 0.2;
        f.partiality[2] = 0.15;
        f.partiality[5] = 0.1;
        f.value[0] = 10.0;
        f.value[2] = 30.0;
        f.value[5] = 50.0;
        f.variance[0] = 1.0;
        f.variance[2] = 2.0;
        f.variance[5] = 4.0;
        // Row 3 shares the id but is full: not combined.
        f.partial_id[3] = 77;
        // Row 6 shares the id in another crystal: not combined.
        f.id[6] = 1;
        f.partial_id[6] = 77;
        f.partiality[6] = 0.5;
        let (rows, counts) = f.filter(true, true, 0.4);
        assert_eq!(counts.combined_partials, 2);
        assert_eq!(
            rows.iter().map(|r| r.row).collect::<Vec<_>>(),
            [1000, 1001, 1003, 1004, 1006]
        );
        let weight = 1.0 + 0.5 + 0.25;
        assert_eq!(rows[0].intensity, (10.0 + 15.0 + 12.5) / weight);
        assert_eq!(rows[0].variance, 1.0 / weight);
        // 0.45 passes a 0.4 threshold only once summed.
        assert_eq!(rows[0].partiality, python_sum([0.2, 0.15, 0.1]));
        assert_eq!(counts.below_partiality, 0);
        // Without combining, each part is cut.
        let (rows, counts) = f.filter(false, true, 0.4);
        assert_eq!(counts.below_partiality, 3);
        assert_eq!(rows.len(), 4);
        // Crystals out of order are refused.
        f.id[0] = 2;
        let mut counts = Counts::default();
        let unordered = filter_rows(
            0,
            &Columns {
                id: &f.id,
                flags: &f.flags,
                hkl: &f.hkl,
                value: &f.value,
                variance: &f.variance,
                scale: &f.scale,
                partiality: Some(&f.partiality),
                partial_id: Some(&f.partial_id),
            },
            0.4,
            &Skip::default(),
            &mut counts,
        );
        assert!(unordered.is_err_and(|e| e.contains("not together")));
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("quicken-merge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// Five crystals of 7, 1, 12, 3 and 9 rows (starting at rows 0, 7, 8, 20
    /// and 23), with one reflection of crystal 2 in two parts, rows 9 and 15.
    fn scaled_file(name: &str) -> (std::path::PathBuf, Vec<String>) {
        use quicken_reflection::ReflectionTable;
        let lengths = [7usize, 1, 12, 3, 9];
        let id: Vec<i32> = lengths
            .iter()
            .enumerate()
            .flat_map(|(c, &n)| std::iter::repeat_n(c as i32, n))
            .collect();
        let n = id.len();
        let mut f = Fixture::new(n);
        f.id = id;
        f.hkl = (0..n as i32)
            .map(|i| [i % 5 - 2, i % 3, 1 + i % 4])
            .collect();
        for i in [9, 15] {
            f.partial_id[i] = 500;
            f.partiality[i] = 0.3;
            f.hkl[i] = [1, 1, 1];
        }
        f.flags[4] = OK | flags::OUTLIER_IN_SCALING;
        let mut t = ReflectionTable::new();
        t.insert("id", Column::Int(f.id)).unwrap();
        t.insert("flags", Column::SizeT(f.flags)).unwrap();
        t.insert("miller_index", Column::MillerIndex(f.hkl))
            .unwrap();
        t.insert("intensity.scale.value", Column::Double(f.value))
            .unwrap();
        t.insert("intensity.scale.variance", Column::Double(f.variance))
            .unwrap();
        t.insert("inverse_scale_factor", Column::Double(f.scale))
            .unwrap();
        t.insert("partiality", Column::Double(f.partiality))
            .unwrap();
        t.insert("partial_id", Column::SizeT(f.partial_id)).unwrap();
        let identifiers: Vec<String> = (0..lengths.len()).map(|c| format!("c{c}")).collect();
        t.identifiers = identifiers
            .iter()
            .enumerate()
            .map(|(c, name)| (c as u64, name.clone()))
            .collect();
        let path = tmp(name);
        quicken_reflection::refl::write(&path, &[t]).unwrap();
        (path, identifiers)
    }

    fn read_all(source: &dyn Source) -> (Vec<Observation>, Vec<u64>, Counts) {
        let mut observations = Vec::new();
        let mut rows = Vec::new();
        let mut counts = Counts::default();
        for b in 0..source.blocks() {
            let block = source.read(b, true).unwrap();
            assert_eq!(block.observations.len(), block.origins.len());
            observations.extend(block.observations);
            rows.extend(block.origins.iter().map(|o| o.row));
            counts.add(&block.counts);
        }
        (observations, rows, counts)
    }

    #[test]
    fn scaled_blocks_hold_whole_crystals_when_combining() {
        let (path, identifiers) = scaled_file("blocks.refl");
        let selection = |combine_partials| Selection {
            partiality_threshold: 0.4,
            combine_partials,
            split: crate::merging::state::Split::Balanced,
            split_seed: 0,
        };
        let combining = ScaledSource::open(&path, &identifiers, selection(true), 4, None).unwrap();
        assert_eq!(combining.bounds, [0, 7, 8, 20, 20, 20, 32, 32, 32]);
        let (observations, rows, counts) = read_all(&combining);
        // Row 4 is an outlier; rows 9 and 15 became row 9.
        assert_eq!(counts.rows, 32);
        assert_eq!((counts.bad_for_scaling, counts.combined_partials), (1, 1));
        assert_eq!(counts.observations, 30);
        assert!(rows.contains(&9) && !rows.contains(&15) && !rows.contains(&4));
        // One block gives the same observations.
        let whole = ScaledSource::open(&path, &identifiers, selection(true), 1000, None).unwrap();
        assert_eq!(whole.bounds, [0, 32]);
        assert_eq!(read_all(&whole), (observations.clone(), rows, counts));
        // The half follows the crystal.
        for (o, id) in observations.iter().zip([0, 0, 0, 0, 0, 0, 1]) {
            assert_eq!(o.half, half_of_identifier(&identifiers[id], 0));
        }
        // Without combining the blocks are plain row ranges, and both parts
        // fall below the threshold.
        let plain = ScaledSource::open(&path, &identifiers, selection(false), 4, None).unwrap();
        assert_eq!(plain.bounds, (0..=8).map(|k| k * 4).collect::<Vec<_>>());
        let (_, rows, counts) = read_all(&plain);
        assert_eq!((counts.combined_partials, counts.below_partiality), (0, 2));
        assert!(!rows.contains(&9) && !rows.contains(&15));
        assert_eq!(counts.observations, 29);
        // A crystal that is not in the experiment list is refused.
        let e = ScaledSource::open(&path, &identifiers[..4], selection(true), 4, None).unwrap_err();
        assert!(e.contains("\"c4\" is not in the experiment list"), "{e}");
        assert!(!GroupSource::matches(&path).unwrap());
    }

    #[test]
    fn group_tables_are_read_as_they_are() {
        use quicken_reflection::ReflectionTable;
        let n = 10;
        let mut t = ReflectionTable::new();
        t.insert(
            "miller_index",
            Column::MillerIndex((0..n).map(|i| [i, 0, 1]).collect()),
        )
        .unwrap();
        t.insert("intensity", Column::Double((0..n).map(f64::from).collect()))
            .unwrap();
        let mut sigma = vec![2.0; n as usize];
        sigma[3] = 0.0;
        t.insert("sigma", Column::Double(sigma)).unwrap();
        t.insert("flags", Column::SizeT(vec![OK; n as usize]))
            .unwrap();
        t.insert("d", Column::Double(vec![1.5; n as usize]))
            .unwrap();
        let path = tmp("group_0_0.refl");
        quicken_reflection::refl::write(&path, &[t]).unwrap();
        assert!(GroupSource::matches(&path).unwrap());
        let source = GroupSource::open(&path, 2, 4, 0).unwrap();
        assert_eq!(source.blocks(), 3);
        let (observations, rows, counts) = read_all(&source);
        assert_eq!(rows, [0, 1, 2, 4, 5, 6, 7, 8, 9]);
        assert_eq!((counts.rows, counts.nonpositive_variance), (10, 1));
        assert_eq!(observations[3].hkl, [4, 0, 1]);
        assert_eq!(
            (observations[3].intensity, observations[3].sigma),
            (4.0, 2.0)
        );
        assert_eq!(observations[3].half, half_of_row(2, 4, 0));
        // A scaled table is not a group table, and a group table is not scaled.
        let e = ScaledSource::open(
            &path,
            &[],
            Selection {
                partiality_threshold: 0.4,
                combine_partials: true,
                split: crate::merging::state::Split::Balanced,
                split_seed: 0,
            },
            4,
            None,
        )
        .unwrap_err();
        assert!(e.contains("needs scaled reflections"), "{e}");
    }

    #[test]
    fn a_wave_leaves_out_only_the_other_waves_rows() {
        use quicken_reflection::ReflectionTable;
        // Crystals 0 and 1, an unassigned row and an id with no identifier.
        let id = vec![-1, 0, 0, 1, 1, 1];
        let mut f = Fixture::new(id.len());
        f.id = id;
        let mut t = ReflectionTable::new();
        t.insert("id", Column::Int(f.id)).unwrap();
        t.insert("flags", Column::SizeT(f.flags)).unwrap();
        t.insert("miller_index", Column::MillerIndex(f.hkl))
            .unwrap();
        t.insert("intensity.scale.value", Column::Double(f.value))
            .unwrap();
        t.insert("intensity.scale.variance", Column::Double(f.variance))
            .unwrap();
        t.insert("inverse_scale_factor", Column::Double(f.scale))
            .unwrap();
        t.identifiers = [(0, "a".to_string()), (1, "b".to_string())].into();
        let path = tmp("waves.refl");
        quicken_reflection::refl::write(&path, &[t]).unwrap();
        let identifiers = ["a".to_string(), "b".to_string()];
        let selection = Selection {
            partiality_threshold: 0.4,
            combine_partials: true,
            split: crate::merging::state::Split::Balanced,
            split_seed: 0,
        };
        let counts = |wave: &str, unassigned| {
            let ids = HashSet::from([wave.to_string()]);
            let wave = Wave {
                identifiers: &ids,
                unassigned,
            };
            let source = ScaledSource::open(&path, &identifiers, selection, 100, Some(wave));
            let (_, _, c) = read_all(&source.unwrap());
            (c.rows, c.unassigned, c.observations)
        };
        assert_eq!(counts("a", true), (3, 1, 2));
        assert_eq!(counts("b", false), (3, 0, 3));

        // An id with no identifier belongs to no wave: still an error.
        let mut t = quicken_reflection::refl::read(&path).unwrap().remove(0);
        t.identifiers.remove(&1);
        let bad = tmp("waves-unmapped.refl");
        quicken_reflection::refl::write(&bad, &[t]).unwrap();
        let ids = HashSet::from(["a".to_string()]);
        let wave = Wave {
            identifiers: &ids,
            unassigned: false,
        };
        let source = ScaledSource::open(&bad, &identifiers, selection, 100, Some(wave)).unwrap();
        let e = source.read(0, false).unwrap_err();
        assert!(e.contains("with no experiment identifier"), "{e}");
    }

    #[test]
    fn python_sum_is_compensated() {
        assert_eq!(python_sum([]), 0.0);
        assert_eq!(python_sum([0.1, 0.2, 0.3]), 0.6);
        assert_ne!(0.1 + 0.2 + 0.3, 0.6);
        assert_eq!(python_sum([1e16, 1.0, -1e16]), 1.0);
    }

    #[test]
    fn halves_are_fixed_and_balanced() {
        assert_eq!(
            half_of_identifier("7980ac92-b6fc-e8a2-5ab2-0e55f4e80361", 0),
            half_of_identifier("7980ac92-b6fc-e8a2-5ab2-0e55f4e80361", 0)
        );
        let ones: u32 = (0..10_000)
            .map(|i| u32::from(half_of_identifier(&format!("crystal-{i}"), 0)))
            .sum();
        assert!((4800..5200).contains(&ones), "{ones}");
        let ones: u32 = (0..10_000)
            .map(|row| u32::from(half_of_row(3, row, 0)))
            .sum();
        assert!((4800..5200).contains(&ones), "{ones}");
        assert!((0..64).any(|row| half_of_row(0, row, 0) != half_of_row(1, row, 0)));
        // Another seed, another fixed split; seed 0 is the default split.
        let split = |seed| -> Vec<u8> {
            (0..64)
                .map(|i| half_of_identifier(&format!("crystal-{i}"), seed))
                .collect()
        };
        assert_eq!(split(7), split(7));
        assert_ne!(split(7), split(0));
        assert_ne!(split(7), split(8));
        assert_ne!(
            (0..64).map(|r| half_of_row(0, r, 3)).collect::<Vec<_>>(),
            (0..64).map(|r| half_of_row(0, r, 0)).collect::<Vec<_>>()
        );
    }
}
