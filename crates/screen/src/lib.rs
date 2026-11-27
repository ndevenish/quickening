//! `quicken screen` (docs/spotfinding.md §4): per-frame features (spot shape, rings,
//! beam-centre offset), dataset beam-centre estimates, the per-frame table, selection
//! expressions over it, frame lists, and hot pixels.

pub mod beam;
pub mod expr;
pub mod frames;
pub mod hot;
pub mod rings;
pub mod shape;
pub mod table;
pub mod text;

pub use expr::Expr;
pub use table::{COLUMNS, ColType, FrameRow, Table, TableWriter};
