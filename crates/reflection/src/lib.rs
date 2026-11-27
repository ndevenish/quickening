//! Columnar reflection table and DIALS `.refl` (HDF5, file_version 1) I/O.
//!
//! Commands load and save through these functions only, so that other on-disk layouts
//! can be added later without changing callers (PLAN §6.3).

pub mod refl;
pub mod table;

pub use table::{Column, ReflectionTable, flags};
