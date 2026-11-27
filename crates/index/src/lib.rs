//! Unit cells, space groups, reflection lists, and the candidate-cell likelihood that
//! `quicken screen` uses to say which of a few unit cells a serial dataset has
//! (docs/indexing.md §2).

pub mod cell;
pub mod geometry;
pub mod powder;
pub mod symmetry;
