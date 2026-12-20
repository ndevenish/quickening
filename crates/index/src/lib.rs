//! Unit cells, space groups, reflection lists, the candidate-cell likelihood that
//! `quicken screen` uses to say which of a few unit cells a serial dataset has
//! (docs/indexing.md §2), and stills indexing as `dials.ssx_index` does it
//! (docs/indexing.md §4.1: [`max_cell`], [`fft1d`], [`combinations`], [`assign`],
//! [`refine`], [`outliers`], [`stills`]).

pub mod assign;
pub mod cell;
pub mod combinations;
pub mod crystal;
pub mod detector;
pub mod equations;
pub mod fft1d;
pub mod fft3d;
pub mod geometry;
pub mod known;
pub mod lattice;
pub mod lbfgs;
pub mod linalg;
pub mod max_cell;
pub mod outliers;
pub mod powder;
pub mod real_space;
pub mod refine;
pub mod rotation;
pub mod scale_asu;
pub mod smoother;
pub mod static_fit;
pub mod stills;
pub mod symmetry;
