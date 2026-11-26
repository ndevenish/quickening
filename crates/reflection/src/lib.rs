//! Columnar reflection table and DIALS `.refl` (HDF5, file_version 1) I/O.
//!
//! Storage is accessed through a `Store` abstraction so that other on-disk layouts can be
//! added later without changing callers (PLAN §6.3).
