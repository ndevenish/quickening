//! The `quicken` executable.
//!
//! Subcommand resolution (`quicken fs` → `find_spots`) and PHIL argument handling
//! are the next milestone (PLAN §5, M0b/M0.5); this is a placeholder entry point.

fn main() {
    println!("quicken {}", env!("CARGO_PKG_VERSION"));
}
