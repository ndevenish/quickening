//! Run-time charges against one memory limit (from the ceiling that
//! [`crate::memory::Budget`] chooses), shared by everything rotation
//! integration holds at once, so the scheduler can trade one holder
//! against another as it runs (plan §6.3). Each holder's peak is kept, so
//! a run reports what each part needed.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// What the bytes are held for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    /// Data and mask planes of open shoeboxes.
    Planes,
    /// Measured shoeboxes waiting for their reference profile.
    Waiting,
    /// Reference profiles.
    Profiles,
}

const HOLDS: usize = 3;

impl Hold {
    pub const ALL: [Hold; HOLDS] = [Hold::Planes, Hold::Waiting, Hold::Profiles];

    fn slot(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Default)]
struct Counter {
    used: AtomicUsize,
    peak: AtomicUsize,
}

impl Counter {
    fn add(&self, bytes: usize) -> usize {
        let used = self.used.fetch_add(bytes, Relaxed) + bytes;
        self.peak.fetch_max(used, Relaxed);
        used
    }
}

/// A byte limit shared by every [`Hold`]. Charges either fit whole or
/// fail without changing anything.
#[derive(Debug)]
pub struct Ledger {
    limit: usize,
    total: Counter,
    holds: [Counter; HOLDS],
}

impl Ledger {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            total: Counter::default(),
            holds: Default::default(),
        }
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Bytes still free.
    pub fn available(&self) -> usize {
        self.limit.saturating_sub(self.total.used.load(Relaxed))
    }

    /// Charge `bytes` to `hold` if they fit under the limit.
    pub fn try_charge(&self, hold: Hold, bytes: usize) -> bool {
        let fits = self
            .total
            .used
            .try_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes).filter(|&u| u <= self.limit)
            })
            .is_ok();
        if fits {
            self.total
                .peak
                .fetch_max(self.total.used.load(Relaxed), Relaxed);
            self.holds[hold.slot()].add(bytes);
        }
        fits
    }

    /// Charge `bytes` to `hold`, or explain why they do not fit.
    pub fn charge(&self, hold: Hold, bytes: usize) -> Result<(), String> {
        if self.try_charge(hold, bytes) {
            Ok(())
        } else {
            let held: Vec<_> = Hold::ALL
                .iter()
                .map(|&h| format!("{h:?} {}", self.used(h)))
                .collect();
            Err(format!(
                "{hold:?} needs {bytes} bytes, {} of the {}-byte budget remaining (held: {})",
                self.available(),
                self.limit,
                held.join(", ")
            ))
        }
    }

    /// Return `bytes` previously charged to `hold`.
    pub fn release(&self, hold: Hold, bytes: usize) {
        let held = self.holds[hold.slot()].used.fetch_sub(bytes, Relaxed);
        debug_assert!(held >= bytes, "{hold:?} released more than it held");
        self.total.used.fetch_sub(bytes, Relaxed);
    }

    pub fn used(&self, hold: Hold) -> usize {
        self.holds[hold.slot()].used.load(Relaxed)
    }

    /// The most bytes `hold` has held at once.
    pub fn peak(&self, hold: Hold) -> usize {
        self.holds[hold.slot()].peak.load(Relaxed)
    }

    /// The most bytes held at once over all holders.
    pub fn peak_total(&self) -> usize {
        self.total.peak.load(Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charges_fit_whole_and_track_peaks() {
        let b = Ledger::new(100);
        assert!(b.try_charge(Hold::Planes, 60));
        assert!(!b.try_charge(Hold::Waiting, 41));
        assert_eq!(b.used(Hold::Waiting), 0);
        assert!(b.try_charge(Hold::Waiting, 40));
        assert_eq!(b.available(), 0);
        b.release(Hold::Planes, 60);
        assert!(b.try_charge(Hold::Profiles, 10));
        assert_eq!(b.available(), 50);
        assert_eq!(b.peak(Hold::Planes), 60);
        assert_eq!(b.peak(Hold::Waiting), 40);
        assert_eq!(b.peak_total(), 100);
        assert!(b.charge(Hold::Planes, 51).is_err());
    }
}
