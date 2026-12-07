//! Compact host backing for CUDA tiles. The HDF5 format remains the same.

use crate::{
    reference::{FrameData, Problem},
    store::{FrameStore, SparseFrame},
};

/// A frame store with delta-coded detector indices and varint count exceptions
/// in host memory. Detector geometry and per-frame metadata remain directly accessible.
#[derive(Debug)]
pub struct PackedFrameStore {
    pub(crate) store: FrameStore,
    pub(crate) photons: Vec<PackedPhotons>,
}

impl PackedFrameStore {
    /// Consume the decoded store, releasing each frame's expanded photon lists
    /// as it is packed.
    pub fn new(mut store: FrameStore) -> Result<Self, String> {
        let photons = store
            .frames
            .iter_mut()
            .map(PackedPhotons::pack)
            .collect::<Result<_, _>>()?;
        Ok(Self { store, photons })
    }

    /// Encoded photon payload bytes, excluding geometry, masks and backgrounds.
    pub fn photon_bytes(&self) -> usize {
        self.photons
            .iter()
            .map(|p| p.ones.len() + p.multi.len())
            .sum()
    }
}

#[derive(Debug)]
pub(crate) struct PackedPhotons {
    ones: Box<[u8]>,
    multi: Box<[u8]>,
    pub(crate) entries: usize,
}

impl PackedPhotons {
    fn pack(frame: &mut SparseFrame) -> Result<Self, String> {
        let entries = frame.entries();
        let mut ones_bytes = Vec::with_capacity(frame.ones.len());
        let mut multi_bytes = Vec::with_capacity(frame.multi.len());
        let encode_delta = |previous: &mut u32, pixel: u32, output: &mut Vec<u8>| {
            let delta = pixel
                .checked_sub(*previous)
                .ok_or_else(|| format!("unsorted EMC photon indices in image {}", frame.image))?;
            encode(delta, output);
            *previous = pixel;
            Ok::<_, String>(())
        };
        if frame.multi.len() != frame.multi_count.len() {
            return Err(format!(
                "inconsistent EMC photon counts in image {}",
                frame.image
            ));
        }
        let mut previous = 0;
        for pixel in std::mem::take(&mut frame.ones) {
            encode_delta(&mut previous, pixel, &mut ones_bytes)?;
        }
        previous = 0;
        for (pixel, count) in std::mem::take(&mut frame.multi)
            .into_iter()
            .zip(std::mem::take(&mut frame.multi_count))
        {
            encode_delta(&mut previous, pixel, &mut multi_bytes)?;
            encode(count, &mut multi_bytes);
        }
        Ok(Self {
            ones: ones_bytes.into_boxed_slice(),
            multi: multi_bytes.into_boxed_slice(),
            entries,
        })
    }

    pub(crate) fn frame(&self, problem: &Problem<'_>, metadata: &SparseFrame) -> FrameData {
        problem.frame_from_counts(metadata, self.counts(problem.pixels as u32))
    }

    fn counts(&self, end: u32) -> impl Iterator<Item = (u32, u32)> {
        fn decode(mut bytes: &[u8], multi: bool, end: u32) -> impl Iterator<Item = (u32, u32)> {
            let mut pixel = 0;
            std::iter::from_fn(move || {
                pixel += decode_varint(&mut bytes)?;
                let count = if multi { decode_varint(&mut bytes)? } else { 1 };
                (pixel < end).then_some((pixel, count))
            })
        }
        decode(&self.ones, false, end).chain(decode(&self.multi, true, end))
    }
}

fn encode(mut value: u32, output: &mut Vec<u8>) {
    while value >= 128 {
        output.push(value as u8 | 128);
        value >>= 7;
    }
    output.push(value as u8);
}

// Input is produced solely by encode, so every started varint is complete and fits u32.
fn decode_varint(input: &mut &[u8]) -> Option<u32> {
    let (first, rest) = input.split_first()?;
    *input = rest;
    let mut byte = *first;
    let mut value = u32::from(byte & 127);
    let mut shift = 7;
    while byte >= 128 {
        let (next, rest) = input.split_first().unwrap();
        byte = *next;
        *input = rest;
        value |= u32::from(byte & 127) << shift;
        shift += 7;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_indices_and_counts_round_trip_through_resolution_prefix() {
        let mut frame = SparseFrame {
            ones: vec![0, 17, 128, 20_000, u32::MAX - 1],
            multi: vec![1, 180, 200, u32::MAX - 2],
            multi_count: vec![2, 200, 700, u32::MAX],
            ..SparseFrame::default()
        };
        let packed = PackedPhotons::pack(&mut frame).unwrap();
        assert_eq!(frame.entries(), 0);
        assert_eq!(packed.entries, 9);
        assert_eq!(
            packed.counts(200).collect::<Vec<_>>(),
            [(0, 1), (17, 1), (128, 1), (1, 2), (180, 200)]
        );
        assert_eq!(
            packed.counts(u32::MAX).last(),
            Some((u32::MAX - 2, u32::MAX))
        );
    }
}
