//! Synthetic Eiger-like frames for benchmarks (`quicken bench`, the `criterion`
//! benches) and tests: a low background, spots, and module gaps.

/// A `fast × slow` frame (row-major): background 0–2 counts, `spots` 3×3 spots with
/// peaks of 20–2019 counts, and Eiger 16M-like module gaps (38 rows every 551, 12
/// columns every 1040) set to `gap`. Values are clamped to `gap`. Deterministic in
/// `seed`.
pub fn eiger_frame(fast: usize, slow: usize, gap: u32, spots: usize, seed: u64) -> Vec<u32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut px: Vec<u32> = (0..fast * slow)
        .map(|_| match rnd() % 16 {
            0..=10 => 0,
            11..=14 => 1,
            _ => 2,
        })
        .collect();
    for _ in 0..spots {
        let (x, y) = (rnd() as usize % fast, rnd() as usize % slow);
        let peak = 20 + rnd() % 2000;
        for dy in 0..3usize {
            for dx in 0..3usize {
                if x + dx < fast && y + dy < slow {
                    let d = 1 + (dx as u32).abs_diff(1) + (dy as u32).abs_diff(1);
                    px[(y + dy) * fast + x + dx] += peak / (d * d);
                }
            }
        }
    }
    for y in 0..slow {
        let row_gap = y % 551 >= 513;
        for x in 0..fast {
            let p = &mut px[y * fast + x];
            *p = if row_gap || x % 1040 >= 1028 {
                gap
            } else {
                (*p).min(gap)
            };
        }
    }
    px
}
