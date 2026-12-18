"""Estimate padded shoebox bytes for one sweep, from capture.py assignments."""
import collections
import sys


def boxes(path):
    with open(path) as src:
        for line in src:
            x0, x1, y0, y1, z0, z1, profile, *targets = map(int, line.split())
            # Padded f32 counts, f32 background, u8 codes, f32 foreground weight.
            size = ((x1 - x0 + 15) // 16 * 16) * (y1 - y0) * (z1 - z0) * 13
            assert size > 0
            yield z0, z1, size, profile, targets


def peak(events):
    live = high = 0
    for frame in sorted(events):
        live += events[frame]
        high = max(high, live)
    assert live == 0
    return high


def replay(path):
    # Include even ultimately rejected references in the readiness bound.
    ready = {}
    for _, end, _, _, targets in boxes(path):
        for target in targets:
            ready[target] = max(end, ready.get(target, end))
    single, double, counts = (collections.Counter() for _ in range(3))
    window = 0
    for start, end, size, profile, targets in boxes(path):
        release = max(end, ready.get(profile, end))
        for events, stop, amount in ((single, release, size), (double, end, size),
                                     (counts, release, 1)):
            events[start] += amount
            events[stop] -= amount
        window = max(window, release - start)
    return dict(profiles=len(ready), max_frames=window, live_boxes=peak(counts),
                single_bytes=peak(single), double_bytes=peak(double))


if __name__ == "__main__":
    print(replay(sys.argv[1]))
