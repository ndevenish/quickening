#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

constexpr unsigned int threads = 128;

// Dense storage (n == 0): a side³ cube. Patch storage (n > 0): one n³ box per lattice
// point, found by rounding fractional hkl; `bricks` maps hkl to a box, `origins` holds
// each box's lowest global voxel (model.rs, Layout).
struct Grid {
    const float *values;
    const uint8_t *mask;
    const double *q;
    const double *rotations;
    const float *correction;
    const uint32_t *bricks;
    const int32_t *origins;
    const double *fractional;
    const int32_t *bounds;
    double step;
    uint32_t side;
    uint32_t half;
    uint32_t n;
    uint32_t pixels;
};

#define GRID_ARGS const float *values, const uint8_t *mask, const double *q, \
    const double *rotations, const float *correction, const uint32_t *bricks, \
    const int32_t *origins, const double *fractional, const int32_t *bounds, double step, \
    uint32_t side, uint32_t half, uint32_t n, uint32_t pixels
#define GRID Grid grid{values, mask, q, rotations, correction, bricks, origins, fractional, \
    bounds, step, side, half, n, pixels}

struct Stencil {
    uint32_t index[8];
    float weight[8];
};

__device__ float corner_weight(unsigned x, unsigned y, unsigned z, const float f[3]) {
    return (x ? f[0] : 1 - f[0]) * (y ? f[1] : 1 - f[1]) * (z ? f[2] : 1 - f[2]);
}

__device__ bool brick_stencil(Grid grid, const double rq[3], Stencil &s) {
    uint32_t slot = 0;
    for (int a = 0; a < 3; ++a) {
        const double *f = grid.fractional + 3 * a;
        double h = round(f[0] * rq[0] + f[1] * rq[1] + f[2] * rq[2]);
        int32_t bound = grid.bounds[a];
        if (!(fabs(h) <= bound)) return false;
        slot = slot * uint32_t(2 * bound + 1) + uint32_t(int32_t(h) + bound);
    }
    uint32_t brick = grid.bricks[slot];
    if (brick == 0xffffffffu) return false;
    int64_t local[3];
    float f[3];
    for (int a = 0; a < 3; ++a) {
        double position = rq[a] / grid.step + grid.half;
        if (position < 0) return false;
        double base = floor(position);
        local[a] = int64_t(base) - int64_t(grid.half) - grid.origins[3 * brick + a];
        f[a] = float(position - base);
    }
    int64_t n = grid.n;
    uint64_t first = uint64_t(brick) * uint64_t(n * n * n);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned x = k & 1, y = (k >> 1) & 1, z = k >> 2;
        int64_t lx = local[0] + x, ly = local[1] + y, lz = local[2] + z;
        if (lx < 0 || ly < 0 || lz < 0 || lx >= n || ly >= n || lz >= n) {
            s.index[k] = 0;
            s.weight[k] = 0;
            continue;
        }
        uint32_t index = uint32_t(first + uint64_t((lz * n + ly) * n + lx));
        s.index[k] = index;
        s.weight[k] = grid.mask[index] ? corner_weight(x, y, z, f) : 0;
    }
    return true;
}

__device__ bool stencil(Grid grid, uint32_t j, uint32_t i, Stencil &s) {
    const double *r = grid.rotations + 9ull * j;
    const double *q = grid.q + 3ull * i;
    if (grid.n) {
        double rq[3];
        for (int axis = 0; axis < 3; ++axis, r += 3)
            rq[axis] = r[0] * q[0] + r[1] * q[1] + r[2] * q[2];
        return brick_stencil(grid, rq, s);
    }
    uint32_t base[3];
    float f[3];
    for (int axis = 0; axis < 3; ++axis) {
        double position = (r[0] * q[0] + r[1] * q[1] + r[2] * q[2])
            / grid.step + grid.side / 2;
        if (position < 0 || position > grid.side - 1) return false;
        base[axis] = min(uint32_t(position), grid.side - 2);
        f[axis] = float(position - base[axis]);
        r += 3;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned x = k & 1, y = (k >> 1) & 1, z = k >> 2;
        uint32_t index = ((base[2] + z) * grid.side + base[1] + y) * grid.side + base[0] + x;
        s.index[k] = index;
        s.weight[k] = grid.mask[index]
            ? (x ? f[0] : 1 - f[0]) * (y ? f[1] : 1 - f[1]) * (z ? f[2] : 1 - f[2])
            : 0;
    }
    return true;
}

__device__ float gather(Grid grid, const Stencil &s) {
    float value = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) value += s.weight[k] * grid.values[s.index[k]];
    return value;
}

__device__ float sample(Grid grid, uint32_t j, uint32_t i) {
    Stencil s;
    return stencil(grid, j, i, s) ? gather(grid, s) : 0;
}

__device__ double sum(double value) {
    __shared__ double warps[threads / 32];
    for (int offset = 16; offset; offset /= 2) value += __shfl_down_sync(0xffffffff, value, offset);
    unsigned lane = threadIdx.x % 32;
    if (lane == 0) warps[threadIdx.x / 32] = value;
    __syncthreads();
    value = threadIdx.x < threads / 32 ? warps[lane] : 0;
    if (threadIdx.x < 32)
        for (int offset = 16; offset; offset /= 2) value += __shfl_down_sync(0xffffffff, value, offset);
    __syncthreads();
    return value;
}

extern "C" __global__ void integrate(GRID_ARGS, const uint32_t *orientations,
                                     double *signal, float *tomograms) {
    GRID;
    uint32_t j = orientations[blockIdx.y];
    uint32_t begin = blockIdx.x * (threads * 8) + threadIdx.x;
    double total = 0;
    for (uint32_t i = begin; i < min((blockIdx.x + 1) * (threads * 8), grid.pixels); i += threads) {
        float w = sample(grid, j, i);
        if (tomograms) tomograms[j * uint64_t(grid.pixels) + i] = w;
        total += double(w * grid.correction[i]);
    }
    total = sum(total);
    if (threadIdx.x == 0) atomicAdd(signal + j, total);
}

struct Photon {
    uint32_t pixel;
    float count;
    float background;
};

struct Row {
    uint32_t photon_begin, photon_end;
    uint32_t mask_begin, mask_end;
    uint32_t pair_begin, pair_end;
    float scale;
};

struct Pair {
    uint32_t row;
    uint32_t orientation;
    float prior_offset;
};

__device__ float lookup(Grid grid, const float *tomograms, uint32_t j, uint32_t i) {
    return tomograms ? tomograms[j * uint64_t(grid.pixels) + i] : sample(grid, j, i);
}

// Nonnegative branch of libm's log1pf (FreeBSD msun).
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.
__device__ float log1p_signal(float x) {
    uint32_t bits = __float_as_uint(x);
    if (bits < 0x33800000 || bits >= 0x7f800000) return x;
    int exponent = 0;
    float f = x, correction = 0;
    if (bits >= 0x3ed413d0) {
        float u = 1.f + x;
        uint32_t reduced = __float_as_uint(u) + (0x3f800000 - 0x3f3504f3);
        exponent = int(reduced >> 23) - 127;
        if (exponent < 25) {
            correction = (exponent >= 2 ? 1.f - (u - x) : x - (u - 1.f)) / u;
        }
        f = __uint_as_float((reduced & 0x007fffff) + 0x3f3504f3) - 1.f;
    }
    float s = f / (2.f + f);
    float z = s * s;
    float w = z * z;
    float r = z * (0.66666662693f + w * 0.28498786688f)
        + w * (0.40000972152f + w * 0.24279078841f);
    float half_square = 0.5f * f * f;
    float k = float(exponent);
    return s * (half_square + r) + (k * 9.0580006145e-06f + correction)
        - half_square + f + k * 6.9313812256e-01f;
}

// One photon pixel's share of the score, K·log(1 + s/b), with its net term (less
// `penalty` = c·s) held at most `cap` (reference.rs, photon_term).
__device__ float photon_term(float count, float signal, float background, float penalty,
                             float cap) {
    float term = count * log1p_signal(signal / background);
    return term - penalty > cap ? cap + penalty : term;
}

extern "C" __global__ void score(GRID_ARGS, const float *tomograms, const double *signal,
                                 const float *prior, const Photon *photons, const uint32_t *masks,
                                 const Row *rows, const Pair *pairs, float cap, double *scores) {
    GRID;
    Pair pair = pairs[blockIdx.x];
    uint32_t j = pair.orientation;
    Row row = rows[pair.row];
    double log_ratio = 0;
    for (uint32_t k = row.photon_begin + threadIdx.x; k < row.photon_end; k += threads) {
        Photon p = photons[k];
        float w = lookup(grid, tomograms, j, p.pixel);
        if (w > 0) {
            float s = row.scale * w;
            log_ratio += double(
                photon_term(p.count, s, p.background, grid.correction[p.pixel] * s, cap));
        }
    }
    double masked = 0;
    for (uint32_t k = row.mask_begin + threadIdx.x; k < row.mask_end; k += threads) {
        uint32_t i = masks[k];
        masked += double(grid.correction[i] * lookup(grid, tomograms, j, i));
    }
    double photons_total = sum(log_ratio);
    double masked_total = sum(masked);
    if (threadIdx.x == 0) {
        float integral = float(fmax(0., signal[j] - masked_total));
        scores[blockIdx.x] = double(prior[j] + pair.prior_offset) + photons_total - double(row.scale * integral);
    }
}

// Lattice patches of an orientation (patches.rs, PatchIndex): reflections, and a dense
// grid of cells over the table's q, each listing its entries.
struct Patches {
    // x, y, z and reach (patch radius + √3·step) of each reflection.
    const double *centers;
    uint32_t centers_len;
    const uint32_t *starts;
    const uint32_t *entries;
    double low[3];
    uint32_t dims[3];
    double cell;
    double reach;  // the widest reach
    double s0[3];
};

#define PATCH_ARGS const double *centers, uint32_t centers_len, const uint32_t *starts, \
    const uint32_t *entries, double low0, double low1, double low2, uint32_t dims0, \
    uint32_t dims1, uint32_t dims2, double cell, double reach, double s00, double s01, \
    double s02
#define PATCHES Patches patches{centers, centers_len, starts, entries, {low0, low1, low2}, \
    {dims0, dims1, dims2}, cell, reach, {s00, s01, s02}}

// Call f(valid, i, stencil) for each table entry within reach of a reflection at
// orientation j, in chunks of one entry per thread: every thread calls f the same number
// of times (valid false when it has no entry this round), so f may synchronise the block.
// Every thread of the block must call this. The reflections near the
// Ewald sphere are compacted into shared memory, then the whole block sweeps each one's
// cells (at most 3 per axis, since a cell is one widest reach wide). Under patch storage the
// reaches of different reflections are disjoint, so every patch pixel is visited once.
template <class F>
__device__ void for_patch_pixels(Grid grid, const Patches &p, uint32_t j, F f) {
    __shared__ double lab[threads][4];
    __shared__ uint32_t hit_count;
    __shared__ uint32_t cell_start[27];
    __shared__ uint32_t prefix[28];
    const double *r = grid.rotations + 9ull * j;
    double ewald = sqrt(p.s0[0] * p.s0[0] + p.s0[1] * p.s0[1] + p.s0[2] * p.s0[2]);
    for (uint32_t first = 0; first < p.centers_len; first += threads) {
        if (threadIdx.x == 0) hit_count = 0;
        __syncthreads();
        uint32_t center = first + threadIdx.x;
        if (center < p.centers_len) {
            const double *h = p.centers + 4ull * center;
            double c[3];
            for (int a = 0; a < 3; ++a) c[a] = r[a] * h[0] + r[3 + a] * h[1] + r[6 + a] * h[2];
            double s1[3] = {c[0] + p.s0[0], c[1] + p.s0[1], c[2] + p.s0[2]};
            double length = sqrt(s1[0] * s1[0] + s1[1] * s1[1] + s1[2] * s1[2]);
            if (fabs(length - ewald) <= h[3]) {
                uint32_t slot = atomicAdd(&hit_count, 1u);
                for (int a = 0; a < 3; ++a) lab[slot][a] = c[a];
                lab[slot][3] = h[3];
            }
        }
        __syncthreads();
        uint32_t hits = hit_count;
        for (uint32_t hit = 0; hit < hits; ++hit) {
            const double *c = lab[hit];
            double reach = c[3], reach2 = reach * reach;
            if (threadIdx.x < 27) {
                uint32_t t = threadIdx.x;
                int64_t cell[3];
                bool valid = true;
                for (int a = 0; a < 3; ++a) {
                    int64_t lo = int64_t(floor((c[a] - reach - p.low[a]) / p.cell));
                    int64_t hi = int64_t(floor((c[a] + reach - p.low[a]) / p.cell));
                    cell[a] = lo + int64_t(a == 0 ? t % 3 : a == 1 ? t / 3 % 3 : t / 9);
                    valid &= cell[a] <= hi && cell[a] >= 0 && cell[a] < int64_t(p.dims[a]);
                }
                uint32_t begin = 0, len = 0;
                if (valid) {
                    uint64_t index = (uint64_t(cell[2]) * p.dims[1] + cell[1]) * p.dims[0] + cell[0];
                    begin = p.starts[index];
                    len = p.starts[index + 1] - begin;
                }
                cell_start[t] = begin;
                prefix[t + 1] = len;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                prefix[0] = 0;
                for (int t = 0; t < 27; ++t) prefix[t + 1] += prefix[t];
            }
            __syncthreads();
            uint32_t total = prefix[27];
            for (uint32_t chunk = 0; chunk < total; chunk += threads) {
                uint32_t k = chunk + threadIdx.x;
                bool valid = false;
                uint32_t i = 0;
                Stencil s;
                if (k < total) {
                    int t = 0;
                    while (prefix[t + 1] <= k) ++t;
                    i = p.entries[cell_start[t] + k - prefix[t]];
                    const double *q = grid.q + 3ull * i;
                    double d0 = q[0] - c[0], d1 = q[1] - c[1], d2 = q[2] - c[2];
                    valid = d0 * d0 + d1 * d1 + d2 * d2 <= reach2 && stencil(grid, j, i, s);
                }
                f(valid, i, s);
            }
            __syncthreads();
        }
    }
}

// Scatter a tile's sparse rows into dense per-row arrays (zeroed by the caller).
extern "C" __global__ void densify(const Photon *photons, const uint32_t *masks, const Row *rows,
                                   uint32_t pixels, float *counts, float *backgrounds,
                                   uint8_t *masked) {
    Row row = rows[blockIdx.x];
    uint64_t base = uint64_t(blockIdx.x) * pixels;
    for (uint32_t k = row.photon_begin + threadIdx.x; k < row.photon_end; k += threads) {
        Photon p = photons[k];
        counts[base + p.pixel] = p.count;
        backgrounds[base + p.pixel] = p.background;
    }
    for (uint32_t k = row.mask_begin + threadIdx.x; k < row.mask_end; k += threads)
        masked[base + masks[k]] = 1;
}

// The background-free score over the orientation's patch pixels only (packet 12):
// prior + Σ K log(1 + φW/b) − φ Σ c W over the unmasked patch pixels. One block per
// group of pairs sharing an orientation (at most 16, one per tile row), so the patch
// walk and the model gathers serve every frame of the tile that searches it.
constexpr unsigned group_max = 16;

extern "C" __global__ void patch_score(GRID_ARGS, PATCH_ARGS, const float *prior,
                                       const float *counts, const float *backgrounds,
                                       const uint8_t *masked, const Row *rows, const Pair *pairs,
                                       const uint32_t *group_starts, const uint32_t *group_pairs,
                                       float cap, double *scores) {
    GRID;
    PATCHES;
    uint32_t first = group_starts[blockIdx.x];
    uint32_t members = min(group_starts[blockIdx.x + 1] - first, group_max);
    __shared__ uint64_t base[group_max];
    __shared__ float scale[group_max];
    if (threadIdx.x < members) {
        Pair pair = pairs[group_pairs[first + threadIdx.x]];
        base[threadIdx.x] = uint64_t(pair.row) * grid.pixels;
        scale[threadIdx.x] = rows[pair.row].scale;
    }
    __syncthreads();
    uint32_t j = pairs[group_pairs[first]].orientation;
    // Stage each chunk's W in shared memory, then let `lanes` threads per group member
    // consume it, so each thread holds two accumulators, not two per member.
    constexpr unsigned lanes = threads / group_max;
    __shared__ float staged_w[threads];
    __shared__ uint32_t staged_i[threads];
    __shared__ double totals[group_max][2];
    if (threadIdx.x < group_max) totals[threadIdx.x][0] = totals[threadIdx.x][1] = 0;
    unsigned member = threadIdx.x / lanes, lane = threadIdx.x % lanes;
    double log_ratio = 0, integral = 0;
    for_patch_pixels(grid, patches, j, [&](bool valid, uint32_t i, const Stencil &s) {
        staged_w[threadIdx.x] = valid ? gather(grid, s) : 0;
        staged_i[threadIdx.x] = i;
        __syncthreads();
        if (member < members) {
            uint64_t row = base[member];
            for (unsigned e = lane; e < threads; e += lanes) {
                float w = staged_w[e];
                if (!(w > 0)) continue;
                uint32_t pixel = staged_i[e];
                if (masked[row + pixel]) continue;
                integral += double(grid.correction[pixel] * w);
                float k = counts[row + pixel];
                if (k > 0) {
                    float s = scale[member] * w;
                    log_ratio += double(photon_term(k, s, backgrounds[row + pixel],
                                                    grid.correction[pixel] * s, cap));
                }
            }
        }
        __syncthreads();
    });
    if (member < members) {
        atomicAdd(&totals[member][0], log_ratio);
        atomicAdd(&totals[member][1], integral);
    }
    __syncthreads();
    if (threadIdx.x < members) {
        uint32_t k = group_pairs[first + threadIdx.x];
        scores[k] = double(prior[j] + pairs[k].prior_offset) + totals[threadIdx.x][0]
            - double(scale[threadIdx.x] * float(totals[threadIdx.x][1]));
    }
}

struct Probability {
    uint32_t orientation;
    float probability;
};

extern "C" __global__ void posterior(const Row *rows, const Pair *pairs, const double *scores,
                                     float beta, float cutoff, Probability *result,
                                     uint32_t *lengths, double *likelihoods) {
    Row row = rows[blockIdx.x];
    __shared__ double scratch[threads];
    double maximum = -INFINITY;
    for (uint32_t k = row.pair_begin + threadIdx.x; k < row.pair_end; k += threads)
        maximum = fmax(maximum, scores[k]);
    scratch[threadIdx.x] = maximum;
    __syncthreads();
    for (unsigned stride = threads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            scratch[threadIdx.x] = fmax(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        __syncthreads();
    }
    maximum = scratch[0];
    double marginal = 0, total = 0;
    for (uint32_t k = row.pair_begin + threadIdx.x; k < row.pair_end; k += threads) {
        float relative = float(scores[k] - maximum);
        marginal += expf(relative);
        if (beta * relative >= cutoff) total += expf(beta * relative);
    }
    double marginal_sum = sum(marginal);
    double retained_sum = sum(total);
    __shared__ double normalization;
    if (threadIdx.x == 0) {
        likelihoods[blockIdx.x] = maximum + log(marginal_sum);
        normalization = retained_sum;
    }
    __syncthreads();

    // Compact in search order using warp ballots and a prefix across the warps.
    unsigned offset = 0;
    __shared__ unsigned counts[threads / 32];
    unsigned warp = threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    for (uint32_t base = row.pair_begin; base < row.pair_end; base += threads) {
        uint32_t k = base + threadIdx.x;
        float relative = k < row.pair_end ? beta * float(scores[k] - maximum) : -INFINITY;
        bool keep = relative >= cutoff;
        unsigned ballot = __ballot_sync(0xffffffff, keep);
        if (lane == 0) counts[warp] = __popc(ballot);
        __syncthreads();
        if (keep) {
            unsigned index = offset + __popc(ballot & ((1u << lane) - 1u));
            for (unsigned w = 0; w < warp; ++w) index += counts[w];
            result[row.pair_begin + index] = {pairs[k].orientation, float(expf(relative) / normalization)};
        }
        for (unsigned w = 0; w < threads / 32; ++w) offset += counts[w];
        __syncthreads();
    }
    if (threadIdx.x == 0) lengths[blockIdx.x] = offset;
}

__device__ void splat(float *volume, const Stencil &s, float value) {
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        if (s.weight[k] != 0) atomicAdd(volume + s.index[k], value * s.weight[k]);
}

struct Assignment {
    uint32_t row;
    uint32_t orientation;
    float probability;
};

extern "C" __global__ void numerator(GRID_ARGS, const Photon *photons, const Row *rows,
                                     const Assignment *assigned, float *volume) {
    GRID;
    Assignment a = assigned[blockIdx.x];
    Row row = rows[a.row];
    constexpr uint32_t photon_tile = threads * 8;
    for (uint64_t base = uint64_t(row.photon_begin) + blockIdx.y * photon_tile;
         base < row.photon_end; base += gridDim.y * photon_tile) {
        for (uint32_t k = base + threadIdx.x;
             k < min(base + photon_tile, uint64_t(row.photon_end)); k += threads) {
            Photon p = photons[k];
            Stencil s;
            if (!stencil(grid, a.orientation, p.pixel, s)) continue;
            float fraction = row.scale / (p.background + row.scale * gather(grid, s));
            splat(volume, s, a.probability * p.count * fraction);
        }
    }
}

struct Exposure {
    double total;
    uint32_t orientation;
    uint32_t mask_begin;
    uint32_t mask_end;
    uint32_t reserved;
};

extern "C" __global__ void denominator(GRID_ARGS, const Exposure *exposures,
                                       const uint32_t *masked_pixels, const double *masked_values,
                                       float *volume) {
    GRID;
    Exposure e = exposures[blockIdx.y];
    uint32_t begin = blockIdx.x * (threads * 8) + threadIdx.x;
    for (uint32_t i = begin; i < min((blockIdx.x + 1) * (threads * 8), grid.pixels); i += threads) {
        uint32_t lo = e.mask_begin, hi = e.mask_end;
        while (lo < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            if (masked_pixels[mid] < i) lo = mid + 1;
            else hi = mid;
        }
        double masked = lo < e.mask_end && masked_pixels[lo] == i ? masked_values[lo] : 0.;
        float weight = float(fmax(0., e.total - masked));
        Stencil s;
        if (weight > 0 && stencil(grid, e.orientation, i, s))
            splat(volume, s, grid.correction[i] * weight);
    }
}

// ---- Patch-only iteration (packet 12): S_j, the scale fit, and both splats over the
// patch pixels of each orientation, for a patch-stored model. ----

// The block-wide total of value, in every thread.
__device__ double block_total(double value) {
    __shared__ double total;
    double t = sum(value);
    if (threadIdx.x == 0) total = t;
    __syncthreads();
    t = total;
    __syncthreads();
    return t;
}

// S_j = Σ c W over the patch pixels (no frame masks): one block per orientation.
extern "C" __global__ void patch_integrate(GRID_ARGS, PATCH_ARGS, const uint32_t *orientations,
                                           double *signal) {
    GRID;
    PATCHES;
    uint32_t j = orientations[blockIdx.x];
    double total = 0;
    for_patch_pixels(grid, patches, j, [&](bool valid, uint32_t i, const Stencil &s) {
        if (valid) total += double(grid.correction[i] * gather(grid, s));
    });
    total = sum(total);
    if (threadIdx.x == 0) signal[j] = total;
}

// The scale fit's terms for one posterior entry (block): (P, K, b/W, c·W) for each photon
// of the row in the orientation's patches with W > 0, appended at the row's cursor, and
// P·S_jk over the unmasked patch pixels into the row's integral. Without `terms` only
// count the terms and sum the integral.
extern "C" __global__ void scale_terms(GRID_ARGS, PATCH_ARGS, const float *counts,
                                       const float *backgrounds, const uint8_t *masked,
                                       const Assignment *assigned, double *integrals,
                                       uint32_t *cursors, float4 *terms) {
    GRID;
    PATCHES;
    Assignment a = assigned[blockIdx.x];
    uint64_t base = uint64_t(a.row) * grid.pixels;
    double integral = 0;
    for_patch_pixels(grid, patches, a.orientation, [&](bool valid, uint32_t i, const Stencil &s) {
        if (!valid) return;
        float w = gather(grid, s);
        if (!masked[base + i]) integral += double(grid.correction[i] * w);
        float k = counts[base + i];
        if (k > 0 && w > 0) {
            uint32_t slot = atomicAdd(cursors + a.row, 1u);
            if (terms)
                terms[slot] = make_float4(a.probability, k, backgrounds[base + i] / w,
                                          grid.correction[i] * w);
        }
    });
    integral = sum(integral);
    if (threadIdx.x == 0 && !terms)
        atomicAdd(integrals + a.row, double(a.probability * float(integral)));
}

// Each row's scale by bisection on the derivative of its expected log-likelihood
// (reference.rs, Problem::scale), with each pixel's net term capped at `cap`: one block
// per row.
extern "C" __global__ void scale_bisect(const float4 *terms, const uint32_t *offsets,
                                        const double *integrals, float cap, float *scales) {
    uint32_t begin = offsets[blockIdx.x], end = offsets[blockIdx.x + 1];
    double integral = integrals[blockIdx.x];
    bool capped = cap < INFINITY;
    auto derivative = [&](float scale) {
        double t = 0;
        for (uint32_t k = begin + threadIdx.x; k < end; k += threads) {
            float4 e = terms[k];
            if (capped && e.y * log1p_signal(scale / e.z) - e.w * scale > cap)
                t += double(e.x * e.w);
            else
                t += double(e.x * e.y) / double(scale + e.z);
        }
        return block_total(t) - integral;
    };
    double photons = 0;
    for (uint32_t k = begin + threadIdx.x; k < end; k += threads)
        photons += double(terms[k].x * terms[k].y);
    photons = block_total(photons);
    float result = 0;
    if (integral > 0 && derivative(0.f) > 0) {
        float low = 0, high = float(photons / integral);
        for (int step = 0; step < 32; ++step) {
            float mid = low + (high - low) * 0.5f;
            if (mid == low || mid == high) break;
            if (derivative(mid) > 0) low = mid;
            else high = mid;
        }
        result = low + (high - low) * 0.5f;
    }
    if (threadIdx.x == 0) scales[blockIdx.x] = result;
}

// The numerator splat over one assignment's patch pixels, from the tile's dense counts.
extern "C" __global__ void patch_numerator(GRID_ARGS, PATCH_ARGS, const float *counts,
                                           const float *backgrounds, const Row *rows,
                                           const Assignment *assigned, float *volume) {
    GRID;
    PATCHES;
    Assignment a = assigned[blockIdx.x];
    Row row = rows[a.row];
    uint64_t base = uint64_t(a.row) * grid.pixels;
    for_patch_pixels(grid, patches, a.orientation, [&](bool valid, uint32_t i, const Stencil &s) {
        if (!valid) return;
        float k = counts[base + i];
        if (!(k > 0)) return;
        float fraction = row.scale / (backgrounds[base + i] + row.scale * gather(grid, s));
        splat(volume, s, a.probability * k * fraction);
    });
}

// The denominator splat over one exposed orientation's patch pixels.
extern "C" __global__ void patch_denominator(GRID_ARGS, PATCH_ARGS, const Exposure *exposures,
                                             const uint32_t *masked_pixels,
                                             const double *masked_values, float *volume) {
    GRID;
    PATCHES;
    Exposure e = exposures[blockIdx.x];
    for_patch_pixels(grid, patches, e.orientation, [&](bool valid, uint32_t i, const Stencil &s) {
        if (!valid) return;
        uint32_t lo = e.mask_begin, hi = e.mask_end;
        while (lo < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            if (masked_pixels[mid] < i) lo = mid + 1;
            else hi = mid;
        }
        double masked = lo < e.mask_end && masked_pixels[lo] == i ? masked_values[lo] : 0.;
        float weight = float(fmax(0., e.total - masked));
        if (weight > 0) splat(volume, s, grid.correction[i] * weight);
    });
}

// Constrain the device-to-host copy to retained probabilities across the tile.
extern "C" __global__ void compact(const Row *rows, const uint32_t *lengths,
                                   const Probability *pruned, Probability *packed) {
    unsigned offset = 0;
    for (unsigned r = 0; r < blockIdx.x; ++r) offset += lengths[r];
    for (unsigned k = threadIdx.x; k < lengths[blockIdx.x]; k += threads)
        packed[offset + k] = pruned[rows[blockIdx.x].pair_begin + k];
}

// ---------------------------------------------------------------------------------------
// The matrix screen (screen.rs, packet 13). Per frame, D = K/b − c over unmasked pixels
// (−c without a photon, 0 when masked) and Y = K/b², so that A − S = Σ W·D and
// B = Σ W²·Y are matrix products of bf16 tiles with f32 accumulation (cuBLAS). D is formed
// in f32 before rounding: A and S nearly cancel without Bragg signal.

__device__ uint16_t bf16_bits(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    return *reinterpret_cast<uint16_t *>(&b);
}

// D = −c over every pixel of rows [0, gridDim.y), Y = 0; row-major [row][pixel].
extern "C" __global__ void screen_init(const float *correction, uint32_t pixels, uint16_t *d,
                                       uint16_t *y) {
    uint64_t base = uint64_t(blockIdx.y) * pixels;
    for (uint32_t i = blockIdx.x * threads + threadIdx.x; i < pixels; i += gridDim.x * threads) {
        d[base + i] = bf16_bits(-correction[i]);
        y[base + i] = 0;
    }
}

// Masked pixels to 0 and photon pixels to K/b − c, K/b² (K clipped at `clip`), for row
// `first + blockIdx.x`.
// Photon lists exclude masked pixels, so the two writes never meet.
extern "C" __global__ void screen_scatter(const Photon *photons, const uint32_t *masks,
                                          const Row *rows, const float *correction,
                                          uint32_t pixels, uint32_t first, float clip,
                                          uint16_t *d, uint16_t *y) {
    Row row = rows[blockIdx.x];
    uint64_t base = uint64_t(first + blockIdx.x) * pixels;
    for (uint32_t k = row.mask_begin + threadIdx.x; k < row.mask_end; k += threads)
        d[base + masks[k]] = 0;
    for (uint32_t k = row.photon_begin + threadIdx.x; k < row.photon_end; k += threads) {
        Photon p = photons[k];
        float x = fminf(p.count, clip) / p.background;
        d[base + p.pixel] = bf16_bits(x - correction[p.pixel]);
        y[base + p.pixel] = bf16_bits(x / p.background);
    }
}

// W and W² of orientations first + blockIdx.y, row-major [orientation][pixel], in bf16.
extern "C" __global__ void screen_w(GRID_ARGS, uint32_t first, uint16_t *w, uint16_t *w2) {
    GRID;
    uint32_t j = first + blockIdx.y;
    uint64_t base = uint64_t(blockIdx.y) * grid.pixels;
    for (uint32_t i = blockIdx.x * threads + threadIdx.x; i < grid.pixels;
         i += gridDim.x * threads) {
        float v = sample(grid, j, i);
        w[base + i] = bf16_bits(v);
        w2[base + i] = bf16_bits(v * v);
    }
}

constexpr uint32_t screen_capacity = 4096;

// Keep frame blockIdx.x's best `top` orientations. Scores of this tile's `count`
// orientations (from `first`) above the frame's threshold join its buffer; when it holds
// more than `top`, a bitonic sort (score descending, index ascending) keeps the best and
// raises the threshold. The caller keeps count ≤ capacity − top. With count 0 it only
// compacts.
extern "C" __global__ void screen_select(const float *difference, const float *quadratic,
                                         uint32_t ld, const double *log_weight, uint32_t first,
                                         uint32_t count, uint32_t top, float *best_score,
                                         uint32_t *best_index, uint32_t *best_count,
                                         float *threshold) {
    __shared__ float score[screen_capacity];
    __shared__ uint32_t index[screen_capacity];
    __shared__ uint32_t n;
    uint32_t k = blockIdx.x;
    float t = threshold[k];
    float *scores = best_score + uint64_t(k) * screen_capacity;
    uint32_t *indices = best_index + uint64_t(k) * screen_capacity;
    if (threadIdx.x == 0) n = best_count[k];
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < count; j += threads) {
        double a = difference[uint64_t(k) * ld + j];
        double b = quadratic[uint64_t(k) * ld + j];
        double s = log_weight[first + j];
        if (a > 0 && b > 0) s += a * a / (2 * b);
        float value = float(s);
        if (value > t) {
            uint32_t slot = atomicAdd(&n, 1u);
            scores[slot] = value;
            indices[slot] = first + j;
        }
    }
    __syncthreads();
    uint32_t total = n;
    if (total > top) {
        for (uint32_t m = threadIdx.x; m < screen_capacity; m += threads) {
            score[m] = m < total ? scores[m] : -INFINITY;
            index[m] = m < total ? indices[m] : 0xffffffffu;
        }
        __syncthreads();
        // Descending by score, then ascending by index.
        for (uint32_t size = 2; size <= screen_capacity; size *= 2) {
            for (uint32_t stride = size / 2; stride > 0; stride /= 2) {
                for (uint32_t m = threadIdx.x; m < screen_capacity; m += threads) {
                    uint32_t other = m ^ stride;
                    if (other > m) {
                        bool before = score[m] > score[other] ||
                                      (score[m] == score[other] && index[m] < index[other]);
                        bool descending = (m & size) == 0;
                        if (before != descending) {
                            float s = score[m];
                            score[m] = score[other];
                            score[other] = s;
                            uint32_t i = index[m];
                            index[m] = index[other];
                            index[other] = i;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t m = threadIdx.x; m < top; m += threads) {
            scores[m] = score[m];
            indices[m] = index[m];
        }
        if (threadIdx.x == 0) {
            best_count[k] = top;
            threshold[k] = score[top - 1];
        }
    } else if (threadIdx.x == 0) {
        best_count[k] = total;
    }
}
