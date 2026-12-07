#include <stdint.h>
#include <cuda_runtime.h>

constexpr unsigned int threads = 128;

struct Grid {
    const float *values;
    const uint8_t *mask;
    const double *q;
    const double *rotations;
    const float *correction;
    double step;
    uint32_t side;
    uint32_t pixels;
};

#define GRID_ARGS const float *values, const uint8_t *mask, const double *q, \
    const double *rotations, const float *correction, double step, uint32_t side, uint32_t pixels
#define GRID Grid grid{values, mask, q, rotations, correction, step, side, pixels}

struct Stencil {
    uint32_t index[8];
    float weight[8];
};

__device__ bool stencil(Grid grid, uint32_t j, uint32_t i, Stencil &s) {
    const double *r = grid.rotations + 9ull * j;
    const double *q = grid.q + 3ull * i;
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
};

__device__ float lookup(Grid grid, const float *tomograms, uint32_t j, uint32_t i) {
    return tomograms ? tomograms[j * uint64_t(grid.pixels) + i] : sample(grid, j, i);
}

extern "C" __global__ void score(GRID_ARGS, const float *tomograms, const double *signal,
                                 const float *prior, const Photon *photons, const uint32_t *masks,
                                 const Row *rows, const Pair *pairs, double *scores) {
    GRID;
    Pair pair = pairs[blockIdx.x];
    uint32_t j = pair.orientation;
    Row row = rows[pair.row];
    double log_ratio = 0;
    for (uint32_t k = row.photon_begin + threadIdx.x; k < row.photon_end; k += threads) {
        Photon p = photons[k];
        float w = lookup(grid, tomograms, j, p.pixel);
        log_ratio += double(p.count * log1pf(row.scale * w / p.background));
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
        scores[blockIdx.x] = double(prior[j]) + photons_total - double(row.scale * integral);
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
    for (uint32_t k = row.photon_begin + threadIdx.x; k < row.photon_end; k += threads) {
        Photon p = photons[k];
        Stencil s;
        if (!stencil(grid, a.orientation, p.pixel, s)) continue;
        float fraction = row.scale / (p.background + row.scale * gather(grid, s));
        splat(volume, s, a.probability * p.count * fraction);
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

// Constrain the device-to-host copy to retained probabilities across the tile.
extern "C" __global__ void compact(const Row *rows, const uint32_t *lengths,
                                   const Probability *pruned, Probability *packed) {
    unsigned offset = 0;
    for (unsigned r = 0; r < blockIdx.x; ++r) offset += lengths[r];
    for (unsigned k = threadIdx.x; k < lengths[blockIdx.x]; k += threads)
        packed[offset + k] = pruned[rows[blockIdx.x].pair_begin + k];
}
