#pragma once

#include "strata/kernels/top_n_sigma.hpp"
#include <cuda_runtime.h>

namespace strata::top_n_sigma {

// All sampling blocks have a whole number of 32-lane warps. Each warp reduces the same
// partials so every lane gets the same cutoff. Finish reading before reusing shared storage.
struct BlockSum {
    template<class T>
    __device__ __forceinline__ T operator()(T x) const {
        __shared__ T partial[32];
        const int lane = threadIdx.x & 31;
        for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
        if (!lane) partial[threadIdx.x >> 5] = x;
        __syncthreads();
        x = lane < (int) (blockDim.x >> 5) ? partial[lane] : T(0);
        __syncthreads();
        for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
        return __shfl_sync(0xffffffffu, x, 0);
    }
};

template<class Score>
__device__ __forceinline__ float block_width(float n, int size, Score score) {
    return width(n, size, threadIdx.x, blockDim.x, score, BlockSum{});
}

}  // namespace strata::top_n_sigma
