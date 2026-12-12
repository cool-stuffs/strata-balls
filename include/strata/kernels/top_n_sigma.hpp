// Top-n-sigma, as in llama.cpp's llama_sampler_top_n_sigma_apply.
#pragma once

#include <cmath>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SIGMA_HD __host__ __device__
#else
#define STRATA_SIGMA_HD
#endif

namespace strata::top_n_sigma {

// Both llama.cpp spellings take a finite float. Do not treat a malformed argument as "off".
inline bool parse(const char* arg, float& n) {
    char* end = nullptr;
    n = std::strtof(arg, &end);
    return end != arg && *end == '\0' && std::isfinite(n);
}

// N times the population standard deviation of the ENTIRE row after bias and penalties.
// Each worker reads its slice twice; sum broadcasts a row-wide sum (identity on the CPU).
// Use centered differences, not E[x^2] - E[x]^2, and don't count masked tokens as zeros.
template<class Score, class Sum>
STRATA_SIGMA_HD inline float width(float n, int size, int first, int stride, Score score, Sum sum) {
    if (n <= 0.0f || size <= 1) return INFINITY;
    float total = 0.0f;
    int count = 0;
    for (int i = first; i < size; i += stride) {
        const float x = score(i);
        if (x == -INFINITY) continue;
        total += x;
        ++count;
    }
    count = sum(count);
    if (count == 0) return INFINITY;
    const float mean = sum(total) / count;
    float squares = 0.0f;
    for (int i = first; i < size; i += stride) {
        const float x = score(i);
        if (x == -INFINITY) continue;
        const float d = x - mean;
        squares = fmaf(d, d, squares);
    }
    return n * sqrtf(sum(squares) / count);
}

// Masking x < max - N*sigma before top_k is equivalent to trimming this sorted prefix
// before top_p. The maximum is already first, equality survives, and no logits are mutated.
STRATA_SIGMA_HD inline int keep(const float* scores, int k, float span, const int* ids = nullptr) {
    if (k <= 1) return k;
    const float cutoff = scores[ids ? ids[0] : 0] - span;
    while (k > 1 && scores[ids ? ids[k - 1] : k - 1] < cutoff) --k;
    return k;
}

// Qwen3.6's host sampler sorts token IDs, not the logits.
STRATA_SIGMA_HD inline int keep_indexed(const float* logits, int size, const int* ids, int k, float n) {
    if (n <= 0.0f || k <= 1) return k;
    const float span = width(n, size, 0, 1, [=](int i) { return logits[i]; }, [](auto x) { return x; });
    return keep(logits, k, span, ids);
}

}  // namespace strata::top_n_sigma

#undef STRATA_SIGMA_HD
