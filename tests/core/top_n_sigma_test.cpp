// No model or device required. Exercise the same row statistic and prefix cut as the device samplers.
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/top_n_sigma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

int main() {
    int bad = 0;
    float arg = 0;
    if (!strata::top_n_sigma::parse("1.75", arg) || arg != 1.75f) ++bad;
    for (const char* text : {"", "nan", "inf", "1e60", "2.0junk"})
        if (strata::top_n_sigma::parse(text, arg)) ++bad;
    auto check = [&](const char* name, const std::vector<float>& row, float n, int k, int expected) {
        std::vector<int> order(row.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return row[a] > row[b]; });
        const int got = strata::top_n_sigma::keep_indexed(row.data(), (int) row.size(), order.data(), k, n);
        if (got != expected) {
            std::fprintf(stderr, "%s: kept %d, expected %d\n", name, got, expected);
            ++bad;
        }
    };

    // llama.cpp tests/test-sampling.cpp: only 0.3 and 0.4 survive n=1, both other settings keep all four.
    const std::vector<float> lp = {std::log(0.1f), std::log(0.2f), std::log(0.3f), std::log(0.4f)};
    check("default off", lp, strata::kernels::SamplerParams{}.top_n_sigma, 4, 4);
    check("zero is not greedy", lp, 0, 4, 4);
    check("one sigma", lp, 1, 4, 2);
    check("three sigma", lp, 3, 4, 4);
    check("empty", {}, 1, 0, 0);
    check("singleton", {-5}, 1, 1, 1);
    check("no valid logits", {-INFINITY, -INFINITY}, 1, 2, 2);
    check("only one valid logit", {-INFINITY, -5, -INFINITY}, 1, 3, 1);
    check("zero variance", {4, 4, 4}, 0.1f, 3, 3);
    check("tied maxima", {2, -1, 2}, 0.1f, 3, 2);
    check("population, not sample", {0, 2, 1}, 1, 3, 1);
    check("strict cutoff", {0, -INFINITY, 2, -INFINITY}, 2, 4, 2);
    check("fractional n", {0, -INFINITY, 2, -INFINITY}, 1.9f, 4, 1);
    check("full row before top_k", {1, -12, 2}, 1, 2, 2);
    check("large common offset", {10000, 10003, 10002, 10001}, 1, 4, 2);
    return bad != 0;
}
