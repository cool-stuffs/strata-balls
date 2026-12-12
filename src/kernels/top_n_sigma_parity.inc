// Shared by the CUDA/HIP and SYCL parity tests. The expected survivors below are analytical, not
// computed by the production sigma helper. The existing reference draws from exactly that prefix.
int top_n_sigma_parity() {
    constexpr int rows = 48, nv = 4097; // two split blocks; only four unmasked logits
    int bad = 0;
    for (float n : {0.0f, 1.0f}) for (float top_p : {1.0f, 0.65f}) {
        strata::kernels::SamplerParams p;
        p.top_k = 3; p.top_p = top_p; p.top_n_sigma = n; p.seed = 123; p.temperature = 1.25f;
        p.penalty_last_n = 1; p.penalty_present = 2.0f;
        std::vector<int> hist, want;
        std::vector<float> logits;
        for (int t = 0; t < rows; ++t) {
            // Four finite entries amid 4,093 masked values exercise the whole-row population statistic.
            // The penalty changes 0 to -2 in row 1; sigma must be measured after that adjustment.
            // Filtering precedes top_k=3 and top_p=.65; disabled n=0 leaves the ordinary chain intact.
            std::vector<float> row(nv, -INFINITY);
            row[0] = 3; row[nv - 1] = 2; row[1] = 1; row[2] = t % 3 == 2 ? 1 : 0;
            const int last = t % 3 == 1 ? 0 : -1;
            hist.push_back(nv - 1); // outside the penalty window
            hist.push_back(last);
            logits.insert(logits.end(), row.begin(), row.end());
            want.push_back(sampled_reference(row, {last}, p, t));
        }
        bad += run(n > 0 ? "top_n_sigma before top_k / top_p" : "top_n_sigma=0 (off)",
                   logits, rows, p, want, hist, 2);
    }
    return bad;
}
