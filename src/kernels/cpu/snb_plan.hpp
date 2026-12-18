#pragma once
#include <algorithm>
#include <cstdint>
// Only the host writes the cut points, before begin_batch releases its epoch.
namespace snbplan {
template <class Job> inline bool split(int *cuts, int tasks, int per, const Job *jobs, int nb, int flags = 0) {
    if (tasks <= 1 || tasks > 256 || per < 16 || nb < 1 || nb > 96 || per > 65536 || per * nb < tasks)
        return false;
    int w[96], total = 0;
    bool mixed = false;
    for (int i = 0; i < nb; i++) {
        // Paired rows share some weight decode; don't count them as two independent GEMVs.
        const int n = jobs[i].nt;
        if (n <= 0 || n > 128)
            return false;
        w[i] = 10 * n - 3 * (n / 2);
        total += w[i];
        mixed |= w[i] != w[0];
    }
    if (!mixed && !(flags & 10))
        return false;
    const int rows = per * nb;
    const int align = (flags & 8) && rows >= tasks * 16 ? 16 : rows >= tasks * 64 ? 16 : rows >= tasks * 16 ? 4 : 1;
    int e = 0, prior = 0;
    cuts[0] = 0;
    cuts[tasks] = rows;
    for (int j = 1; j < tasks; j++) {
        int64_t target = int64_t(j) * total * per / tasks;
        // Front-load work; small final claims limit the impact of a slow SMT sibling.
        if (flags & 2) target += int64_t(total)*per*j*(tasks-j)/(3LL*tasks*tasks);
        while (e + 1 < nb && target >= int64_t(prior + w[e]) * per) {
            prior += w[e++];
        }
        int raw = e * per + int((target - int64_t(prior) * per + w[e] / 2) / w[e]);
        int pos = ((raw + align / 2) / align) * align;
        cuts[j] = std::clamp(pos, cuts[j - 1] + 1, rows - (tasks - j));
    }
    return true;
}
} // namespace snbplan
