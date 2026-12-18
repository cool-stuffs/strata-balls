#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __linux__
#include <unistd.h>
#endif
namespace q4tr {
using I = std::int64_t;
using C = std::chrono::steady_clock;
inline I now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(C::now().time_since_epoch()).count(); }
template <class A> inline I ns(A a, A b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}
inline int mode() {
    static const int m = []() {
        auto p = std::getenv("STRATA_PROFILE");
        return !p ? 0 : (!std::strcmp(p, "deep") ? 2 : (!std::strcmp(p, "1") ? 1 : 0));
    }();
    return m;
}
inline int every() {
    static const int e = []() {
        auto p = std::getenv("STRATA_PROFILE_EVERY");
        return p && std::atoi(p) > 0 ? std::atoi(p) : 8;
    }();
    return e;
}
struct Row {
    I win;
    int kind, t, l, g;
    I x[8];
};
static_assert(sizeof(Row) == 88, "trace layout");
struct Sink {
    std::FILE *f = nullptr;
    I bytes = 0, limit = 256LL << 20;
    Sink() {
#ifdef __linux__
        const char *dir = std::getenv("STRATA_PROFILE_DIR");
        char path[4096];
        if (std::snprintf(path, sizeof(path), "%s/q4-%ld.bin", dir ? dir : ".", (long)getpid()) >=
            (int)sizeof(path))
            return;
        f = std::fopen(path, "wbx");
        if (!f) {
            std::perror("Q4Trace: create new file");
            return;
        }
        std::fprintf(stderr, "Q4Trace: %s mode=%d every=%d\n", path, mode(), every());
#endif
    }
    void write(Row *p, int n) {
        if (!f)
            return;
        flockfile(f);
        if (bytes < limit) {
            if (std::fwrite(p, sizeof(Row), n, f) != (size_t)n || std::fflush(f)) {
                std::perror("Q4Trace write");
                bytes = limit;
            }
            bytes += n * sizeof(Row);
            if (bytes >= limit)
                std::fprintf(stderr, "Q4Trace capped at 256 MiB\n");
        }
        funlockfile(f);
    }
};
inline Sink &sink() {
    static Sink s;
    return s;
}
struct State {
    I win = 0;
    int t = 0, l = -1, g = 0, n = 0;
    bool sample = false;
    Row buf[512];
    void flush() {
        if (n) {
            sink().write(buf, n);
            n = 0;
        }
    }
    void put(int k, I a = 0, I b = 0, I c = 0, I d = 0, I e = 0, I f = 0, I h = 0, I j = 0) {
        if (n == 512)
            flush();
        buf[n++] = {win, k, t, l, g, {a, b, c, d, e, f, h, j}};
    }
};
inline State &state() {
    static thread_local State s;
    return s;
}
inline bool active() { return mode() && state().sample; }
struct Window {
    I old = 0;
    int ot = 0, ol = 0, og = 0;
    bool os = false;
    explicit Window(int t) {
        if (!mode())
            return;
        auto &s = state();
        static thread_local unsigned seq = 0;
        old = s.win;
        ot = s.t;
        ol = s.l;
        og = s.g;
        os = s.sample;
        s.t = t;
        s.l = -1;
        s.g = 0;
        s.sample = (seq++ % every() == 0);
        s.win = now();
    }
    ~Window() {
        if (!mode())
            return;
        auto &s = state();
        s.l = -1;
        s.g = 0;
        s.put(1, now() - s.win, s.sample);
        s.flush();
        s.win = old;
        s.t = ot;
        s.l = ol;
        s.g = og;
        s.sample = os;
    }
};
struct Span {
    int k, t;
    I a;
    Span(int kind, int tokens) : k(kind), t(tokens), a(mode() ? now() : 0) {}
    ~Span() {
        if (!a)
            return;
        I elapsed = now() - a;
        auto &s = state();
        if (s.win)
            s.put(k, elapsed);
        else {
            Row r{a, k, t, -1, 0, {elapsed}};
            sink().write(&r, 1);
        }
    }
};
} // namespace q4tr
