#pragma once
#include <cmath>
#include <vector>
// Sandy Bridge: packed K-quants, no transformed weight cache. Native ggml AVX lane order.
#include "ggml-cpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <mutex>
namespace snbk {
using B = uint8_t;
using V = __m128i;
#define SNB_INLINE inline __attribute__((always_inline, target("avx,ssse3,sse4.1")))
#define SNB_FN __attribute__((target("avx,ssse3,sse4.1")))
// Generated once via ggml to preserve fp16 subnormal handling on non-F16C CPUs.
alignas(64) inline float half[65536];
inline void init_table() {
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i < 65536; i++)
            half[i] = ggml_fp16_to_fp32((ggml_fp16_t)i);
    });
}
SNB_INLINE float h(const B *p) {
    uint16_t k;
    std::memcpy(&k, p, 2);
    return half[k];
}
SNB_INLINE float fp(const B *p) {
    float f;
    std::memcpy(&f, p, 4);
    return f;
}
SNB_INLINE V load(const B *p) { return _mm_loadu_si128((const V *)p); }
SNB_INLINE float reduce(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}
SNB_INLINE int total(V x) {
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_srli_si128(x, 4)));
}
template <int I> SNB_INLINE V spread(V s) { return _mm_shuffle_epi8(s, _mm_set1_epi16(0x0100 + I * 0x0202)); }
template <int Shift> SNB_INLINE V bitpos(V v) {
    if constexpr (Shift > 0)
        return _mm_slli_epi16(v, Shift);
    else if constexpr (Shift < 0)
        return _mm_srli_epi16(v, -Shift);
    else
        return v;
}
// Two tokens share unpacking, scales and weight reads. 31*128*2 and 63*128*2 fit i16.
template <int NT> struct Partial {
    V lo[NT], hi[NT];
};
template <int NT, int offset> SNB_INLINE void step(Partial<NT> &a, V bits, V scale, const B *const *y) {
    for (int t = 0; t < NT; t++) {
        V &sum = (offset & 16) ? a.hi[t] : a.lo[t];
        sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_maddubs_epi16(bits, load(y[t] + 4 + offset)), scale));
    }
}
template <int NT, int J> SNB_INLINE void q5(Partial<NT> &a, const B *x, const B *const *y, V scales, V h0, V h1) {
    constexpr int k = J * 64;
    V l = load(x + 48 + J * 32), r = load(x + 64 + J * 32), mask = _mm_set1_epi8(15), top = _mm_set1_epi8(16);
    V s0 = spread<2 * J>(scales), s1 = spread<2 * J + 1>(scales);
    step<NT, k>(a, _mm_or_si128(_mm_and_si128(l, mask), _mm_and_si128(bitpos<4 - 2 * J>(h0), top)), s0, y);
    step<NT, k + 16>(a, _mm_or_si128(_mm_and_si128(r, mask), _mm_and_si128(bitpos<4 - 2 * J>(h1), top)), s0, y);
    step<NT, k + 32>(
        a, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l, 4), mask), _mm_and_si128(bitpos<3 - 2 * J>(h0), top)), s1,
        y);
    step<NT, k + 48>(
        a, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r, 4), mask), _mm_and_si128(bitpos<3 - 2 * J>(h1), top)), s1,
        y);
}
template <int NT, int J, int K> SNB_INLINE void q6(Partial<NT> &a, const B *x, const B *const *y, V scales) {
    V l = load(x + 64 * J + 16 * K), b = load(x + 128 + 32 * J + 16 * (K % 2));
    V lo = _mm_or_si128(_mm_and_si128(l, _mm_set1_epi8(15)),
                        _mm_and_si128(bitpos<4 - 2 * (K / 2)>(b), _mm_set1_epi8(48)));
    V hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l, 4), _mm_set1_epi8(15)),
                        _mm_and_si128(bitpos<-2 * (K / 2)>(b), _mm_set1_epi8(48)));
    step<NT, 128 * J + 16 * K>(a, lo, spread<K>(scales), y);
    step<NT, 128 * J + 16 * K + 64>(a, hi, spread<K + 4>(scales), y);
}
template <int Q, int NT> SNB_FN inline void dot(const B *x, const void *const *act, int n, float *out) {
    __m256 sum[NT];
    float correction[NT] = {};
    const B *y[NT];
    for (int t = 0; t < NT; t++) {
        y[t] = (const B *)act[t];
        sum[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < n; i += 256, x += Q == 5 ? 176 : 210) {
        Partial<NT> a{};
        float d;
        if constexpr (Q == 5) {
            d = h(x);
            float dm = h(x + 2);
            // 12 scale bytes -> 8 unsigned scales and 8 minima, avoiding scalar bit extraction.
            V u = load(x + 4), v = _mm_srli_si128(u, 8);
            V upper = _mm_or_si128(_mm_and_si128(_mm_unpacklo_epi32(v, _mm_srli_epi16(v, 4)), _mm_set1_epi8(15)),
                                   _mm_and_si128(_mm_srli_epi16(u, 2), _mm_set1_epi8(48)));
            V z = _mm_unpacklo_epi32(_mm_and_si128(u, _mm_set1_epi8(63)), upper);
            V scale = _mm_cvtepu8_epi16(z), mins = _mm_cvtepu8_epi16(_mm_srli_si128(z, 8));
            for (int t = 0; t < NT; t++) {
                V pairs = _mm_hadd_epi16(load(y[t] + 260), load(y[t] + 276));
                correction[t] += (-fp(y[t]) * dm) * float(total(_mm_madd_epi16(mins, pairs)));
            }
            V h0 = load(x + 16), h1 = load(x + 32);
            q5<NT, 0>(a, x, y, scale, h0, h1);
            q5<NT, 1>(a, x, y, scale, h0, h1);
            q5<NT, 2>(a, x, y, scale, h0, h1);
            q5<NT, 3>(a, x, y, scale, h0, h1);
        } else {
            d = h(x + 208);
            V s = load(x + 192), u = _mm_cvtepi8_epi16(s), v = _mm_cvtepi8_epi16(_mm_srli_si128(s, 8));
            for (int t = 0; t < NT; t++) {
                a.lo[t] = _mm_slli_epi32(_mm_madd_epi16(load(y[t] + 260), u), 5);
                a.hi[t] = _mm_slli_epi32(_mm_madd_epi16(load(y[t] + 276), v), 5);
                a.lo[t] = _mm_sub_epi32(_mm_setzero_si128(), a.lo[t]);
                a.hi[t] = _mm_sub_epi32(_mm_setzero_si128(), a.hi[t]);
            }
            q6<NT, 0, 0>(a, x, y, u);
            q6<NT, 0, 1>(a, x, y, u);
            q6<NT, 0, 2>(a, x, y, u);
            q6<NT, 0, 3>(a, x, y, u);
            q6<NT, 1, 0>(a, x, y, v);
            q6<NT, 1, 1>(a, x, y, v);
            q6<NT, 1, 2>(a, x, y, v);
            q6<NT, 1, 3>(a, x, y, v);
        }
        for (int t = 0; t < NT; t++) {
            __m256i z = _mm256_insertf128_si256(_mm256_castsi128_si256(a.lo[t]), a.hi[t], 1);
            sum[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(fp(y[t]) * d), _mm256_cvtepi32_ps(z)), sum[t]);
            y[t] += 292;
        }
    }
    for (int t = 0; t < NT; t++) {
        out[t] = reduce(sum[t]);
        if constexpr (Q == 5)
            out[t] += correction[t];
    }
}
// Specialize the hot singleton shapes only. Quantized activation data stay untouched.
// Precompute Q8_K metadata once for a whole output slice, not once per weight row.
struct Prepared { V bs[8]; float d[8]; };
template<int Q> SNB_INLINE void prepare(Prepared& a, const B* y){
    for(int k=0;k<(Q==5?8:2);++k,y+=292){
        a.d[k]=fp(y);
        V u=load(y+260),v=load(y+276);
        if constexpr(Q==5) a.bs[k]=_mm_hadd_epi16(u,v);
        else {a.bs[2*k]=u;a.bs[2*k+1]=v;}
    }
}
template<int Q,bool Packed=false> SNB_INLINE float fixed_dot(const B*x,const B* y,const Prepared& a){
    __m256 acc=_mm256_setzero_ps();float corr=0;
    for(int k=0;k<(Q==5?8:2);++k,x+=Q==5?176:210,y+=Packed?256:292){
        const B* py[]={y};Partial<1> v{};
        if constexpr(Q==5){
            V z=load(x+4),t=_mm_srli_si128(z,8);
            V hi=_mm_or_si128(_mm_and_si128(_mm_unpacklo_epi32(t,_mm_srli_epi16(t,4)),_mm_set1_epi8(15)),_mm_and_si128(_mm_srli_epi16(z,2),_mm_set1_epi8(48)));
            V both=_mm_unpacklo_epi32(_mm_and_si128(z,_mm_set1_epi8(63)),hi);
            V scales=_mm_cvtepu8_epi16(both),mins=_mm_cvtepu8_epi16(_mm_srli_si128(both,8));
            corr+=(-a.d[k]*h(x+2))*float(total(_mm_madd_epi16(mins,a.bs[k])));
            V l=load(x+16),r=load(x+32);
            q5<1,0>(v,x,py,scales,l,r);q5<1,1>(v,x,py,scales,l,r);
            q5<1,2>(v,x,py,scales,l,r);q5<1,3>(v,x,py,scales,l,r);
        }else{
            V scales=load(x+192),u=_mm_cvtepi8_epi16(scales),w=_mm_cvtepi8_epi16(_mm_srli_si128(scales,8));
            q6<1,0,0>(v,x,py,u);q6<1,0,1>(v,x,py,u);q6<1,0,2>(v,x,py,u);q6<1,0,3>(v,x,py,u);
            q6<1,1,0>(v,x,py,w);q6<1,1,1>(v,x,py,w);q6<1,1,2>(v,x,py,w);q6<1,1,3>(v,x,py,w);
            v.lo[0]=_mm_sub_epi32(v.lo[0],_mm_slli_epi32(_mm_madd_epi16(a.bs[2*k],u),5));
            v.hi[0]=_mm_sub_epi32(v.hi[0],_mm_slli_epi32(_mm_madd_epi16(a.bs[2*k+1],w),5));
        }
        auto z=_mm256_insertf128_si256(_mm256_castsi128_si256(v.lo[0]),v.hi[0],1);
        acc=_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(a.d[k]*h(x+(Q==5?0:208))),_mm256_cvtepi32_ps(z)),acc);
    }
    if constexpr(Q==5)return reduce(acc)+corr;
    return reduce(acc);
}
template<int Q,int Tile,bool Packed=false> SNB_FN inline void single(const B*base,size_t up,const void*act,float*out,int first,int last){
    const auto*y=(const B*)act;Prepared a;prepare<Q>(a,y);
    alignas(64) B compact[64+(Q==5?2048:512)];
    if constexpr(Packed){
        for(int b=0;b<(Q==5?8:2);++b) std::memcpy(compact+64+b*256,y+4+b*292,256);
        y=compact+60; // step() addresses payload at +4
    }
    constexpr int stride=Q==5?1408:420;
    int r=first;
    for(;r+Tile<=last;r+=Tile){
        float g[Tile],u[Tile];
        for(int j=0;j<Tile;j++)g[j]=fixed_dot<Q,Packed>(base+size_t(r+j)*stride,y,a);
        if constexpr(Q==5)for(int j=0;j<Tile;j++)u[j]=fixed_dot<Q,Packed>(base+up+size_t(r+j)*stride,y,a);
        for(int j=0;j<Tile;j++){
            if constexpr(Q==5)out[r+j]=(g[j]/(1.f+std::exp(-g[j])))*u[j];
            else out[r+j]=g[j];
        }
    }
    for(;r<last;r++){
        auto x=base+size_t(r)*stride;float g=fixed_dot<Q,Packed>(x,y,a);
        if constexpr(Q==5)out[r]=(g/(1.f+std::exp(-g)))*fixed_dot<Q,Packed>(x+up,y,a);
        else out[r]=g;
    }
}
// 0 = stock, auto = require 3% median win, 1 = use every passing candidate.
inline int mode() {
    static const int m = []() {
        const char *v = std::getenv("STRATA_SNB_K");
        return !v ? 0 : !std::strcmp(v, "auto") ? 2 : !std::strcmp(v, "1") ? 1 : 0;
    }();
    return m;
}
inline std::atomic<int> table[2][15]{};
inline int type(int q) { return q == GGML_TYPE_Q5_K ? 5 : q == GGML_TYPE_Q6_K ? 6 : 0; }
inline bool fits(int q, int n, size_t stride) {
    return q && n > 0 && n % 256 == 0 && n <= 14 * 256 && stride == (size_t)(n / 256) * (q == 5 ? 176 : 210);
}
using Fn = void (*)(const B *, const void *const *, int, float *);
inline int calibrate(int q, int n, ggml_vec_dot_t ref, int rounds = 1) {
    init_table();
    const int stride = n / 256 * (q == 5 ? 176 : 210);
    constexpr int rows = 128;
    std::vector<B> w(rows * stride);
    alignas(64) B y[2][4096];
    const void *act[] = {y[0], y[1]};
    uint32_t rng = 0xe2352;
    auto rnd = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    auto fill = [&]() {
        for (auto &b : w)
            b = (B)rnd();
        for (int off = 0; off < (int)w.size(); off += q == 5 ? 176 : 210) {
            auto halfval = [&](int j) {
                uint16_t v = uint16_t((rnd() % 0x3c00) | (rnd() & 0x8000));
                std::memcpy(w.data() + off + j, &v, 2);
            };
            if (q == 5) {
                halfval(0);
                halfval(2);
            } else
                halfval(208);
        }
        for (auto &buf : y)
            for (int i = 0; i < n / 256; i++) {
                B *p = buf + i * 292;
                float d = ((int)(rnd() % 2001) - 1000) * .00001f;
                std::memcpy(p, &d, 4);
                for (int k = 0; k < 16; k++) {
                    int16_t sum = 0;
                    for (int j = 0; j < 16; j++) {
                        int v = int(rnd() & 255) - 128;
                        sum += v;
                        p[4 + 16 * k + j] = B(v);
                    }
                    std::memcpy(p + 260 + 2 * k, &sum, 2);
                }
            }
    };
    int mask = 0;
    for (int nt = 1; nt <= 2; nt++) {
        Fn fn = q == 5 ? (nt == 1 ? dot<5, 1> : dot<5, 2>) : (nt == 1 ? dot<6, 1> : dot<6, 2>);
        float stock[rows][2]{}, fast[rows][2]{};
        auto run = [&](bool use) {
            for (int i = 0; i < rows; i++) {
                const B *r = w.data() + i * stride;
                if (use)
                    fn(r, act, n, fast[i]);
                else
                    for (int t = 0; t < nt; t++)
                        ref(n, &stock[i][t], 0, r, 0, act[t], 0, 1);
            }
        };
        bool ok = true;
        for (int loop = 0; loop < rounds; loop++) {
            fill();
            run(false);
            run(true);
            if (std::memcmp(stock, fast, sizeof stock)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            std::fprintf(stderr, "SNB Q%d_K N=%d nt=%d mismatch: fallback\n", q, n, nt);
            continue;
        }
        double ratios[9];
        using Clock = std::chrono::steady_clock;
        auto timeit = [&](bool use) {
            auto a = Clock::now();
            for (int loop = 0; loop < 5; loop++) {
                run(use);
                __asm__ __volatile__("" : : "r"(stock), "r"(fast) : "memory");
            }
            return double(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - a).count());
        };
        for (int k = 0; k < 9; k++) {
            auto first = timeit(k % 2), second = timeit(!(k % 2));
            ratios[k] = (k % 2) ? second / first : first / second;
        }
        std::sort(ratios, ratios + 9);
        bool take = mode() == 1 || ratios[4] >= 1.03;
        if (take)
            mask |= nt;
        std::fprintf(stderr, "SNB Q%d_K N=%d nt=%d exact=%d median=%.3fx %s\n", q, n, nt, rounds * rows * nt,
                     ratios[4], take ? "enabled" : "stock");
    }
    return mask;
}
inline int choose_tile(int q,int n,int mask,ggml_vec_dot_t ref);
template<int Q> inline int tune6(int mask,ggml_vec_dot_t ref);
inline void setup(int id, int act, int n, size_t stride) {
    int q = type(id);
    if (!mode() || act != GGML_TYPE_Q8_K || !fits(q, n, stride))
        return;
    auto &x = table[q - 5][n / 256];
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (x.load())
        return;
    auto traits = ggml_get_type_traits_cpu((ggml_type)id);
    if (traits && traits->vec_dot){
        const int mask=calibrate(q,n,traits->vec_dot);
        const char* v=std::getenv("STRATA_SNB_V2");
        const int tile=v && !std::strcmp(v,"1") ? choose_tile(q,n,mask,traits->vec_dot):0;
        int choice=mask|(tile<<3);
        const char* v6=std::getenv("STRATA_SNB_KERNEL6");
        if(v6 && !std::strcmp(v6,"auto") && n==(q==5?2048:512) && (mask&2))
            choice|=q==5?tune6<5>(choice,traits->vec_dot):tune6<6>(choice,traits->vec_dot);
        x.store(4|choice,std::memory_order_release);
    }
}
inline int select(int id, int act, int n, size_t stride) {
    int q = type(id);
    return mode() && act == GGML_TYPE_Q8_K && fits(q, n, stride)
               ? table[q - 5][n / 256].load(std::memory_order_acquire) & ~4
               : 0;
}
template <int Q, bool GU>
SNB_FN inline void rows(const B *base, size_t stride, size_t up, int n, const void *const *act, int nt,
                        float *const *out, int r0, int r1, int mask, ggml_vec_dot_t ref) {
    if constexpr ((Q==5 && GU) || (Q==6 && !GU)){
        if(n==(Q==5?2048:512) && nt==1 && (mask&64) && r1-r0>=16){
            if constexpr(Q==5) single<5,4,true>(base,up,act[0],out[0],r0,r1);
            else single<6,1,true>(base,up,act[0],out[0],r0,r1);
            return;
        }
        if((nt==3 && (mask&128)) || (nt==4 && (mask&256))){
            for(int r=r0;r<r1;++r){
                const auto* x=base+size_t(r)*stride;
                float g[4],u[4];
                if(nt==3){dot<Q,3>(x,act,n,g);if constexpr(GU)dot<Q,3>(x+up,act,n,u);}
                else {dot<Q,4>(x,act,n,g);if constexpr(GU)dot<Q,4>(x+up,act,n,u);}
                for(int t=0;t<nt;++t){
                    if constexpr(GU)out[t][r]=(g[t]/(1.f+std::exp(-g[t])))*u[t];
                    else out[t][r]=g[t];
                }
            }
            return;
        }
        mask&=63;
        if(nt==1 && (mask>>3) && n==(Q==5?2048:512)){
            if((mask>>3)==1)single<Q,1>(base,up,act[0],out[0],r0,r1);
            else if((mask>>3)==2)single<Q,2>(base,up,act[0],out[0],r0,r1);
            else single<Q,4>(base,up,act[0],out[0],r0,r1);
            return;
        }
    }
    for (int r = r0; r < r1; r++) {
        const B *x = base + size_t(r) * stride;
        int t = 0;
        if (mask & 2)
            for (; t + 1 < nt; t += 2) {
                float g[2], u[2];
                dot<Q, 2>(x, act + t, n, g);
                if constexpr (GU)
                    dot<Q, 2>(x + up, act + t, n, u);
                for (int j = 0; j < 2; j++) {
                    if constexpr (GU)
                        out[t + j][r] = (g[j] / (1.f + std::exp(-g[j]))) * u[j];
                    else
                        out[t + j][r] = g[j];
                }
            }
        for (; t < nt; t++) {
            float g, u;
            if (mask & 1) {
                dot<Q, 1>(x, act + t, n, &g);
                if constexpr (GU)
                    dot<Q, 1>(x + up, act + t, n, &u);
            } else {
                ref(n, &g, 0, x, 0, act[t], 0, 1);
                if constexpr (GU)
                    ref(n, &u, 0, x + up, 0, act[t], 0, 1);
            }
            if constexpr (GU)
                out[t][r] = (g / (1.f + std::exp(-g))) * u;
            else
                out[t][r] = g;
        }
    }
}
// Compare whole Gate+Up/Down slices, including preparation and SiLU, with the v1 winner.
inline int choose_tile(int q,int n,int mask,ggml_vec_dot_t ref){
    if(n!=(q==5?2048:512))return 0;
    constexpr int R=128; const size_t stride=q==5?1408:420,up=R*stride;
    std::vector<B>w(up*2);std::vector<float>f(n);alignas(64) B y[4096];const void*act[]={y};
    auto wt=ggml_get_type_traits(q==5?GGML_TYPE_Q5_K:GGML_TYPE_Q6_K);
    auto ac=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if(!wt || !wt->from_float_ref || !ac || !ac->from_float)return 0;
    uint32_t z=113;auto fill=[&](){for(auto&v:f){z=z*1664525u+1013904223u;v=float(int(z>>16)-32768)/262144.f;}};
    for(int r=0;r<2*R;r++){fill();wt->from_float_ref(f.data(),w.data()+r*stride,n);}
    fill();ac->from_float(f.data(),y,n);
    float expected[R],out[R];float*dest[]={out};
    for(int r=0;r<R;r++){
        float g,u;ref(n,&g,0,w.data()+r*stride,0,y,0,1);
        if(q==5){ref(n,&u,0,w.data()+up+r*stride,0,y,0,1);g=(g/(1.f+std::exp(-g)))*u;}
        expected[r]=g;
    }
    auto run=[&](int tile){
        for(int r=0;r<R;r+=32){
            if(q==5)rows<5,true>(w.data(),stride,up,n,act,1,dest,r,r+32,mask|(tile<<3),ref);
            else rows<6,false>(w.data(),stride,0,n,act,1,dest,r,r+32,mask|(tile<<3),ref);
        }
        __asm__ __volatile__("" : : "r"(out) : "memory");
    };
    double best=1.03;int pick=0;
    for(int tile:{1,2,4}){
        run(tile);if(std::memcmp(expected,out,sizeof(out))){std::fprintf(stderr,"SNB2 Q%d tile=%d mismatch, skipped\n",q,tile);continue;}
        auto timed=[&](int shape){auto a=std::chrono::steady_clock::now();for(int j=0;j<4;j++)run(shape);return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-a).count());};
        double ratio[9];for(int j=0;j<9;j++){double a=timed(j%2?tile:0),b=timed(j%2?0:tile);ratio[j]=j%2?b/a:a/b;}
        std::sort(ratio,ratio+9);if(ratio[4]>best){best=ratio[4];pick=tile;}
        std::fprintf(stderr,"SNB2 Q%d N=%d tile=%d vs v1 %.3fx\n",q,n,tile,ratio[4]);
    }
    std::fprintf(stderr,"SNB2 Q%d N=%d selected tile=%d (0=v1)\n",q,n,pick);return pick;
}
template<int Q> inline int tune6(int mask,ggml_vec_dot_t ref){
    constexpr int n=Q==5?2048:512,R=96,stride=Q==5?1408:420,up=R*stride;
    auto wt=ggml_get_type_traits(Q==5?GGML_TYPE_Q5_K:GGML_TYPE_Q6_K);
    auto ac=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if(!wt || !wt->from_float_ref || !ac || !ac->from_float)return 0;
    std::vector<B>w(up*2);std::vector<float>f(n);
    alignas(64) B y[4][4096];const void*act[4];float dst[4][R],gold[4][R];float* out[4];
    uint32_t z=77;auto fill=[&](){for(auto&v:f){z=z*1664525u+1013904223u;v=float(int(z>>16)-32768)/262144.f;}};
    for(int i=0;i<2*R;++i){fill();wt->from_float_ref(f.data(),w.data()+i*stride,n);}
    for(int t=0;t<4;++t){fill();ac->from_float(f.data(),y[t],n);act[t]=y[t];out[t]=dst[t];}
    int picked=0;
    for(int nt:{1,3,4}){
        const int bit=nt==1?64:nt==3?128:256;
        auto run=[&](int m){
            for(int r=0;r<R;r+=32)rows<Q,Q==5>(w.data(),stride,Q==5?up:0,n,act,nt,out,r,r+32,m,ref);
            __asm__ __volatile__("" : : "r"(dst) : "memory");
        };
        run(0);std::memcpy(gold,dst,nt*sizeof(dst[0]));run(mask|bit);
        if(std::memcmp(gold,dst,nt*sizeof(dst[0]))){std::fprintf(stderr,"SNB6 Q%d nt=%d REJECT\n",Q,nt);continue;}
        auto timeit=[&](int m){auto a=std::chrono::steady_clock::now();for(int j=0;j<3;++j)run(m);return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-a).count());};
        double ratio[9];for(int j=0;j<9;++j){double a=timeit(j%2?mask:mask|bit);double b=timeit(j%2?mask|bit:mask);ratio[j]=j%2?a/b:b/a;}
        std::sort(ratio,ratio+9);if(ratio[4]>=1.03)picked|=bit;
        std::fprintf(stderr,"SNB6 Q%d nt=%d exact median %.3fx %s\n",Q,nt,ratio[4],picked&bit?"enabled":"old");
    }
    return picked;
}
#undef SNB_FN
#undef SNB_INLINE
} // namespace snbk
