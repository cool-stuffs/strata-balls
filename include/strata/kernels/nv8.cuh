#pragma once
#include <cuda_runtime.h>
namespace nv8 {
// Two independently scaled 16-value groups in the 18-byte q4 storage unit.
// Unsigned E4M3FN block scale; global multiplier fixed at 1.
__device__ __forceinline__ float scale(int s){
    return s<8 ? s*(1.0f/512) : __uint_as_float(((s>>3)+120u)<<23 | ((s&7u)<<20));
}
__device__ __forceinline__ int encode(float a){
    if(!(a>0))return 0;
    if(a>=448)return 126;
    if(a<0.015625f)return __float2int_rn(a*512);
    unsigned u=__float_as_uint(a);
    return int(((u+0x7ffffu+((u>>20)&1u))>>20)-960u);
}
__device__ __forceinline__ int code(float x){
    float a=fabsf(x);
    return (x<0?8:0) | (int(a>0.25f)+int(a>=0.75f)+int(a>1.25f)+int(a>=1.75f)+int(a>2.5f)+int(a>=3.5f)+int(a>5.f));
}
__device__ __forceinline__ float decode(unsigned c){
    unsigned i=c&7;
    float v=i<2 ? .5f*i : __uint_as_float(((i>>1)+126u)<<23 | ((i&1u)<<22));
    return (c&8)?-v:v;
}
template<class B> __device__ __forceinline__ float at(const B* b,int i){
    unsigned sh=(i>>4)*4;
    return decode(b->qs[i&15]>>sh)*scale((b->d>>(sh*2))&255);
}
}
