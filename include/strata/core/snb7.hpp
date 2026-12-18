#pragma once
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <string>
#include <thread>
namespace snb7 {
// Serial GEN only. No extra CUDA events and no filesystem activity inside a window.
inline std::atomic<int> pp{0},tg{0};
inline std::atomic<bool> measure{false};
inline std::atomic<long long> layers{0},cpu{0},stream{0},chunks{0},bulk{0},saved{0};
struct Profile {int p=0,t=0; long long id=0; std::string dir;};
inline Profile load(){
    Profile r; const char* d=std::getenv("STRATA_LAB_DIR");
    if(!d || !*d)return r;
    r.dir=d; long long until=0;int a=0,b=0;long long i=0;
    if(auto* f=std::fopen((r.dir+"/control").c_str(),"r")){
        const int fields=std::fscanf(f,"%lld %d %d %lld",&i,&a,&b,&until);std::fclose(f);
        if(fields==4 && i>=0 && a>=0 && a<=4 && b>=0 && b<=9 && (until==0 || until>=std::time(nullptr))){r.p=a;r.t=b;r.id=i;}
    }
    return r;
}
inline void pause(unsigned& n){
#if defined(__x86_64__) && defined(__GNUC__)
    if(++n%128){__builtin_ia32_pause();return;}
#endif
    std::this_thread::yield();
}
inline int budget(int t,int cap){return t==2||t==9?std::min(cap,12):t==3?std::min(cap,24):cap;}
inline float gain(int t,float base){return t==2||t==9?std::max(base,2.5f):t==3?std::max(base,2.f):base;}
template<class V> inline bool skip(const V& in,const V& out,float threshold){
    float hi=in.front().first,lo=out.front().first;
    for(const auto& x:in)hi=std::max(hi,x.first);
    for(const auto& x:out)lo=std::min(lo,x.first);
    return hi<lo+threshold;
}
inline double cutoff(double old,double rate){return std::clamp(old+std::clamp((0.65-rate)*0.36,-0.04,0.04),0.34,0.66);}
}
