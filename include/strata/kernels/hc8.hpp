#pragma once
#include <cstdint>
namespace hc8 {
extern bool enabled;
bool load(const char*,uint64_t&);
void project(float*,int,int,void*);
}
namespace nv8 {
inline bool active=false;
bool init_write();
bool init_read();
}
namespace strata::kernels { bool nv8_check(); }
