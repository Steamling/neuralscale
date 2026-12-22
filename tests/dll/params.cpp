// NVIDIA's parameters are a C++ object laid out the way Microsoft's compiler does it, so this
// part of the DLSS game has to be built for that, apart from the rest.
struct ID3D11Resource;
struct ID3D12Resource;
typedef unsigned NVSDK_NGX_Result;
#include "ngx_parameter.h"
#define EACH(X) X(ull, unsigned long long) X(f, float) X(d, double) X(ui, unsigned) X(i, int) X(dx11, ID3D11Resource *) X(dx12, ID3D12Resource *) X(ptr, void *)
#define X(n, t) \
    extern "C" void set_##n(NVSDK_NGX_Parameter *p, const char *name, t v) { p->Set(name, v); } \
    extern "C" unsigned get_##n(NVSDK_NGX_Parameter *p, const char *name, t *v) { return p->Get(name, v); }
EACH(X)
extern "C" void reset(NVSDK_NGX_Parameter *p) { p->Reset(); }
extern "C" int _fltused = 0;
