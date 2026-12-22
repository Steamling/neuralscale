// What the test games have in common: a Direct3D 11 and 12 device that are only good for finding
// the Vulkan underneath, the way vkd3d-proton and DXVK offer it, and a few textures.
#pragma once
#include <initializer_list>
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SAY(...) (printf(__VA_ARGS__), fflush(stdout))

template <typename T> T *from(HMODULE dll, const char *name) {
    void *f = (void *)GetProcAddress(dll, name);
    if (!f) { SAY("no %s\n", name); exit(1); }
    return (T *)f;
}
#define FROM(dll, name) from<decltype(name)>(dll, #name)

// ---- Vulkan handles, which like the real ones point at something that isn't code

static uint64_t vulkan_device[2] = {0x10aded040410aded, 1}, vulkan_gpu[2] = {0x10aded040410aded, 2}, vulkan_instance[2] = {0x10aded040410aded, 3};
static void *const COMMANDS = (void *)0xc0de;

// ---- COM objects

struct Object;
typedef HRESULT(WINAPI *Query)(Object *, const GUID *, void **);
struct Texture { uint32_t image, format, w, h; bool depth; };
struct Object { void **table; Texture texture; int count; };

static ULONG WINAPI retain(Object *o) { return ++o->count; }
static ULONG WINAPI release(Object *o) { return --o->count; }
static HRESULT WINAPI unexpected() { SAY("  a function nobody should call\n"); exit(1); }

extern void *dx12_interop_table[18], *dx11_interop_table[9], *dx11_surface_table[5];
static const GUID DX12_INTEROP = {0x902d8115, 0x59eb, 0x4406, {0x95, 0x18, 0xfe, 0x00, 0xf9, 0x91, 0xee, 0x65}};
static const GUID DX11_INTEROP = {0xe2ef5fa5, 0xdc21, 0x4af7, {0x90, 0xc4, 0xf6, 0x7e, 0xf6, 0xa0, 0x93, 0x23}};
static const GUID DX11_SURFACE = {0x5546cf8c, 0x77e7, 0x4341, {0xb0, 0x5d, 0x8d, 0x4d, 0x50, 0x00, 0xe7, 0x7d}};
static Object dx12_interop = {dx12_interop_table}, dx11_interop = {dx11_interop_table};

static HRESULT WINAPI query(Object *o, const GUID *id, void **out) {
    static Object surfaces[16];
    if (*id == DX12_INTEROP) { dx12_interop.count++; *out = &dx12_interop; return S_OK; }
    if (*id == DX11_INTEROP) { dx11_interop.count++; *out = &dx11_interop; return S_OK; }
    if (*id == DX11_SURFACE) {
        Object *s = &surfaces[o->texture.image & 15];
        s->table = dx11_surface_table; s->texture = o->texture; s->count++; *out = s; return S_OK;
    }
    return E_NOINTERFACE;
}

static void *plain_table[] = {(void *)query, (void *)retain, (void *)release};
static Object device = {plain_table}, list = {plain_table};
#define TEXTURE(name, ...) static Object name = {plain_table, {__VA_ARGS__}}
TEXTURE(color, 0xa0, 97, 1280, 720, false);
TEXTURE(depth, 0xa1, 126, 1280, 720, true);
TEXTURE(motion, 0xa2, 83, 1280, 720, false);
TEXTURE(output, 0xa3, 97, 1920, 1080, false);
TEXTURE(mask, 0xa4, 9, 1280, 720, false);
TEXTURE(exposure, 0xa5, 100, 1, 1, false);

// vkd3d-proton
static HRESULT WINAPI dx12_handles(Object *, void **i, void **g, void **d) { *i = vulkan_instance; *g = vulkan_gpu; *d = vulkan_device; return S_OK; }
static void WINAPI dx12_layout(Object *, Object *t, uint32_t state, uint32_t *out) {
    *out = state & 8 ? 1 : state & 0xc0 ? (t->texture.depth ? 4 : 5) : state & 0x800 ? 6 : state & 0x400 ? 7 : state & 4 ? 2 : 1;
}
static HRESULT WINAPI dx12_image(Object *, Object *t, uint64_t *image, uint64_t *at, uint32_t *format) { *image = t->texture.image; *at = 0; *format = t->texture.format; return S_OK; }
static HRESULT WINAPI dx12_begin(Object *, Object *l, void **out) { SAY("  begin%s\n", l == &list ? "" : " with the wrong list"); *out = COMMANDS; return S_OK; }
static HRESULT WINAPI dx12_end(Object *, Object *) { SAY("  end\n"); return S_OK; }
#define NO (void *)unexpected
void *dx12_interop_table[18] = {(void *)query, (void *)retain, (void *)release, NO, NO, NO, NO, (void *)dx12_handles, NO, (void *)dx12_layout, NO, NO, NO,
                                (void *)dx12_image, NO, NO, (void *)dx12_begin, (void *)dx12_end};

// DXVK
static void WINAPI dx11_handles(Object *, void **i, void **g, void **d) { *i = vulkan_instance; *g = vulkan_gpu; *d = vulkan_device; }
static void WINAPI dx11_queue(Object *, void **q, uint32_t *i, uint32_t *family) { *q = (void *)0x9e; *i = 0; *family = 0; }
static void WINAPI dx11_flush(Object *) { SAY("  flush\n"); }
static void WINAPI dx11_lock(Object *) { SAY("  lock\n"); }
static void WINAPI dx11_unlock(Object *) { SAY("  unlock\n"); }
void *dx11_interop_table[9] = {(void *)query, (void *)retain, (void *)release, (void *)dx11_handles, (void *)dx11_queue, NO, (void *)dx11_flush, (void *)dx11_lock, (void *)dx11_unlock};
struct ImageInfo { uint32_t type; const void *next; uint32_t flags, dimensions, format, w, h, d, mips, layers, samples, tiling, usage, sharing, families; const void *family; uint32_t layout; };
static HRESULT WINAPI dx11_image(Object *t, uint64_t *image, uint32_t *layout, ImageInfo *info) {
    *image = t->texture.image;
    *layout = t->texture.depth ? 3 : 1;
    if (info->type != 14 || info->next) return E_INVALIDARG; // as DXVK does
    info->format = t->texture.format; info->w = t->texture.w; info->h = t->texture.h;
    return S_OK;
}
void *dx11_surface_table[5] = {(void *)query, (void *)retain, (void *)release, NO, (void *)dx11_image};
static void *surface(Object &t) { void *s; query(&t, &DX11_SURFACE, &s); ((Object *)s)->count--; return s; }

static void leftovers() { SAY("left: %d for DX12, %d for DX11\n", dx12_interop.count, dx11_interop.count); }
