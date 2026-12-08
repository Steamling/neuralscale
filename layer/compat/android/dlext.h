// Linux stand-in for Android's <android/dlext.h>. Linux has a single linker namespace, so
// android_dlopen_ext is plain dlopen.
#pragma once

#include <dlfcn.h>
#include <sys/types.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct android_namespace_t;

enum {
    ANDROID_DLEXT_USE_NAMESPACE = 0x200,
};

typedef struct {
    uint64_t flags;
    void *reserved_addr;
    size_t reserved_size;
    int relro_fd;
    int library_fd;
    off_t library_fd_offset;
    struct android_namespace_t *library_namespace;
} android_dlextinfo;

static inline void *android_dlopen_ext(const char *path, int flags, const android_dlextinfo *info) {
    (void)info;
    return dlopen(path, flags);
}

#ifdef __cplusplus
}
#endif
