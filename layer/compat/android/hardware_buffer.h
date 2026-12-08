// Linux stand-in for Android's <android/hardware_buffer.h>. Desktop Linux has no
// AHardwareBuffer, so every call here fails and the layer takes its other paths: rpcmem
// buffers for the NPU, and host-visible Vulkan memory for the GPU side.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AHardwareBuffer AHardwareBuffer;

typedef struct AHardwareBuffer_Desc {
    uint32_t width;
    uint32_t height;
    uint32_t layers;
    uint32_t format;
    uint64_t usage;
    uint32_t stride;
    uint32_t rfu0;
    uint64_t rfu1;
} AHardwareBuffer_Desc;

enum {
    AHARDWAREBUFFER_FORMAT_BLOB = 0x21,
};

enum {
    AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN = 3ULL,
    AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN = 3ULL << 4,
};

static inline int AHardwareBuffer_allocate(const AHardwareBuffer_Desc *desc, AHardwareBuffer **out) {
    (void)desc;
    if (out) *out = 0;
    return -1;
}

static inline void AHardwareBuffer_release(AHardwareBuffer *buffer) { (void)buffer; }

static inline int AHardwareBuffer_sendHandleToUnixSocket(const AHardwareBuffer *buffer, int fd) {
    (void)buffer;
    (void)fd;
    return -1;
}

#ifdef __cplusplus
}
#endif
