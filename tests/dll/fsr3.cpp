// A game with FSR 3, against AMD's own header for that version.
#include "game.h"
#include <vulkan/vulkan.h>
#include <FidelityFX/host/ffx_fsr3upscaler.h>
#include <FidelityFX/host/backends/vk/ffx_vk.h>

static FfxResource texture(Object &t, FfxResourceStates state, bool vulkan) {
    FfxResource r = {};
    r.resource = vulkan ? (void *)(uintptr_t)t.texture.image : &t;
    r.state = state;
    r.description.type = FFX_RESOURCE_TYPE_TEXTURE2D;
    r.description.format = FFX_SURFACE_FORMAT_R16G16_FLOAT;
    r.description.width = t.texture.w;
    r.description.height = t.texture.h;
    return r;
}

int main(int, char **args) {
    HMODULE dll = LoadLibraryA(args[1]);
    auto Create = FROM(dll, ffxFsr3UpscalerContextCreate);
    auto Dispatch = FROM(dll, ffxFsr3UpscalerContextDispatch);
    auto Mask = FROM(dll, ffxFsr3UpscalerContextGenerateReactiveMask);
    auto Destroy = FROM(dll, ffxFsr3UpscalerContextDestroy);
    static FfxFsr3UpscalerContext context;
    for (int vulkan = 0; vulkan < 2; vulkan++) {
        VkDeviceContext vk = {(VkDevice)vulkan_device, (VkPhysicalDevice)vulkan_gpu, nullptr};
        FfxFsr3UpscalerContextDescription about = {};
        about.flags = FFX_FSR3UPSCALER_ENABLE_HIGH_DYNAMIC_RANGE | FFX_FSR3UPSCALER_ENABLE_AUTO_EXPOSURE;
        about.maxRenderSize = {1280, 720};
        about.DISPLAY = {1920, 1080};
        // every one of AMD's functions, which are somewhere in the program or its DLLs
        for (size_t i = 0; i < offsetof(FfxInterface, scratchBuffer) / 8; i++) ((void **)&about.backendInterface)[i] = (void *)unexpected;
        about.backendInterface.scratchBuffer = &context;
        about.backendInterface.scratchBufferSize = 5 << 20;
        about.backendInterface.device = vulkan ? (void *)&vk : &device;
        SAY("%s: create\n", vulkan ? "Vulkan" : "DX12");
        SAY("= %x\n", Create(&context, &about));
#ifdef SHARED
        FfxFsr3UpscalerSharedResourceDescriptions shared = {};
        SAY("shared = %x\n", FROM(dll, ffxFsr3UpscalerGetSharedResourceDescriptions)(&context, &shared));
        for (auto *s : {&shared.reconstructedPrevNearestDepth, &shared.dilatedDepth, &shared.dilatedMotionVectors}) {
            auto &r = s->resourceDescription;
            SAY("  type %d format %s %ux%ux%u mips %u usage %d %ls\n", r.type, r.format == FFX_SURFACE_FORMAT_R32_UINT ? "R32_UINT" : r.format == FFX_SURFACE_FORMAT_R32_FLOAT ? "R32_FLOAT" : r.format == FFX_SURFACE_FORMAT_R16G16_FLOAT ? "R16G16_FLOAT" : "wrong", r.width, r.height, r.depth, r.mipCount, r.usage, s->name ? s->name : L"nameless");
        }
#endif
        FfxFsr3UpscalerDispatchDescription d = {};
        d.commandList = vulkan ? COMMANDS : &list;
        d.color = texture(color, FFX_RESOURCE_STATE_PIXEL_COMPUTE_READ, vulkan);
        d.depth = texture(depth, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.motionVectors = texture(motion, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.output = texture(output, FFX_RESOURCE_STATE_UNORDERED_ACCESS, vulkan);
        d.reactive = texture(mask, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
#ifdef SHARED
        d.dilatedDepth = d.dilatedMotionVectors = d.reconstructedPrevNearestDepth = d.motionVectors;
#endif
        d.jitterOffset = {0.25f, -0.125f};
        d.motionVectorScale = {-1280, -720};
        d.renderSize = {1280, 720};
#ifdef UPSCALE_SIZE
        d.upscaleSize = {1600, 900};
#endif
        d.enableSharpening = true;
        d.sharpness = 0.5f;
        d.frameTimeDelta = 16.5f;
        d.preExposure = 2.0f;
        d.cameraNear = 0.1f;
        d.cameraFar = 1000.0f;
        d.cameraFovAngleVertical = 1.5f;
        for (int i = 0; i < 2; i++) SAY("= %x\n", Dispatch(&context, &d));
        FfxFsr3UpscalerGenerateReactiveDescription g = {};
        g.outReactive = d.reactive;
        SAY("mask = %x\n", Mask(&context, &g));
        d.reset = true;
        SAY("= %x\n", Dispatch(&context, &d));
        SAY("destroy\n");
        SAY("= %x\n", Destroy(&context));
    }
    uint32_t w = 0, h = 0;
    for (int q = 0; q < 6; q++) {
        int code = FROM(dll, ffxFsr3UpscalerGetRenderResolutionFromQualityMode)(&w, &h, 1920, 1080, (FfxFsr3UpscalerQualityMode)q);
        SAY("mode %d: %x %ux%u, %f\n", q, code, w, h, FROM(dll, ffxFsr3UpscalerGetUpscaleRatioFromQualityMode)((FfxFsr3UpscalerQualityMode)q));
    }
    float x, y;
    int phases = FROM(dll, ffxFsr3UpscalerGetJitterPhaseCount)(1280, 1920);
    for (int i = 0; i < 3; i++) { FROM(dll, ffxFsr3UpscalerGetJitterOffset)(&x, &y, i, phases); SAY("jitter %d of %d: %f %f\n", i, phases, x, y); }
    SAY("null: %d %d\n", FROM(dll, ffxFsr3UpscalerResourceIsNull)(texture(color, FFX_RESOURCE_STATE_COMPUTE_READ, false)), FROM(dll, ffxFsr3UpscalerResourceIsNull)(FfxResource{}));
    leftovers();
}
