// A game with FSR 2, against AMD's own header for that version.
#include "game.h"
#include "ffx_fsr2.h"

static FfxResource texture(Object &t, FfxResourceStates state, bool vulkan) {
    FfxResource r = {};
    r.resource = vulkan ? (void *)(uintptr_t)t.texture.image : &t;
    r.state = state;
    r.description.type = FFX_RESOURCE_TYPE_TEXTURE2D;
    r.description.width = t.texture.w;
    r.description.height = t.texture.h;
    return r;
}

int main(int, char **args) {
    HMODULE dll = LoadLibraryA(args[1]);
    auto Create = FROM(dll, ffxFsr2ContextCreate);
    auto Dispatch = FROM(dll, ffxFsr2ContextDispatch);
    auto Mask = FROM(dll, ffxFsr2ContextGenerateReactiveMask);
    auto Destroy = FROM(dll, ffxFsr2ContextDestroy);
    static FfxFsr2Context context;
    for (int vulkan = 0; vulkan < 2; vulkan++) {
        FfxFsr2ContextDescription about = {};
        about.flags = FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE | FFX_FSR2_ENABLE_DEPTH_INVERTED;
        about.maxRenderSize = {1280, 720};
        about.displaySize = {1920, 1080};
        about.device = vulkan ? (void *)vulkan_device : &device;
        SAY("%s: create\n", vulkan ? "Vulkan" : "DX12");
        SAY("= %x\n", Create(&context, &about));
        FfxFsr2DispatchDescription d = {};
        d.commandList = vulkan ? COMMANDS : &list;
        d.color = texture(color, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.depth = texture(depth, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.motionVectors = texture(motion, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.output = texture(output, FFX_RESOURCE_STATE_UNORDERED_ACCESS, vulkan);
        d.exposure = texture(exposure, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.reactive = texture(mask, FFX_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.jitterOffset = {0.25f, -0.125f};
        d.motionVectorScale = {1280, 720};
        d.renderSize = {1280, 720};
        d.enableSharpening = true;
        d.sharpness = 0.5f;
        d.frameTimeDelta = 16.5f;
        d.preExposure = 2.0f;
        d.cameraNear = 0.1f;
        d.cameraFar = 1000.0f;
        d.cameraFovAngleVertical = 1.5f;
        for (int i = 0; i < 2; i++) SAY("= %x\n", Dispatch(&context, &d));
        FfxFsr2GenerateReactiveDescription g = {};
        g.commandList = d.commandList;
        g.colorOpaqueOnly = g.colorPreUpscale = d.color;
        g.outReactive = d.reactive;
        SAY("mask = %x\n", Mask(&context, &g));
        d.reset = true;
        d.renderSize = {960, 540};
        d.enableSharpening = false;
        SAY("= %x\n", Dispatch(&context, &d));
        SAY("destroy\n");
        SAY("= %x\n", Destroy(&context));
    }
    uint32_t w = 0, h = 0;
    for (int q = 0; q < 6; q++) {
        int code = FROM(dll, ffxFsr2GetRenderResolutionFromQualityMode)(&w, &h, 1920, 1080, (FfxFsr2QualityMode)q);
        SAY("mode %d: %x %ux%u, %f\n", q, code, w, h, FROM(dll, ffxFsr2GetUpscaleRatioFromQualityMode)((FfxFsr2QualityMode)q));
    }
    float x, y;
    int phases = FROM(dll, ffxFsr2GetJitterPhaseCount)(1280, 1920);
    for (int i = 0; i < 3; i++) { FROM(dll, ffxFsr2GetJitterOffset)(&x, &y, i, phases); SAY("jitter %d of %d: %f %f\n", i, phases, x, y); }
    SAY("null: %d %d\n", FROM(dll, ffxFsr2ResourceIsNull)(texture(color, FFX_RESOURCE_STATE_COMPUTE_READ, false)), FROM(dll, ffxFsr2ResourceIsNull)(FfxResource{}));
    leftovers();
}
