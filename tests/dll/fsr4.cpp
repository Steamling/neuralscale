// A game with the FidelityFX API, which is what FSR 3.1 and 4 use, against AMD's own header.
#include "game.h"
#include <ffx_api.h>
#include <ffx_upscale.h>

struct BackendVulkan { ffxApiHeader header; void *device, *gpu, *get; };
struct BackendDx12 { ffxApiHeader header; void *device; };

static FfxApiResource texture(Object &t, uint32_t state, bool vulkan) {
    FfxApiResource r = {};
    r.resource = vulkan ? (void *)(uintptr_t)t.texture.image : &t;
    r.state = state;
    r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    r.description.width = t.texture.w;
    r.description.height = t.texture.h;
    return r;
}

int main(int, char **args) {
    HMODULE dll = LoadLibraryA(args[1]);
    auto Create = FROM(dll, ffxCreateContext);
    auto Dispatch = FROM(dll, ffxDispatch);
    auto Query = FROM(dll, ffxQuery);
    auto Destroy = FROM(dll, ffxDestroyContext);
    for (uint64_t effect : {0x10000, 0x20000}) {
        uint64_t count = 0, ids[4] = {};
        const char *names[4] = {};
        ffxQueryDescGetVersions v = {};
        v.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        v.createDescType = effect;
        v.outputCount = &count;
        int code = Query(nullptr, &v.header);
        SAY("effect %llx: %d, %llu versions\n", effect, code, count);
        v.versionIds = ids;
        v.versionNames = names;
        Query(nullptr, &v.header);
        for (unsigned i = 0; i < count; i++) SAY("  %llx %s\n", ids[i], names[i]);
    }
    for (int vulkan = 0; vulkan < 2; vulkan++) {
        BackendVulkan vk = {{0x1000003, nullptr}, vulkan_device, vulkan_gpu, nullptr};
        BackendDx12 dx = {{2, nullptr}, &device};
        ffxCreateContextDescUpscale about = {};
        about.header = {FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, vulkan ? &vk.header : &dx.header};
        about.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS;
        about.maxRenderSize = {1280, 720};
        about.maxUpscaleSize = {1920, 1080};
        ffxContext context = nullptr;
        SAY("%s: create\n", vulkan ? "Vulkan" : "DX12");
        SAY("= %d\n", Create(&context, &about.header, nullptr));
        ffxDispatchDescUpscale d = {};
        d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        d.commandList = vulkan ? COMMANDS : &list;
        d.color = texture(color, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ, vulkan);
        d.depth = texture(depth, FFX_API_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.motionVectors = texture(motion, FFX_API_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.output = texture(output, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, vulkan);
        d.reactive = texture(mask, FFX_API_RESOURCE_STATE_COMPUTE_READ, vulkan);
        d.jitterOffset = {0.25f, -0.125f};
        d.motionVectorScale = {1280, 720};
        d.renderSize = {1280, 720};
        d.upscaleSize = {1920, 1080};
        d.enableSharpening = true;
        d.sharpness = 0.5f;
        d.frameTimeDelta = 16.5f;
        d.preExposure = 2.0f;
        d.cameraNear = 0.1f;
        d.cameraFar = 1000.0f;
        d.cameraFovAngleVertical = 1.5f;
        for (int i = 0; i < 2; i++) SAY("= %d\n", Dispatch(&context, &d.header));
        ffxDispatchDescUpscaleGenerateReactiveMask g = {};
        g.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK;
        g.outReactive = d.reactive;
        SAY("mask = %d\n", Dispatch(&context, &g.header));
        d.reset = true;
        d.flags = FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;
        SAY("= %d\n", Dispatch(&context, &d.header));
        SAY("destroy\n");
        int code = Destroy(&context, nullptr);
        SAY("= %d %p\n", code, context);
    }
    for (unsigned q = 0; q < 6; q++) {
        uint32_t w = 0, h = 0;
        float ratio = 0;
        ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode r = {{FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE}, q, &ratio};
        ffxQueryDescUpscaleGetRenderResolutionFromQualityMode s = {{FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE, &r.header}, 1920, 1080, q, &w, &h};
        int code = Query(nullptr, &s.header);
        SAY("mode %u: %d %ux%u, %f\n", q, code, w, h, ratio);
    }
    int phases = 0;
    float x = 0, y = 0;
    ffxQueryDescUpscaleGetJitterPhaseCount p = {{FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT}, 1280, 1920, &phases};
    Query(nullptr, &p.header);
    ffxQueryDescUpscaleGetJitterOffset j = {{FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET}, 1, phases, &x, &y};
    Query(nullptr, &j.header);
    SAY("jitter 1 of %d: %f %f\n", phases, x, y);
    leftovers();
}
