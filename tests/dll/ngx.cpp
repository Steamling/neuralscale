// A game with DLSS, against NVIDIA's own headers.
#include "game.h"
#include <vulkan/vulkan.h>
#include <d3d11.h>
#include <d3d12.h>
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_vk.h>

typedef NVSDK_NGX_Parameter P;
#define X(n, t) extern "C" void set_##n(P *, const char *, t); extern "C" unsigned get_##n(P *, const char *, t *);
X(ull, unsigned long long) X(f, float) X(d, double) X(ui, unsigned) X(i, int) X(dx11, void *) X(dx12, void *) X(ptr, void *)
extern "C" void reset(P *);

typedef unsigned Init(unsigned long long, const wchar_t *, void *, void *, unsigned);
typedef unsigned InitVulkan(unsigned long long, const wchar_t *, void *, void *, void *, void *, void *, void *, unsigned);
typedef unsigned Give(P **);
typedef unsigned Take(P *);
typedef unsigned Create(void *, unsigned, P *, NVSDK_NGX_Handle **);
typedef unsigned Evaluate(void *, const NVSDK_NGX_Handle *, P *, void *);
typedef unsigned Release(NVSDK_NGX_Handle *);
typedef unsigned Shutdown();

template <typename T> static T *get(HMODULE dll, const char *api, const char *name) {
    char full[99];
    snprintf(full, 99, "NVSDK_NGX_%s_%s", api, name);
    return from<T>(dll, full);
}

int main(int, char **args) {
    HMODULE dll = LoadLibraryA(args[1]);
    bool old_names = args[2] != nullptr;
#define NAME(now, before) (old_names ? before : now)
    for (const char *api : {"D3D12", "VULKAN", "D3D11"}) {
        bool vulkan = !strcmp(api, "VULKAN"), dx11 = !strcmp(api, "D3D11");
        SAY("%s: init\n", api);
        SAY("= %x\n", vulkan ? get<InitVulkan>(dll, api, "Init")(1, L".", vulkan_instance, vulkan_gpu, vulkan_device, nullptr, (void *)GetProcAddress(GetModuleHandleA("vulkan-1.dll"), "vkGetDeviceProcAddr"), nullptr, 19)
                             : get<Init>(dll, api, "Init")(1, L".", &device, nullptr, 19));
        P *caps = nullptr, *p = nullptr;
        get<Give>(dll, api, "GetCapabilityParameters")(&caps);
        int works = -1, frames = -1;
        get_i(caps, NAME("SuperSampling.Available", "#\x01"), &works);
        get_i(caps, "FrameGeneration.Available", &frames);
        SAY("works %d, frame generation %d\n", works, frames);
        void *callback = nullptr;
        get_ptr(caps, NAME("DLSSOptimalSettingsCallback", "#\x3e"), &callback);
        for (int q = 0; q < 6; q++) {
            set_ui(caps, NAME("Width", "#\x10"), 1920);
            set_ui(caps, NAME("Height", "#\x11"), 1080);
            set_i(caps, NAME("PerfQualityValue", "#\x3f"), q);
            unsigned code = ((Take *)callback)(caps), w = 0, h = 0, least = 0, most = 0;
            unsigned long long bytes = 0;
            get_ui(caps, NAME("OutWidth", "#\x12"), &w);
            get_ui(caps, NAME("OutHeight", "#\x13"), &h);
            get_ui(caps, "DLSS.Get.Dynamic.Min.Render.Width", &least);
            get_ui(caps, "DLSS.Get.Dynamic.Max.Render.Width", &most);
            get_ull(caps, NAME("SizeInBytes", "#\x30"), &bytes);
            SAY("quality %d: %x %ux%u, %u to %u, %llu bytes\n", q, code, w, h, least, most, bytes);
        }
        if (old_names) p = caps; else get<Give>(dll, api, "AllocateParameters")(&p);
        set_ui(p, NAME("Width", "#\x10"), 1280);
        set_ui(p, NAME("Height", "#\x11"), 720);
        set_ui(p, NAME("OutWidth", "#\x12"), 1920);
        set_ui(p, NAME("OutHeight", "#\x13"), 1080);
        set_i(p, NAME("PerfQualityValue", "#\x3f"), 2);
        set_i(p, "DLSS.Feature.Create.Flags", NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure);
        NVSDK_NGX_Handle *feature = nullptr;
        unsigned code = get<Create>(dll, api, "CreateFeature")(vulkan ? COMMANDS : &list, NVSDK_NGX_Feature_SuperSampling, p, &feature);
        SAY("create = %x, %s\n", code, feature && *(unsigned *)feature ? "with a number" : "without");
        NVSDK_NGX_Resource_VK views[6] = {};
        Object *all[6] = {&color, &depth, &motion, &output, &mask, &exposure};
        for (int i = 0; i < 6; i++) {
            auto &t = all[i]->texture;
            views[i].Resource.ImageViewInfo = {(VkImageView)(uint64_t)(t.image + 0x100), (VkImage)(uint64_t)t.image, {t.depth ? 2u : 1u, 0, 1, 0, 1}, (VkFormat)t.format, t.w, t.h};
            views[i].ReadWrite = i == 3;
        }
        const char *names[6] = {NAME("Color", "#\x1e"), NAME("Depth", "#\x3d"), NAME("MotionVectors", "#\x27"), NAME("Output", "#\x22"), "DLSS.Input.Bias.Current.Color.Mask", "ExposureTexture"};
        for (int i = 0; i < 6; i++) {
            if (vulkan) set_ptr(p, names[i], &views[i]); else if (dx11) set_dx11(p, names[i], all[i]); else set_dx12(p, names[i], all[i]);
        }
        set_f(p, "Jitter.Offset.X", 0.25f);
        set_f(p, "Jitter.Offset.Y", -0.125f);
        set_f(p, NAME("MV.Scale.X", "#\x2c"), 1280.0f);
        set_f(p, NAME("MV.Scale.Y", "#\x2d"), 720.0f);
        set_f(p, NAME("Sharpness", "#\x14"), 0.5f);
        set_f(p, "DLSS.Pre.Exposure", 2.0f);
        set_ui(p, "DLSS.Input.Color.Subrect.Base.X", 8);
        set_ui(p, "DLSS.Output.Subrect.Base.Y", 4);
        auto evaluate = get<Evaluate>(dll, api, "EvaluateFeature");
        void *commands = vulkan ? COMMANDS : &list;
        for (int i = 0; i < 6; i++) SAY("= %x\n", evaluate(commands, feature, p, nullptr));
        set_i(p, NAME("Reset", "#\x25"), 1);
        set_ui(p, "DLSS.Render.Subrect.Dimensions.Width", 960);
        set_ui(p, "DLSS.Render.Subrect.Dimensions.Height", 540);
        SAY("= %x\n", evaluate(commands, feature, p, nullptr));
        SAY("release = %x\n", get<Release>(dll, api, "ReleaseFeature")(feature));
        if (!old_names) {
            double d = 0;
            get_d(p, "jitter.offset.x", &d);
            SAY("any case: %f\n", d);
            reset(p);
            SAY("empty: %x\n", get_d(p, "Jitter.Offset.X", &d));
            SAY("destroy = %x\n", get<Take>(dll, api, "DestroyParameters")(p));
        }
        NVSDK_NGX_Handle *other = nullptr;
        SAY("frame generation = %x\n", get<Create>(dll, api, "CreateFeature")(commands, NVSDK_NGX_Feature_FrameGeneration, caps, &other));
        SAY("shut down\n");
        SAY("= %x\n", get<Shutdown>(dll, api, "Shutdown")());
    }
    leftovers();
}
