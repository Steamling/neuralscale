// A game with XeSS, against Intel's own headers.
#include "game.h"
#include <vulkan/vulkan.h>
#include <d3d12.h>
struct ID3D12PipelineLibrary;
#include <xess/xess_d3d12.h>
#include <xess/xess_vk.h>

template <typename D> static void fill(D &d) {
    d.jitterOffsetX = 0.25f;
    d.jitterOffsetY = -0.125f;
    d.exposureScale = 2.0f;
    d.inputWidth = 1280;
    d.inputHeight = 720;
    d.inputColorBase = {8, 4};
    d.outputColorBase = {2, 1};
}

int main(int, char **args) {
    HMODULE dll = LoadLibraryA(args[1]);
    xess_context_handle_t context;
    uint32_t flags = XESS_INIT_FLAG_INVERTED_DEPTH | XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK | XESS_INIT_FLAG_USE_NDC_VELOCITY;

    SAY("DX12: create\n");
    SAY("= %d\n", FROM(dll, xessD3D12CreateContext)((ID3D12Device *)&device, &context));
    xess_d3d12_init_params_t init = {};
    init.outputResolution = {1920, 1080};
    init.qualitySetting = XESS_QUALITY_SETTING_QUALITY;
    init.initFlags = flags;
    xess_d3d12_execute_params_t e = {};
    e.pColorTexture = (ID3D12Resource *)&color;
    e.pVelocityTexture = (ID3D12Resource *)&motion;
    e.pDepthTexture = (ID3D12Resource *)&depth;
    e.pResponsivePixelMaskTexture = (ID3D12Resource *)&mask;
    e.pOutputTexture = (ID3D12Resource *)&output;
    fill(e);
    SAY("too early = %d\n", FROM(dll, xessD3D12Execute)(context, (ID3D12GraphicsCommandList *)&list, &e));
    SAY("init = %d\n", FROM(dll, xessD3D12Init)(context, &init));
    FROM(dll, xessSetVelocityScale)(context, 2.0f, 3.0f);
    float x, y;
    FROM(dll, xessGetVelocityScale)(context, &x, &y);
    SAY("velocity %f %f\n", x, y);
    for (int i = 0; i < 2; i++) SAY("= %d\n", FROM(dll, xessD3D12Execute)(context, (ID3D12GraphicsCommandList *)&list, &e));
    SAY("destroy\n");
    SAY("= %d\n", FROM(dll, xessDestroyContext)(context));

    SAY("Vulkan: create\n");
    SAY("= %d\n", FROM(dll, xessVKCreateContext)((VkInstance)vulkan_instance, (VkPhysicalDevice)vulkan_gpu, (VkDevice)vulkan_device, &context));
    xess_vk_init_params_t vk = {};
    vk.outputResolution = {1920, 1080};
    vk.qualitySetting = XESS_QUALITY_SETTING_ULTRA_PERFORMANCE;
    vk.initFlags = XESS_INIT_FLAG_HIGH_RES_MV | XESS_INIT_FLAG_LDR_INPUT_COLOR;
    SAY("init = %d\n", FROM(dll, xessVKInit)(context, &vk));
    auto image = [](Object &t) { return xess_vk_image_view_info{(VkImageView)(uint64_t)(t.texture.image + 0x100), (VkImage)(uint64_t)t.texture.image, {t.texture.depth ? 2u : 1u, 0, 1, 0, 1}, (VkFormat)t.texture.format, t.texture.w, t.texture.h}; };
    xess_vk_execute_params_t v = {};
    v.colorTexture = image(color);
    v.velocityTexture = image(motion);
    v.depthTexture = image(depth);
    v.outputTexture = image(output);
    fill(v);
    v.resetHistory = 1;
    SAY("= %d\n", FROM(dll, xessVKExecute)(context, (VkCommandBuffer)COMMANDS, &v));
    SAY("destroy\n");
    SAY("= %d\n", FROM(dll, xessDestroyContext)(context));

    xess_2d_t out = {1920, 1080}, best, least, most;
    for (int q = 100; q < 107; q++) {
        int code = FROM(dll, xessGetOptimalInputResolution)(nullptr, &out, (xess_quality_settings_t)q, &best, &least, &most);
        SAY("quality %d: %d %ux%u, %ux%u to %ux%u\n", q, code, best.x, best.y, least.x, least.y, most.x, most.y);
    }
    leftovers();
}
