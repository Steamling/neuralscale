// A game that keeps AMD's library in its own folder and uses it for frame generation too. Wine
// gives it ours instead, which does the upscaling and leaves the rest to the game's own.
#include "game.h"
#include <ffx_api.h>
#include <ffx_upscale.h>

struct Backend { ffxApiHeader header; void *device, *gpu, *get; };

int main(int, char **args) {
    HMODULE dll = LoadLibraryA(args[1]);
    auto Create = FROM(dll, ffxCreateContext);
    auto Configure = FROM(dll, ffxConfigure);
    auto Dispatch = FROM(dll, ffxDispatch);
    auto Query = FROM(dll, ffxQuery);
    auto Destroy = FROM(dll, ffxDestroyContext);
    const uint64_t SWAPCHAIN = 0x1030001, FRAMES = 0x20001;

    Backend vk = {{0x1000003, nullptr}, vulkan_device, vulkan_gpu, nullptr};
    ffxCreateContextDescUpscale about = {};
    about.header = {FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &vk.header};
    about.maxRenderSize = {1280, 720};
    about.maxUpscaleSize = {1920, 1080};
    ffxContext upscaler = nullptr, swapchain = nullptr, frames = nullptr;
    SAY("upscaler\n");
    SAY("= %d\n", Create(&upscaler, &about.header, nullptr));

    ffxApiHeader swapchain_about = {SWAPCHAIN, nullptr}, frames_about = {FRAMES, &vk.header};
    int one = Create(&swapchain, &swapchain_about, nullptr), two = Create(&frames, &frames_about, nullptr);
    SAY("swapchain %d, frame generation %d\n", one, two);
    if (one || two) return 0;

    ffxApiHeader work = {0x20003, nullptr}, setting = {0x20002, nullptr}, question = {0x20005, nullptr};
    for (ffxContext *context : {&swapchain, &frames, &upscaler}) {
        int configured = Configure(context, &setting), dispatched = Dispatch(context, &work);
        SAY("configure %d, dispatch %d\n", configured, dispatched);
    }
    Query(&frames, &question);
    Query(nullptr, &question);
    uint64_t count = 0;
    ffxQueryDescGetVersions v = {};
    v.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    v.outputCount = &count;
    for (uint64_t of : {FRAMES, (uint64_t)FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE}) {
        v.createDescType = of;
        Query(nullptr, &v.header);
        SAY("%llu versions of %llx\n", count, of);
    }
    for (ffxContext *context : {&frames, &upscaler, &swapchain}) SAY("destroy = %d\n", Destroy(context, nullptr));
    SAY("%p %p %p\n", upscaler, swapchain, frames);
}
