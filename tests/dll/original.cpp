// Stands in for the FidelityFX library a game brings along: it says when it's used, and for what.
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <ffx_api.h>

static int contexts[4], made;
#define SAY(...) (printf("  the game's own: " __VA_ARGS__), fflush(stdout))
#define IS(context) ((int)((int *)*(context) - contexts))

extern "C" {
__declspec(dllexport) ffxReturnCode_t ffxCreateContext(ffxContext *context, ffxCreateContextDescHeader *desc, const ffxAllocationCallbacks *) {
    *context = &contexts[made++];
    SAY("create %llx, context %d\n", desc->type, IS(context));
    return 0;
}
__declspec(dllexport) ffxReturnCode_t ffxDestroyContext(ffxContext *context, const ffxAllocationCallbacks *) {
    SAY("destroy %d\n", IS(context));
    *context = nullptr;
    return 0;
}
__declspec(dllexport) ffxReturnCode_t ffxConfigure(ffxContext *context, const ffxConfigureDescHeader *desc) {
    SAY("configure %d with %llx\n", IS(context), desc->type);
    return 0;
}
__declspec(dllexport) ffxReturnCode_t ffxQuery(ffxContext *context, ffxQueryDescHeader *desc) {
    if (context) SAY("query %d for %llx\n", IS(context), desc->type);
    else SAY("query for %llx\n", desc->type);
    return 0;
}
__declspec(dllexport) ffxReturnCode_t ffxDispatch(ffxContext *context, const ffxDispatchDescHeader *desc) {
    SAY("dispatch %d with %llx\n", IS(context), desc->type);
    return 0;
}
}
