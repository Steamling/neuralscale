// What SGSR 2's passes share: everything they need to know about a frame.
// (Copyright (c) 2024, Qualcomm Innovation Center, Inc. SPDX-License-Identifier: BSD-3-Clause)

layout(std140, set = 0, binding = 0) uniform Params {
    uvec2 renderSize;
    uvec2 displaySize;
    vec2  renderSizeRcp;
    vec2  displaySizeRcp;
    vec2  jitterOffset;
    vec2  mvScale;
    vec2  jitterCancel;
    float preExposure;
    float cameraFovAngleHor;
    uint  flags;      // bit0: has_depth, 1: depth_inv, 2: disp_res_mv, 3: reset, 4: has_reactive, 5: has_expo_tex, 6: last_pass, 7: has_past_expo
    uint  col_base;   // subrect_x | (subrect_y << 16)
    uint  dep_base;
    uint  mv_base;
    uint  react_base;
    float sharpness;
    uint  out_base;
    float brighter;   // than a frame ago, apart from what the exposure texture says
    // The render only fills a part of the images between the passes if it was larger before.
    uvec2 lastRenderSize;
    vec2  roomRcp;    // 1 / their size
} params;

ivec2 unpackBase(uint b) { return ivec2(int(b & 0xFFFFu), int(b >> 16u)); }

// Where something is in those images, from its place in the render in pixels. Sampling there never
// reaches past the edge of the render.
vec2 roomUV(vec2 pixel, float inside) { return min(pixel, vec2(params.renderSize) - inside) * params.roomRcp; }

// The game's exposure, by itself and as a texture.
float getExposure(sampler2D exposure) {
    float e = params.preExposure;
    if ((params.flags & 32u) != 0u) {
        float te = texelFetch(exposure, ivec2(0), 0).r;
        if (!isnan(te) && !isinf(te) && te > 1e-4 && te < 1e4) e *= te;
    }
    return clamp(e, 1e-4, 1e4);
}
