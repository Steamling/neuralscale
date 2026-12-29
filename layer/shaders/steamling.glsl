// What the shaders of the Steamling Upscaler share. It draws with the part of the GPU that games
// draw with, so Adreno can keep the pictures compressed, and works in half precision wherever
// that's enough.
//
// SPDX-License-Identifier: GPL-3.0-or-later

precision highp float;
precision highp int;

layout(push_constant, std430) uniform Frame {
    // Where the camera was moved to within a pixel, in pixels of the render.
    vec2 jitter;
    // Make a motion vector a part of the picture, pointing to where it was a frame ago.
    vec2 motion_scale;
    vec2 motion_shift;
    float exposure;
    float sharpness;
    uvec2 render;
    uvec2 size;
    uint flags;
    // Where the render begins in each of the game's images, and where the output goes in its own.
    uint color_at;
    uint depth_at;
    uint motion_at;
    uint mask_at;
    uint output_at;
    // How much brighter than a frame ago it got: what we see, and the game's own colors.
    vec2 brighter;
    // The size of the render a frame ago.
    uvec2 render_before;
} f;

const uint HAS_DEPTH = 1u, NEAR_IS_ONE = 2u, MOTION_IS_LARGE = 4u, START_OVER = 8u, HAS_MASK = 16u, HAS_EXPOSURE = 32u, HAS_PAST_EXPOSURE = 128u;

bool has(uint flag) { return (f.flags & flag) != 0u; }
ivec2 origin(uint at) { return ivec2(at & 0xffffu, at >> 16); }

// Brightness, and two numbers for the color. Bright things count for less, or a single bright pixel
// would outshine all others.
mediump vec3 packed(mediump vec3 c) {
    c = clamp(c, 0.0, 60000.0);
    c /= 1.0 + max(c.r, max(c.g, c.b));
    mediump float rb = 0.25 * (c.r + c.b), g = 0.5 * c.g;
    return vec3(g + rb, 0.5 * (c.r - c.b), g - rb);
}

// A color of the past, as bright as it would be now.
mediump vec3 brought_up(mediump vec3 c, mediump float brighter) {
    mediump float most = clamp(max(c.r - c.b + abs(c.g), c.r + c.b), 0.0, 1.0);
    return c * (brighter / (1.0 + (brighter - 1.0) * most));
}
