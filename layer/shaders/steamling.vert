#version 450
#extension GL_GOOGLE_include_directive : require
#include "steamling.glsl"

// One triangle that covers the whole picture. How bright the frame is doesn't change from pixel to
// pixel, so it's worked out here.
layout(set = 0, binding = 0) uniform sampler2D Exposure;
layout(location = 0) flat out mediump float exposure;
layout(location = 1) flat out mediump float brighter;

void main() {
    gl_Position = vec4(vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 4.0 - 1.0, 0.0, 1.0);
    float e = f.exposure;
    brighter = f.brighter.x;
    if (has(HAS_EXPOSURE)) {
        vec2 given = texelFetch(Exposure, ivec2(0), 0).rg;
        if (given.r > 1e-4 && given.r < 1e4) e *= given.r;
        if (has(HAS_PAST_EXPOSURE)) brighter *= given.r / given.g;
    }
    exposure = clamp(e, 1e-4, 1e4);
}
