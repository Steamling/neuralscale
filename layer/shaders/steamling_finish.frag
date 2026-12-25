#version 450
#extension GL_GOOGLE_include_directive : require
#include "steamling.glsl"

// Sharpens the picture and makes it what the game expects, right in the game's own image.
layout(set = 0, binding = 1) uniform mediump sampler2D Picture;
layout(location = 0) flat in mediump float exposure;
layout(location = 0) out vec4 result;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) - origin(f.output_at);
    ivec2 last = ivec2(f.size) - 1;
    mediump vec3 c = texelFetch(Picture, p, 0).rgb;
    if (f.sharpness > 0.0) {
        mediump float up = texelFetch(Picture, max(p - ivec2(0, 1), 0), 0).r;
        mediump float down = texelFetch(Picture, min(p + ivec2(0, 1), last), 0).r;
        mediump float left = texelFetch(Picture, max(p - ivec2(1, 0), 0), 0).r;
        mediump float right = texelFetch(Picture, min(p + ivec2(1, 0), last), 0).r;
        mediump float least = min(c.r, min(min(up, down), min(left, right)));
        mediump float most = max(c.r, max(max(up, down), max(left, right)));
        // Never brighter or darker than what's around it, or edges get a halo.
        c.r = clamp(c.r + f.sharpness * (c.r - 0.25 * (up + down + left + right)), least, most);
    }
    mediump float t = c.r - c.b;
    mediump vec3 rgb = max(vec3(t + c.g, c.r + c.b, t - c.g), 0.0);
    float most = min(max(rgb.r, max(rgb.g, rgb.b)), 0.9998);
    result = vec4(min(rgb / ((1.0 - most) * exposure), 64000.0), 1.0);
}
