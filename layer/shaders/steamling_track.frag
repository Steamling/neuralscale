#version 450
#extension GL_GOOGLE_include_directive : require
#include "steamling.glsl"

// Finds out for every pixel of the render where it was a frame ago, and whether it could be seen
// there. Its result is the motion, how near it is, and how much the past can be trusted.
layout(set = 0, binding = 1) uniform sampler2D Depth;
layout(set = 0, binding = 2) uniform sampler2D Motion;
layout(set = 0, binding = 3) uniform sampler2D Mask;
layout(set = 0, binding = 4) uniform sampler2D Before;
layout(set = 0, binding = 5) uniform mediump sampler2D Color;
layout(set = 0, binding = 6) uniform mediump sampler2D Past;
layout(location = 0) flat in mediump float exposure;
layout(location = 1) flat in mediump float brighter;
layout(location = 0) out vec4 track;

vec4 nearness(vec4 depth) { return has(NEAR_IS_ONE) ? depth : 1.0 - depth; }

void take(inout float most, inout ivec2 which, float near, ivec2 there) {
    if (near > most) { most = near; which = there; }
}

vec2 motion_at(ivec2 p) {
    ivec2 last = textureSize(Motion, 0) - 1;
    p = clamp(p, ivec2(0), ivec2(f.render) - 1);
    if (has(MOTION_IS_LARGE)) p = ivec2((vec2(p) + 0.5) * vec2(f.size) / vec2(f.render));
    vec2 v = texelFetch(Motion, min(origin(f.motion_at) + p, last), 0).xy * f.motion_scale + f.motion_shift;
    // what isn't a number isn't smaller either
    return all(lessThan(abs(v), vec2(4.0))) ? v : vec2(0.0);
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    // The nearest thing in sight around here decides, or the edges of what moves stay behind.
    float near = 0.0;
    ivec2 which = ivec2(0);
    if (has(HAS_DEPTH)) {
        vec2 one = 1.0 / vec2(textureSize(Depth, 0));
        vec2 at = vec2(origin(f.depth_at) + clamp(p, ivec2(1), ivec2(f.render) - 2)) * one;
        vec4 a = nearness(textureGather(Depth, at));
        vec4 b = nearness(textureGather(Depth, at + vec2(one.x, 0.0)));
        vec4 c = nearness(textureGather(Depth, at + vec2(0.0, one.y)));
        vec4 d = nearness(textureGather(Depth, at + one));
        near = a.y;
        take(near, which, a.w, ivec2(-1, -1));
        take(near, which, a.z, ivec2(0, -1));
        take(near, which, b.z, ivec2(1, -1));
        take(near, which, a.x, ivec2(-1, 0));
        take(near, which, b.y, ivec2(1, 0));
        take(near, which, c.x, ivec2(-1, 1));
        take(near, which, c.y, ivec2(0, 1));
        take(near, which, d.y, ivec2(1, 1));
    }
    vec2 motion = motion_at(p + which);
    vec2 before = (vec2(p) + 0.5) / vec2(f.render) + motion;
    float trust = all(equal(before, clamp(before, 0.0, 1.0))) && !has(START_OVER) ? 1.0 : 0.0;
    if (has(HAS_DEPTH)) {
        // It was hidden if something a lot nearer could be seen there then, which has since gone its
        // own way. What moves along with it, such as a wire that this frame happened to miss, never
        // hid it. Both pictures only know the middle of each pixel, give or take the jitter, so all
        // four around it have a say.
        vec2 there = (before - f.jitter / vec2(f.render)) * vec2(f.render_before) / vec2(textureSize(Before, 0));
        vec4 nearer = clamp(textureGather(Before, there, 2) / (near + 1e-4) * 4.0 - 4.8, 0.0, 1.0);
        vec4 apart = abs(textureGather(Before, there, 0) - motion.x) * float(f.size.x) + abs(textureGather(Before, there, 1) - motion.y) * float(f.size.y);
        vec4 hidden = nearer * clamp(apart * 2.0 - 0.5, 0.0, 1.0);
        trust *= 1.0 - max(max(hidden.x, hidden.y), max(hidden.z, hidden.w));
    }
    if (has(HAS_MASK)) {
        float mask = texelFetch(Mask, min(origin(f.mask_at) + p, textureSize(Mask, 0) - 1), 0).r;
        trust *= 1.0 - 0.9 * clamp(mask, 0.0, 1.0);
    }
    // Whether it looks around here as it did. A game says nothing about the shadows, lights and
    // sparks that come and go, but single pixels always differ, since each frame looks elsewhere.
    vec2 one = 1.0 / vec2(f.render);
    vec2 middle = before - f.jitter * one;
    mediump vec3 now = vec3(0.0), square = vec3(0.0), then = vec3(0.0);
    const ivec2 AROUND[5] = ivec2[5](ivec2(0), ivec2(-1, -1), ivec2(1, -1), ivec2(-1, 1), ivec2(1, 1));
    for (int i = 0; i < 5; i++) {
        ivec2 q = clamp(p + AROUND[i], ivec2(0), ivec2(f.render) - 1);
        mediump vec3 c = packed(texelFetch(Color, origin(f.color_at) + q, 0).rgb * exposure);
        now += c;
        square += c * c;
        then += textureLod(Past, middle + vec2(AROUND[i]) * one, 0.0).rgb;
    }
    now *= 0.2;
    mediump vec3 spread = sqrt(max(square * 0.2 - now * now, 0.0));
    mediump vec3 odd = abs(now - brought_up(then * 0.2, brighter)) - spread * 0.7;
    trust *= 1.0 - 0.5 * clamp((max(odd.r, max(odd.g, odd.b)) - 0.03) * 25.0, 0.0, 1.0);
    track = vec4(motion, near, trust);
}
