#version 450
#extension GL_GOOGLE_include_directive : require
#include "steamling.glsl"

// Builds up the large picture: what earlier frames saw, moved to where it is now, plus the few
// pixels of this frame that are close by. Its fourth number is how much has been seen so far.
layout(set = 0, binding = 1) uniform mediump sampler2D Color;
layout(set = 0, binding = 2) uniform sampler2D Track;
layout(set = 0, binding = 3) uniform mediump sampler2D Past;
layout(location = 0) flat in mediump float exposure;
layout(location = 1) flat in mediump float brighter;
layout(location = 0) out mediump vec4 result;

mediump vec3 seen(ivec2 p) { return packed(texelFetch(Color, p, 0).rgb * exposure); }

const mediump float MOST = 16.0;

// The past from between its pixels, without the blur that comes from doing that again and again.
mediump vec4 past_at(vec2 uv) {
    vec2 size = vec2(f.size);
    vec2 at = uv * size;
    vec2 middle = floor(at - 0.5) + 0.5;
    mediump vec2 t = at - middle;
    mediump vec2 w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
    mediump vec2 w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
    mediump vec2 w2 = t * (0.5 + t * (2.0 - 1.5 * t));
    mediump vec2 w3 = t * t * (-0.5 + 0.5 * t);
    mediump vec2 w12 = w1 + w2;
    vec2 a = (middle - 1.0) / size, b = (middle + w2 / w12) / size, c = (middle + 2.0) / size;
    mediump vec4 sum = textureLod(Past, b, 0.0) * (w12.x * w12.y);
    sum += textureLod(Past, vec2(b.x, a.y), 0.0) * (w12.x * w0.y);
    sum += textureLod(Past, vec2(a.x, b.y), 0.0) * (w0.x * w12.y);
    sum += textureLod(Past, vec2(c.x, b.y), 0.0) * (w3.x * w12.y);
    sum += textureLod(Past, vec2(b.x, c.y), 0.0) * (w12.x * w3.y);
    return sum / (w12.x * w12.y + w12.x * w0.y + w0.x * w12.y + w3.x * w12.y + w12.x * w3.y);
}

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(f.size);
    vec2 at = uv * vec2(f.render) + f.jitter;
    ivec2 last = ivec2(f.render) - 1;
    ivec2 p = clamp(ivec2(at), ivec2(0), last);
    mediump vec2 off = vec2(p) + 0.5 - at;

    vec4 track = texelFetch(Track, p, 0);
    vec2 before = uv + track.xy;
    mediump float speed = length(track.xy * vec2(f.size));
    mediump vec4 past = speed > 0.05 ? past_at(before) : textureLod(Past, before, 0.0);
    // One pixel that isn't a number would spread over the whole picture, and never go away.
    past = any(isnan(past)) || any(isinf(past)) ? vec4(0.0) : vec4(brought_up(past.rgb, brighter), clamp(past.a, 0.0, 1.0));
    // From 1 down to a half, it looks less and less like it did. From there to 0, it wasn't there.
    mediump float same = track.a * 2.0;
    mediump float weight_past = past.a * MOST * min(same, 1.0);
    if (any(notEqual(before, clamp(before, 0.0, 1.0)))) weight_past = 0.0;

    // Once there's a past, only what's within a pixel of the output adds to it. When everything rushes
    // by, there's never enough of a past for that.
    mediump float rush = clamp(speed * 0.07 - 0.7, 0.0, 1.0);
    mediump float narrow = mix(0.7, 0.7 * float(f.size.x * f.size.y) / float(f.render.x * f.render.y), clamp(weight_past, 0.0, 1.0) * (1.0 - 0.6 * rush));

    mediump vec3 sum = vec3(0.0), mean = vec3(0.0), square = vec3(0.0), least = vec3(1.0), most = vec3(-1.0);
    mediump float weight = 0.0, all = 0.0;
    // The corners would cost four more looks and make no difference anyone could see.
    const ivec2 AROUND[5] = ivec2[5](ivec2(0), ivec2(0, -1), ivec2(-1, 0), ivec2(1, 0), ivec2(0, 1));
    for (int i = 0; i < 5; i++) {
        mediump vec3 c = seen(origin(f.color_at) + clamp(p + AROUND[i], ivec2(0), last));
        mediump vec2 d = off + vec2(AROUND[i]);
        mediump float far = dot(d, d);
        mediump float w = max(1.0 - far * narrow, 0.0);
        w *= w;
        sum += c * w;
        weight += w;
        mediump float soft = max(1.0 - far * 0.3, 0.0);
        soft *= soft;
        mean += c * soft;
        square += c * c * soft;
        all += soft;
        least = min(least, c);
        most = max(most, c);
    }
    mean /= all;
    mediump vec3 spread = sqrt(max(square / all - mean * mean, 0.0));
    mediump vec3 now = weight > 1e-3 ? sum / weight : mean;

    // Nothing of what's around here now looks like the past did, so it's no longer there. Or it's a
    // wire that this frame happened to miss. If it's that, one of the next frames sees it again, so
    // in what moves, the past counts for less and less until then. Rain and sparks are never seen
    // again, and would leave a trail.
    mediump float moves = clamp(speed * 0.5, 0.0, 1.0);
    mediump float room = mix(4.0, 1.0, moves);
    mediump vec3 clipped = clamp(past.rgb, max(least, mean - spread * room), min(most, mean + spread * room));
    mediump vec3 odd = abs(past.rgb - clipped);
    weight_past *= 1.0 - 0.75 * moves * clamp(max(odd.r, max(odd.g, odd.b)) * 16.0 - 0.2, 0.0, 1.0);

    mediump float sure = clamp(same - 1.0, 0.0, 1.0);
    clipped = mix(clipped, past.rgb, sure * clamp(1.9 - speed * 0.07, 0.0, 1.0));
    weight_past *= mix(0.2, 1.0, sure);
    mediump float total = weight_past + weight;
    mediump vec3 c = total > 1e-3 ? mix(clipped, now, weight / total) : mean;
    result = vec4(c, clamp(total, 0.0, mix(MOST, 4.0, clamp(speed * 0.2, 0.0, 1.0))) / MOST);
}
