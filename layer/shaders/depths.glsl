// The depth of a pixel and the eight around it, in four looks instead of nine.

struct Depths {
    float nearest;
    float farthest;
    // Which of them is the nearest, as an offset. The middle one if none is nearer.
    ivec2 which;
};

void compareDepth(inout Depths all, float d, ivec2 there) {
    if (d > all.nearest) {
        all.nearest = d;
        all.which = there;
    }
    all.farthest = min(all.farthest, d);
}

// `p` is a pixel of the render, which starts at `start` in the texture and is `size` big.
Depths depthsAround(sampler2D depth, ivec2 p, ivec2 start, ivec2 size, bool inverted) {
    vec2 one = 1.0 / vec2(textureSize(depth, 0));
    // At the very edge it's the pixels around the one next to it.
    vec2 at = vec2(start + clamp(p, ivec2(1), size - 2)) * one;
    // From here on, more is nearer.
    float side = inverted ? 1.0 : -1.0;
    vec4 a = textureGather(depth, at) * side;
    vec4 b = textureGather(depth, at + vec2(one.x, 0.0)) * side;
    vec4 c = textureGather(depth, at + vec2(0.0, one.y)) * side;
    vec4 d = textureGather(depth, at + one) * side;
    Depths all = Depths(a.y, a.y, ivec2(0));
    compareDepth(all, a.w, ivec2(-1, -1));
    compareDepth(all, a.z, ivec2(0, -1));
    compareDepth(all, b.z, ivec2(1, -1));
    compareDepth(all, a.x, ivec2(-1, 0));
    compareDepth(all, b.y, ivec2(1, 0));
    compareDepth(all, c.x, ivec2(-1, 1));
    compareDepth(all, c.y, ivec2(0, 1));
    compareDepth(all, d.y, ivec2(1, 1));
    all.nearest *= side;
    all.farthest *= side;
    return all;
}
