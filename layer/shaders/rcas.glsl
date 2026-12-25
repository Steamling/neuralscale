// AMD's sharpening, RCAS, which FSR 3.1 and SGSR 2 both end with here. It goes by how bright pixels
// are, squeezed by a curve so that dark and bright places are sharpened alike.

// What to add to a pixel's brightness (e), going by what's above, left, right and below it.
mediump float rcas(mediump vec4 around, mediump float e, mediump float sharp) {
    mediump float least = min(min(around.x, around.y), min(around.z, around.w));
    mediump float most = max(max(around.x, around.y), max(around.z, around.w));
    mediump vec4 apart = around - e;
    mediump float sum = apart.x + apart.y + apart.z + apart.w;

    // Less for a pixel that sticks out, which may be noise.
    mediump float noise = clamp(abs(0.25 * sum) / max(max(most, e) - min(least, e), 1e-3), 0.0, 1.0);
    // As much as there's room for before it's darker or brighter than anything around it.
    mediump float down = least / max(4.0 * most, 1e-3) * clamp(e / max(least, 1e-3), 0.0, 1.0);
    mediump float up = least > 0.999 ? 1.0 : (1.0 - most) / (4.0 - 4.0 * least);
    mediump float lobe = -clamp(min(down, up), 0.0, 0.1875) * exp2(2.0 * sharp - 2.0) * (1.0 - 0.5 * noise);
    return lobe / (4.0 * lobe + 1.0) * sum;
}
