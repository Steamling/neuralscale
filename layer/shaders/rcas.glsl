// AMD's sharpening, RCAS, which FSR 3.1 and SGSR 2 both end with here. It works on colors squeezed
// by a mu-law curve, so HDR games sharpen cleanly, without ringing or haloes around highlights.

const mediump float FSR_RCAS_LIMIT = 0.25 - 1.0 / 16.0;

vec3 toMuLaw(vec3 c) { return max(vec3(0.1174) * log(vec3(1.0) + 150.0 * c), vec3(0.0)); }

vec3 fromMuLaw(vec3 m) { return max((exp(8.51788 * m) - 1.0) / 150.0, vec3(0.0)); }

mediump float rcasLuma(mediump vec3 c) { return c.b * 0.5 + (c.r * 0.5 + c.g); }

// What to add to a pixel (e), going by what's above, left, right and below it (b, d, f, h). Half
// precision will do for that, though not for the pixel itself.
mediump vec3 rcas(mediump vec3 b, mediump vec3 d, mediump vec3 e, mediump vec3 f, mediump vec3 h, mediump float sharp) {
    mediump float bL = rcasLuma(b), dL = rcasLuma(d), eL = rcasLuma(e), fL = rcasLuma(f), hL = rcasLuma(h);
    mediump float lmin = min(min(bL, dL), min(fL, hL));
    mediump float lmax = max(max(bL, dL), max(fL, hL));

    mediump float nz = 0.25 * ((bL - eL) + (dL - eL) + (fL - eL) + (hL - eL));
    nz = clamp(abs(nz) / max(max(lmax, eL) - min(lmin, eL), 1e-3), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    mediump vec3 mn4 = min(min(b, d), min(f, h));
    mediump vec3 mx4 = max(max(b, d), max(f, h));

    mediump float lll = clamp(eL / max(lmin, 1e-3), 0.0, 1.0);
    mediump vec3 hitMin = mn4 / max(4.0 * mx4, vec3(1e-3)) * lll;
    mediump vec3 den4 = 4.0 * mn4 - 4.0;
    bvec3 white = lessThan(abs(den4), vec3(1e-3));
    mediump vec3 hitMax = (1.0 - mx4) / mix(den4, vec3(1.0), white);
    hitMax = mix(hitMax, vec3(-1.0), white);
    mediump vec3 lobe3 = max(-hitMin, hitMax);
    mediump float lobe = max(-FSR_RCAS_LIMIT, min(max(max(lobe3.r, lobe3.g), lobe3.b), 0.0));

    lobe *= exp2(2.0 * sharp - 2.0) * nz;
    return lobe / (4.0 * lobe + 1.0) * ((b - e) + (d - e) + (h - e) + (f - e));
}
