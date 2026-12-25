// AMD's sharpening, RCAS, which FSR 3.1 and SGSR 2 both end with here. It works on colors squeezed
// by a mu-law curve, so HDR games sharpen cleanly, without ringing or haloes around highlights.

const float FSR_RCAS_LIMIT = 0.25 - 1.0 / 16.0;

vec3 toMuLaw(vec3 c) { return max(vec3(0.1174) * log(vec3(1.0) + 150.0 * c), vec3(0.0)); }

vec3 fromMuLaw(vec3 m) { return max((exp(8.51788 * m) - 1.0) / 150.0, vec3(0.0)); }

// A pixel (e) and what's above, left, right and below it (b, d, f, h).
vec3 rcas(vec3 b, vec3 d, vec3 e, vec3 f, vec3 h, float sharp) {
    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);
    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);
    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);
    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);
    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);

    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float lmin = min(min(bL, min(dL, eL)), min(fL, hL));
    float lmax = max(max(bL, max(dL, eL)), max(fL, hL));
    nz = clamp(abs(nz) / max(lmax - lmin, 1e-6), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    vec3 mn4 = min(min(b, min(d, f)), h);
    vec3 mx4 = max(max(b, max(d, f)), h);

    float lll = clamp(eL / max(min(min(bL, dL), min(fL, hL)), 1e-6), 0.0, 1.0);
    vec3 hitMin = mn4 / max(4.0 * mx4, vec3(1e-6)) * lll;
    vec3 den4 = 4.0 * mn4 - 4.0;
    vec3 strip = step(abs(den4), vec3(1e-6));
    vec3 hitMax = (1.0 - mx4) / (den4 - strip * vec3(1e-6));
    hitMax = mix(hitMax, vec3(-1e9), strip);
    vec3 lobe3 = max(-hitMin, hitMax);
    float lobe = max(-FSR_RCAS_LIMIT, min(max(max(lobe3.r, lobe3.g), lobe3.b), 0.0));

    lobe *= exp2(2.0 * sharp - 2.0);
    lobe *= nz;
    return (lobe * (b + d + h + f) + e) / (4.0 * lobe + 1.0);
}
