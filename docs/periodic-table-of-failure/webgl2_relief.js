"use strict";
/* Multi-Pass WebGL2 (#version 300 es) RGBA16F HDR Volumetric Topographic Relief Engine
 * for A Periodic Table of Failure.
 *
 * Strictly renders the measured model from model.js (129x97 kernel density surface,
 * 500-shuffle sea level, 512 failure cases, cross-field twin arcs, unseen-field test arcs)
 * without altering any measured height, category, count, similarity, or sea level.
 *
 * Uses the exact CPU camera projection arithmetic from model.js (camOf / projector)
 * mapped to WebGL2 NDC Z in [-1, +1], guaranteeing < 0.5 px parity with HTML hill tags,
 * SVG leader lines, PCA graticule ticks, pin hit-testing, and the optical magnifier loupe.
 */
const GPU = (() => {
  const DW = 320, DH = 240;

  const COMMON_HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;

uniform vec4 uCam0;   // cos az, sin az, sin tilt, cos tilt
uniform vec4 uCam1;   // perspective k, scale S, centre x, centre y (CSS px)
uniform vec4 uCam2;   // target x, target y, width, height (CSS px)
uniform vec4 uPar0;   // sea level, vertical scale, grid nodes across, grid nodes down
uniform vec4 uPar1;   // contour step, index step, isolated category (-1 none), tint key (0 field .. 1 mechanism)
uniform vec4 uPar2;   // time, dark theme (0..1), pin height, device px per CSS px
uniform vec4 uPar3;   // tallest rise, growth of selected arcs, isolation fade, slab depth
uniform vec4 uPar4;   // hovered category, hover strength, cell size, sheet height
uniform vec4 uPar5;   // growth of test links, pin radius (CSS px), wash active, motion on
uniform vec4 uPar6;   // dt, shed active, flat shadow mode, zoom

uniform vec3 uPaper;
uniform vec3 uInk;
uniform vec3 uInk2;
uniform vec3 uWater;
uniform vec3 uRevise;
uniform vec3 uSea;
uniform vec3 uShade;
uniform vec3 uGlint;
uniform vec3 uGrey;
uniform vec3 uSlabA;
uniform vec3 uSlabB;
uniform vec3 uCat[8];

uniform sampler2DArray uSurf; // layers 0..1: (habs, slopeX, slopeY, 1.0)
uniform sampler2DArray uDen;  // layers 0..15: 8 field + 8 mechanism densities
uniform sampler2D uDye;       // 320x240 bioluminescent pigment-drift wash

vec3 srgbToLin(vec3 c) {
  return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec2 uvOf(vec2 p) {
  return (p / uPar4.z + 0.5) / uPar0.zw;
}

vec3 surfAt(vec2 p) {
  vec2 uv = uvOf(p);
  vec3 s0 = textureLod(uSurf, vec3(uv, 0.0), 0.0).xyz;
  vec3 s1 = textureLod(uSurf, vec3(uv, 1.0), 0.0).xyz;
  return mix(s0, s1, uPar1.w);
}

float zOf(vec2 p) {
  return max(surfAt(p).x - uPar0.x, 0.0) * uPar0.y;
}

// Exact CPU projection parity with model.js projector(c):
// xy = CSS px, z = view depth, w = perspective factor pp
vec4 proj(vec3 p) {
  vec2 d = p.xy - uCam2.xy;
  float a = d.x * uCam0.x + d.y * uCam0.y;
  float v = d.y * uCam0.x - d.x * uCam0.y;
  float dep = v * uCam0.w - p.z * uCam0.z;
  float pp = 1.0 / max(0.05, 1.0 + uCam1.x * dep);
  return vec4(
    uCam1.z + uCam1.y * a * pp,
    uCam1.w - uCam1.y * (v * uCam0.z + p.z * uCam0.w) * pp,
    dep,
    pp
  );
}

vec2 ndcOf(vec2 px) {
  return vec2(px.x / uCam2.z * 2.0 - 1.0, 1.0 - px.y / uCam2.w * 2.0);
}

float depthNdcOf(float dep) {
  float z01 = clamp(0.5 + dep * 0.3, 0.001, 0.999);
  return z01 * 2.0 - 1.0; // WebGL2 NDC Z is [-1, +1]
}

vec4 clipOf(vec4 q) {
  float w = 1.0 / max(q.w, 1e-4);
  return vec4(ndcOf(q.xy) * w, depthNdcOf(q.z) * w, w);
}

vec3 eyePos() {
  float far = 1.0 / max(uCam1.x, 1e-3);
  return vec3(
    uCam2.x + far * uCam0.w * uCam0.y,
    uCam2.y - far * uCam0.w * uCam0.x,
    far * uCam0.z
  );
}

vec3 leadHue(vec2 p, int key) {
  vec2 uv = uvOf(p);
  float b1 = -1.0;
  int c1 = 0;
  float baseLayer = float(key * 8);
  for (int c = 0; c < 8; c++) {
    float v = textureLod(uDen, vec3(uv, baseLayer + float(c)), 0.0).r;
    if (v > b1) { b1 = v; c1 = c; }
  }
  return uCat[c1];
}

void topTwo(vec2 p, int key, out int c1, out int c2, out float blend) {
  vec2 uv = uvOf(p);
  float b1 = -1.0;
  float b2 = -1.0;
  c1 = 0;
  c2 = 0;
  float baseLayer = float(key * 8);
  for (int c = 0; c < 8; c++) {
    float v = textureLod(uDen, vec3(uv, baseLayer + float(c)), 0.0).r;
    if (v > b1) { b2 = b1; c2 = c1; b1 = v; c1 = c; }
    else if (v > b2) { b2 = v; c2 = c; }
  }
  float q = max(b2, 0.0) / max(b1, 1e-6);
  float q4 = q * q * q * q;
  blend = q4 / (1.0 + q4);
}
`;

  // -------------------------------------------------------------------------
  // Pass 0: Bioluminescent Pigment-Drift Wash (320x240 RGBA16F ping-pong)
  // -------------------------------------------------------------------------
  const WASH_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  float x = float((gl_VertexID & 1) << 2) - 1.0;
  float y = float((gl_VertexID & 2) << 1) - 1.0;
  vUv = vec2(x * 0.5 + 0.5, y * 0.5 + 0.5);
  gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

  const WASH_FS = COMMON_HEAD + `
in vec2 vUv;
out vec4 fragColor;
void main() {
  float sh = uPar4.w;
  vec2 p = vec2(vUv.x, vUv.y * sh);
  float t = uPar2.x;
  float dt = uPar6.x;
  vec2 vel = 0.017 * vec2(
    sin(p.y * 11.0 + t * 0.7) + 0.6 * sin(p.y * 27.0 - t * 1.3 + p.x * 5.0),
    cos(p.x * 11.0 - t * 0.6) + 0.6 * cos(p.x * 25.0 + t * 1.1 - p.y * 6.0)
  );
  vec2 prevUv = clamp((p - vel * dt) / vec2(1.0, sh), vec2(0.0), vec2(1.0));
  vec4 d = textureLod(uDye, prevUv, 0.0);
  float live = uPar6.y;
  d = max(d * exp(-dt * mix(4.5, 0.6, live)) - vec4(dt * mix(0.35, 0.03, live)), vec4(0.0));
  float rise = surfAt(p).x - uPar0.x;
  if (rise > 0.0) {
    fragColor = vec4(0.0);
    return;
  }
  float e = smoothstep(-1.7, -0.06, rise) * live * dt * 4.8;
  if (e > 0.0) {
    vec3 h = mix(leadHue(p, 0), leadHue(p, 1), uPar1.w);
    d += vec4(h, 1.0) * e * (1.0 - d.a);
  }
  fragColor = d;
}
`;

  // -------------------------------------------------------------------------
  // Pass 1A: Translucent Volumetric Plasma Terrain Shell + Incandescent Contours
  // -------------------------------------------------------------------------
  const TERRAIN_VS = COMMON_HEAD + `
layout(location = 0) in vec2 aNode;
out vec2 vW;
out float vZ;
void main() {
  vec2 p = aNode * uPar4.z;
  float z = zOf(p);
  vW = p;
  vZ = z;
  gl_Position = clipOf(proj(vec3(p, z)));
}
`;

  const TERRAIN_FS = COMMON_HEAD + `
in vec2 vW;
in float vZ;
out vec4 fragColor;

vec3 landColLight(vec2 p, int key, float rise, vec2 slope) {
  int c1, c2;
  float blend;
  topTwo(p, key, c1, c2, blend);
  int iso = int(floor(uPar1.z + 0.5));
  float off1 = (iso >= 0 && c1 != iso) ? uPar3.z : 0.0;
  float off2 = (iso >= 0 && c2 != iso) ? uPar3.z : 0.0;
  vec3 h1 = mix(uCat[c1], uGrey, off1);
  vec3 h2 = mix(uCat[c2], uGrey, off2);
  vec3 hue = blend > 0.02 ? mix(h1, h2, blend) : h1;
  float lift = clamp(rise / max(uPar3.x, 1.0), 0.0, 1.0);
  vec3 base = mix(uPaper, hue, mix(0.36, 0.30, off1) + 0.40 * lift);
  if (uPar4.y > 0.0 && c1 == int(floor(uPar4.x + 0.5))) {
    base = mix(base, uGlint, 0.20 * uPar4.y);
  }
  float lit = (0.653 * slope.x - 0.271 * slope.y + 0.70710678) / sqrt(dot(slope, slope) + 1.0) / 0.70710678;
  if (lit < 1.0) return mix(base, uShade, min(0.50, (1.0 - lit) * 0.62));
  return mix(base, uGlint, min(0.45, (lit - 1.0) * 0.80));
}

void landInfoDark(vec2 p, int key, float rise, vec2 slope, out vec3 shellCol, out vec3 hueLinOut, out float offOut) {
  int c1, c2;
  float blend;
  topTwo(p, key, c1, c2, blend);
  int iso = int(floor(uPar1.z + 0.5));
  float off1 = (iso >= 0 && c1 != iso) ? uPar3.z : 0.0;
  float off2 = (iso >= 0 && c2 != iso) ? uPar3.z : 0.0;

  vec3 l1 = srgbToLin(uCat[c1]);
  vec3 l2 = srgbToLin(uCat[c2]);
  vec3 dimCol = vec3(0.030, 0.044, 0.075);
  vec3 h1 = mix(l1, dimCol, off1 * 0.90);
  vec3 h2 = mix(l2, dimCol, off2 * 0.90);
  vec3 hue = blend > 0.02 ? mix(h1, h2, blend) : h1;

  float lift = clamp(rise / max(uPar3.x, 1.0), 0.0, 1.0);
  vec3 N = normalize(vec3(-slope.x, -slope.y, 1.0));
  vec3 worldP = vec3(p, max(rise, 0.0) * uPar0.y);
  vec3 V = normalize(eyePos() - worldP);
  float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 2.25);

  vec3 L = normalize(vec3(-0.60, 0.30, 0.74));
  float diff = clamp(dot(N, L), 0.0, 1.0);
  float spec = pow(clamp(dot(N, normalize(L + V)), 0.0, 1.0), 20.0);
  float slopeMag = clamp(length(slope) * 0.85, 0.0, 1.0);

  // Velvety deep translucent plasma shell so incandescent contours & 78k crisp particles shine without pastel washout
  vec3 abyss = vec3(0.004, 0.007, 0.016);
  float bodyAmp = mix(0.075 + 0.24 * pow(lift, 0.88), 0.08 + 0.10 * lift, off1);
  vec3 col = mix(abyss, hue, 0.42 + 0.52 * pow(lift, 0.72)) * bodyAmp;
  col += hue * (0.14 * diff * (0.25 + 0.75 * lift) + 0.58 * fres * (0.24 + 0.88 * lift) + 0.12 * slopeMag * lift);
  col += mix(hue, vec3(1.0), 0.50) * (0.16 * spec * (0.30 + 0.70 * lift) * (1.0 - 0.78 * off1));

  if (uPar4.y > 0.0 && c1 == int(floor(uPar4.x + 0.5))) {
    col += hue * (0.38 * uPar4.y) + vec3(0.16, 0.22, 0.28) * fres * uPar4.y;
  }

  shellCol = col;
  hueLinOut = hue;
  offOut = mix(off1, off2, blend > 0.02 ? blend : 0.0);
}

void main() {
  vec3 s = surfAt(vW);
  float habs = s.x;
  float sea = uPar0.x;
  float rise = habs - sea;
  float fw = max(fwidth(habs), 1e-5);
  float dpr = uPar2.w;
  float dark = uPar2.y;
  float km = uPar1.w;
  float cs = uPar1.x;
  float idxStep = uPar1.y;

  // --- Dark Volumetric HDR Shading ---
  vec3 colDark = vec3(0.004, 0.008, 0.018);
  if (dark > 0.001) {
    if (rise > 0.0) {
      vec3 sc0, sc1, h0, h1;
      float o0, o1;
      if (km <= 0.001) {
        landInfoDark(vW, 0, rise, s.yz, sc0, h0, o0);
        colDark = sc0;
      } else if (km >= 0.999) {
        landInfoDark(vW, 1, rise, s.yz, sc1, h1, o1);
        colDark = sc1;
        h0 = h1;
        o0 = o1;
      } else {
        landInfoDark(vW, 0, rise, s.yz, sc0, h0, o0);
        landInfoDark(vW, 1, rise, s.yz, sc1, h1, o1);
        colDark = mix(sc0, sc1, km);
        h0 = mix(h0, h1, km);
        o0 = mix(o0, o1, km);
      }

      float lift = clamp(rise / max(uPar3.x, 1.0), 0.0, 1.0);
      float visMul = mix(1.0, 0.22, o0);

      // Fine sub-contour silk weave (every 1 case) for delicate topographic texture
      float subStep = cs * 0.5;
      float subLev = round(habs / subStep) * subStep;
      float subDh = abs(habs - subLev);
      float subOn = (1.0 - smoothstep(0.0, 0.65 * dpr, subDh / fw)) * step(sea + 0.05, subLev) * step(subDh, 0.35 * subStep);
      colDark += h0 * subOn * (0.11 + 0.14 * lift) * visMul;

      // Measured CONTOUR (2-case) & INDEX (10-case) incandescent filaments
      float lev = round(habs / cs) * cs;
      float dh = abs(habs - lev);
      float kk = round(lev / idxStep);
      bool isIdx = abs(lev - kk * idxStep) < 0.01;
      float wl = (isIdx ? 1.50 : 0.82) * dpr;
      float on = (1.0 - smoothstep(max(wl * 0.45 - 0.45, 0.0), wl * 0.45 + 0.58, dh / fw))
               * step(sea + 1e-4, lev) * step(dh, 0.32 * cs);
      vec3 minorCol = mix(h0, vec3(1.0), 0.16) * (0.68 + 0.42 * lift);
      vec3 majorCol = mix(h0, vec3(1.0), 0.36) * (1.58 + 0.58 * lift);
      vec3 cCol = isIdx ? majorCol : minorCol;
      colDark = mix(colDark, max(colDark, cCol), on * (isIdx ? 0.94 : 0.70) * visMul);
      // Soft halo around major 10-case index rings
      if (isIdx) {
        float halo = exp(-0.22 * pow(dh / max(fw * dpr, 1e-4), 2.0)) * step(sea + 1e-4, lev) * step(dh, 0.42 * cs);
        colDark += h0 * halo * 0.28 * visMul;
      }
    } else {
      // Calibrated abyssal sea floor with subtle dual-scale bathymetric lattice
      vec2 df = max(fwidth(vW), vec2(1e-5));
      vec2 gMaj = abs(fract(vW * 16.0 - 0.5) - 0.5) / (df * 16.0);
      vec2 gMin = abs(fract(vW * 64.0 - 0.5) - 0.5) / (df * 64.0);
      float lineMaj = 1.0 - min(min(gMaj.x, gMaj.y), 1.0);
      float lineMin = 1.0 - min(min(gMin.x, gMin.y), 1.0);
      float edgeMask = smoothstep(0.0, 0.015, vW.x) * smoothstep(1.0, 0.985, vW.x)
                     * smoothstep(0.0, 0.015, vW.y) * smoothstep(uPar4.w, uPar4.w - 0.015, vW.y);
      float shadowBoost = mix(1.0, 1.55, uPar6.z);
      vec2 dc = (vW / vec2(1.0, uPar4.w)) - vec2(0.5);
      colDark = vec3(0.0032, 0.0060, 0.0145) * (1.0 - 0.32 * dot(dc, dc));
      colDark += vec3(0.036, 0.078, 0.145) * lineMaj * 0.36 * edgeMask * shadowBoost;
      colDark += vec3(0.020, 0.044, 0.088) * lineMin * 0.15 * edgeMask * shadowBoost;

      // Subtle underwater coastal bathymetry glow radiating just outside shorelines
      float shoreGlow = smoothstep(-2.4, 0.0, rise);
      if (shoreGlow > 0.001) {
        vec3 nearHue = srgbToLin(mix(leadHue(vW, 0), leadHue(vW, 1), km));
        colDark += nearHue * (shoreGlow * shoreGlow) * 0.12;
      }

      // Bioluminescent pigment-drift wash while hills submerge during Raw -> Field erased morph
      if (uPar5.z > 0.5) {
        vec4 dye = textureLod(uDye, vW / vec2(1.0, uPar4.w), 0.0);
        float a = clamp(dye.a, 0.0, 1.0);
        if (a > 0.002) {
          vec3 dyeLin = srgbToLin(dye.rgb / max(dye.a, 1e-4));
          colDark += dyeLin * a * 1.15;
        }
      }
    }

    // Incandescent sea-level coastline filament
    float coastW = 1.05 * dpr;
    float coast = 1.0 - smoothstep(max(coastW * 0.45 - 0.45, 0.0), coastW * 0.45 + 0.55, abs(rise) / fw);
    if (coast > 0.001) {
      int c1, c2;
      float bl;
      topTwo(vW, km > 0.5 ? 1 : 0, c1, c2, bl);
      int iso = int(floor(uPar1.z + 0.5));
      float off = (iso >= 0 && c1 != iso) ? uPar3.z : 0.0;
      vec3 cHue = srgbToLin(mix(leadHue(vW, 0), leadHue(vW, 1), km));
      vec3 coastCol = mix(cHue, vec3(0.74, 0.94, 1.0), 0.46) * mix(1.42, 0.28, off);
      colDark = mix(colDark, max(colDark, coastCol), coast * 0.92);
    }
  }

  // --- Light Archival Cartographic Shading (when toggled to Light mode) ---
  vec3 colLight = uSea;
  if (dark < 0.999) {
    if (rise > 0.0) {
      if (km <= 0.001) colLight = landColLight(vW, 0, rise, s.yz);
      else if (km >= 0.999) colLight = landColLight(vW, 1, rise, s.yz);
      else colLight = mix(landColLight(vW, 0, rise, s.yz), landColLight(vW, 1, rise, s.yz), km);

      float lev = round(habs / cs) * cs;
      float dh = abs(habs - lev);
      float kk = round(lev / idxStep);
      bool isIdx = abs(lev - kk * idxStep) < 0.01;
      float wl = (isIdx ? 1.1 : 0.6) * dpr;
      float al = isIdx ? 0.60 : 0.30;
      float on = (1.0 - smoothstep(max(wl * 0.5 - 0.5, 0.0), wl * 0.5 + 0.5, dh / fw))
               * step(sea + 1e-4, lev) * step(dh, 0.3 * cs);
      colLight = mix(colLight, uInk, on * al);
    } else if (uPar5.z > 0.5) {
      vec4 dye = textureLod(uDye, vW / vec2(1.0, uPar4.w), 0.0);
      float a = clamp(dye.a, 0.0, 1.0);
      colLight = mix(colLight, mix(colLight, dye.rgb / max(dye.a, 1e-4), 0.85), a);
    }
    float coastL = 1.0 - smoothstep(max(0.55 * dpr - 0.5, 0.0), 0.55 * dpr + 0.5, abs(rise) / fw);
    colLight = mix(colLight, uInk, coastL * 0.82);
  }

  fragColor = vec4(mix(colLight, colDark, dark), 1.0);
}
`;

  // -------------------------------------------------------------------------
  // Pass 1B: Dark-Glass Isometric Slab Skirt
  // -------------------------------------------------------------------------
  const SLAB_VS = COMMON_HEAD + `
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aSide;
out float vSide;
out float vDepthFrac;
void main() {
  vSide = aSide;
  vDepthFrac = clamp(-aPos.z / max(uPar3.w, 1e-4), 0.0, 1.0);
  gl_Position = clipOf(proj(aPos));
}
`;

  const SLAB_FS = COMMON_HEAD + `
in float vSide;
in float vDepthFrac;
out vec4 fragColor;
void main() {
  vec3 colLight = mix(uSlabA, uSlabB, step(0.5, vSide));
  vec3 topGlass = mix(vec3(0.016, 0.030, 0.058), vec3(0.010, 0.020, 0.042), step(0.5, vSide));
  vec3 botGlass = vec3(0.003, 0.005, 0.012);
  vec3 colDark = mix(topGlass, botGlass, pow(vDepthFrac, 0.72));
  // Subtle sapphire top-edge specular lip
  float topLip = exp(-16.0 * vDepthFrac);
  colDark += vec3(0.04, 0.09, 0.16) * topLip;
  fragColor = vec4(mix(colLight, colDark, uPar2.y), 1.0);
}
`;

  // -------------------------------------------------------------------------
  // Pass 1C: 78,400 GPU-Sampled Additive Volumetric Manifold Micro-Particles
  // -------------------------------------------------------------------------
  const PARTICLE_VS = COMMON_HEAD + `
layout(location = 0) in vec4 aSample; // (u, v, stratum 0|1|2, seed 0..1)
out vec4 vColor;

void main() {
  float dark = uPar2.y;
  if (dark < 0.02) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec4(0.0);
    return;
  }

  vec2 p = vec2(aSample.x, aSample.y * uPar4.w);
  float stratum = aSample.z;
  float seed = aSample.w;
  float dpr = uPar2.w;
  float km = uPar1.w;
  float zoomF = sqrt(clamp(uPar6.w, 0.7, 3.0));

  vec3 s = surfAt(p);
  float habs = s.x;
  float rise = habs - uPar0.x;

  // Sea particles: suppress >91% to keep obsidian sea razor-clean; keep sparse abyssal stardust
  if (rise <= 0.0) {
    if (stratum > 0.5) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      vColor = vec4(0.0);
      return;
    }
    float keepThr = mix(0.92, 0.76, uPar6.z * smoothstep(-6.0, 0.0, rise));
    if (seed < keepThr) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      vColor = vec4(0.0);
      return;
    }
    vec4 q = proj(vec3(p, 0.0006));
    q.z -= 0.002;
    gl_Position = clipOf(q);
    gl_PointSize = clamp((1.25 + 0.9 * fract(seed * 23.1)) * dpr * zoomF, 1.0, 4.5);
    vec3 starCol = mix(vec3(0.16, 0.36, 0.68), srgbToLin(mix(leadHue(p, 0), leadHue(p, 1), km)), smoothstep(-3.0, 0.0, rise) * 0.55);
    float a = (0.045 + 0.045 * smoothstep(-3.0, 0.0, rise)) * dark;
    vColor = vec4(starCol, a);
    return;
  }

  // Cull upper strata on low foothills so veils & sparks crown real elevation
  if (stratum > 0.5 && stratum < 1.5 && rise < 1.1) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec4(0.0);
    return;
  }
  if (stratum > 1.5 && rise < 2.8) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec4(0.0);
    return;
  }

  // Exact category blending & keyMix on GPU
  int c1a, c2a, c1b, c2b;
  float ba, bb;
  int iso = int(floor(uPar1.z + 0.5));
  vec3 hue = vec3(0.0);
  float off = 0.0;
  float hoverBoost = 0.0;
  int hov = int(floor(uPar4.x + 0.5));

  if (km <= 0.001) {
    topTwo(p, 0, c1a, c2a, ba);
    float o1 = (iso >= 0 && c1a != iso) ? uPar3.z : 0.0;
    float o2 = (iso >= 0 && c2a != iso) ? uPar3.z : 0.0;
    hue = ba > 0.02 ? mix(srgbToLin(uCat[c1a]), srgbToLin(uCat[c2a]), ba) : srgbToLin(uCat[c1a]);
    off = mix(o1, o2, ba > 0.02 ? ba : 0.0);
    if (uPar4.y > 0.0 && c1a == hov) hoverBoost = uPar4.y;
  } else if (km >= 0.999) {
    topTwo(p, 1, c1b, c2b, bb);
    float o1 = (iso >= 0 && c1b != iso) ? uPar3.z : 0.0;
    float o2 = (iso >= 0 && c2b != iso) ? uPar3.z : 0.0;
    hue = bb > 0.02 ? mix(srgbToLin(uCat[c1b]), srgbToLin(uCat[c2b]), bb) : srgbToLin(uCat[c1b]);
    off = mix(o1, o2, bb > 0.02 ? bb : 0.0);
    if (uPar4.y > 0.0 && c1b == hov) hoverBoost = uPar4.y;
  } else {
    topTwo(p, 0, c1a, c2a, ba);
    topTwo(p, 1, c1b, c2b, bb);
    vec3 ha = ba > 0.02 ? mix(srgbToLin(uCat[c1a]), srgbToLin(uCat[c2a]), ba) : srgbToLin(uCat[c1a]);
    vec3 hb = bb > 0.02 ? mix(srgbToLin(uCat[c1b]), srgbToLin(uCat[c2b]), bb) : srgbToLin(uCat[c1b]);
    hue = mix(ha, hb, km);
    float oa = (iso >= 0 && c1a != iso) ? uPar3.z : 0.0;
    float ob = (iso >= 0 && c1b != iso) ? uPar3.z : 0.0;
    off = mix(oa, ob, km);
  }

  hue = mix(hue, vec3(0.08, 0.13, 0.24), off * 0.85);
  float isoMul = mix(1.0, 0.14, off);
  float lift = clamp(rise / max(uPar3.x, 1.0), 0.0, 1.0);
  float slopeMag = clamp(length(s.yz) * 0.72, 0.0, 1.0);

  // Subtle harmonic alignment along topographic elevation flow lines
  float contourBand = 0.58 + 0.42 * pow(0.5 + 0.5 * cos(habs * 3.14159265), 4.0);
  float breath = 1.0 + uPar5.w * 0.06 * sin(uPar2.x * 1.1 + seed * 6.283185);
  float shimmer = 0.80 + 0.40 * fract(seed * 13.73);

  float z = rise * uPar0.y;
  float sz = 1.6;
  float alpha = 0.18;
  vec3 col = hue;

  if (stratum < 0.5) {
    // Stratum 0: Crisp starry manifold micro-particles hugging the translucent plasma shell
    z += 0.00085;
    sz = (1.15 + 1.05 * fract(seed * 7.13) + 0.50 * lift) * dpr * zoomF;
    alpha = (0.11 + 0.18 * pow(lift, 0.80) + 0.14 * slopeMag) * contourBand * smoothstep(0.0, 1.2, rise);
    col = hue * (0.98 + 0.45 * lift + 0.35 * hoverBoost);
  } else if (stratum < 1.5) {
    // Stratum 1: Gossamer floating upper ridge veil (multi-layered ethereal depth)
    float veilH = (0.0046 + 0.0105 * pow(lift, 0.8) * (0.45 + 0.55 * fract(seed * 17.3))) * smoothstep(1.1, 5.5, rise);
    z += veilH * breath;
    sz = (1.05 + 0.90 * fract(seed * 11.3) + 0.35 * lift) * dpr * zoomF;
    alpha = (0.055 + 0.115 * lift + 0.08 * slopeMag) * smoothstep(1.1, 5.5, rise);
    col = mix(hue, vec3(0.84, 0.96, 1.0), 0.18) * (0.92 + 0.42 * lift + 0.30 * hoverBoost);
  } else {
    // Stratum 2: Crystalline high-ridge & summit micro-sparks
    z += 0.0020 + 0.0048 * fract(seed * 31.7) * lift;
    sz = (1.75 + 1.40 * fract(seed * 19.7) + 0.65 * lift) * dpr * zoomF;
    alpha = (0.28 + 0.44 * lift) * smoothstep(2.6, 9.0, rise);
    col = mix(hue, vec3(1.0), 0.42) * (1.45 + 0.70 * lift + 0.45 * hoverBoost);
  }

  vec4 q = proj(vec3(p, z));
  q.z -= 0.0028; // cleanly clears front terrain mesh while remaining occluded behind foreground hills
  gl_Position = clipOf(q);
  gl_PointSize = clamp(sz, 1.05, 11.0);
  vColor = vec4(col, alpha * shimmer * breath * isoMul * dark);
}
`;

  const PARTICLE_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 fragColor;
void main() {
  vec2 uv = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(uv, uv);
  if (r2 > 1.0) discard;
  float core = exp(-9.2 * r2);
  float aura = 0.54 * exp(-2.35 * r2);
  float w = vColor.a;
  vec3 col = vColor.rgb * (core * 0.96 + aura) * w + vec3(core * 0.22 * w);
  fragColor = vec4(col, 1.0);
}
`;

  // -------------------------------------------------------------------------
  // Pass 1D: Screen-Space Extruded Anti-Aliased 3D Arcs, Stems & Isometric Frame
  // -------------------------------------------------------------------------
  const LINES_VS = COMMON_HEAD + `
layout(location = 0) in vec3 aA;
layout(location = 1) in vec3 aB;
layout(location = 2) in vec4 aM0;   // width, colCode, alpha, dashFreq
layout(location = 3) in vec4 aM1;   // s0, s1, group (0 static, 1 sel, 2 links), phase
layout(location = 4) in vec2 aLand; // landFollowA, landFollowB

out float vAcross;
out float vS;
out vec4 vLook;   // colCode, alpha, dashFreq, width
out vec2 vGrow;   // group, phase

void main() {
  vec4 pa = proj(vec3(aA.xy, aA.z + aLand.x * zOf(aA.xy)));
  vec4 pb = proj(vec3(aB.xy, aB.z + aLand.y * zOf(aB.xy)));
  float endF = float(gl_VertexID & 1);
  float side = float((gl_VertexID >> 1) & 1) * 2.0 - 1.0;
  vec2 dir = pb.xy - pa.xy;
  float len = length(dir);
  dir = len > 1e-5 ? dir / len : vec2(1.0, 0.0);

  bool isGlowArc = (aM1.z > 0.5) && (abs(aM0.y - 2.0) > 0.5) && (uPar2.y > 0.5);
  float glowPad = isGlowArc ? (aM1.z < 1.5 ? 4.2 : (abs(aM0.y - 1.0) < 0.5 ? 3.2 : 1.8)) : 1.0;
  float halfW = aM0.x * 0.5 + glowPad;
  vec2 px = mix(pa.xy, pb.xy, endF)
          + vec2(-dir.y, dir.x) * side * halfW
          + dir * (endF * 2.0 - 1.0) * 0.40;

  float depBias = aM1.z > 0.5 ? 0.010 : 0.006;
  gl_Position = vec4(ndcOf(px), depthNdcOf(mix(pa.z, pb.z, endF) - depBias), 1.0);
  vAcross = side * halfW;
  vS = mix(aM1.x, aM1.y, endF);
  vLook = vec4(aM0.y, aM0.z, aM0.w, aM0.x);
  vGrow = vec2(aM1.z, aM1.w);
}
`;

  const LINES_FS_BODY = `
in float vAcross;
in float vS;
in vec4 vLook;
in vec2 vGrow;
out vec4 fragColor;

vec3 lineColor(float code, float grp, float dark) {
  // Light mode preserves crisp editorial survey inks
  vec3 colL = uInk;
  if (code >= 9.5) {
    int c = clamp(int(floor(code - 10.0 + 0.5)), 0, 7);
    colL = mix(uInk, uCat[c], 0.45);
  } else if (code > 2.5) {
    colL = uInk2;
  } else if (code > 1.5) {
    colL = uPaper;
  } else if (code > 0.5) {
    colL = uRevise;
  }

  // Dark volumetric HDR mode
  vec3 colD = vec3(0.45, 0.92, 1.0) * 2.15; // code 0: incandescent electric cyan-white beam
  if (code >= 9.5) {
    int c = clamp(int(floor(code - 10.0 + 0.5)), 0, 7);
    vec3 cLin = srgbToLin(uCat[c]);
    float boost = grp < 1.5 ? 2.10 : 1.35;
    colD = mix(cLin, vec3(0.86, 0.97, 1.0), grp < 1.5 ? 0.42 : 0.26) * boost;
  } else if (code > 2.5) {
    colD = vec3(0.32, 0.46, 0.66); // code 3: crisp subtle isometric frame & pin stems
  } else if (code > 1.5) {
    colD = vec3(0.003, 0.005, 0.012); // code 2: dark obsidian halo under arcs
  } else if (code > 0.5) {
    colD = srgbToLin(uRevise) * 2.25; // code 1: incandescent neon rose-crimson miss arc
  }
  return mix(colL, colD, dark);
}

void evalLine(float hiddenScale) {
  float dark = uPar2.y;
  float w = vLook.w;
  float ad = abs(vAcross);
  float code = vLook.x;
  float grp = vGrow.x;

  // Outward growth animation for arcs
  float g = grp > 1.5 ? uPar5.x : (grp > 0.5 ? uPar3.y : 1.0);
  float reach = clamp(g * 2.0 - vGrow.y, 0.0, 1.0);
  float grown = step(vS, reach + step(1.0, reach) * 0.01);
  if (grown < 0.5) discard;

  float dashMask = 1.0;
  if (vLook.z > 0.5) {
    float f = fract(vS * vLook.z);
    dashMask = smoothstep(0.0, 0.08, f) * (1.0 - smoothstep(0.54, 0.64, f));
  }

  float coreA = 1.0 - smoothstep(max(w * 0.5 - 0.5, 0.0), w * 0.5 + 0.55, ad);
  bool isGlowArc = (grp > 0.5) && (abs(code - 2.0) > 0.5) && (dark > 0.5);

  vec3 col = lineColor(code, grp, dark);
  float a = coreA * vLook.y * dashMask;

  if (isGlowArc) {
    float sigma = grp < 1.5 ? 2.4 : (abs(code - 1.0) < 0.5 ? 1.85 : 1.25);
    float aura = exp(-(ad * ad) / (2.0 * sigma * sigma)) * (grp < 1.5 ? 0.56 : 0.36);
    // Hot white-tinted center along selected & miss beams
    float hotCore = (1.0 - smoothstep(0.0, max(w * 0.35, 0.6), ad));
    if (grp < 1.5 || abs(code - 1.0) < 0.5) {
      col = mix(col, col * 1.35 + vec3(0.35), hotCore * 0.55);
    }
    a = max(coreA, aura) * vLook.y * dashMask;
  }

  a *= hiddenScale;
  if (a < 0.004) discard;
  fragColor = vec4(col, a);
}
`;

  const LINES_FS = COMMON_HEAD + LINES_FS_BODY + `
void main() { evalLine(1.0); }
`;

  const LINES_HID_FS = COMMON_HEAD + LINES_FS_BODY + `
void main() { evalLine(0.24); }
`;

  // -------------------------------------------------------------------------
  // Pass 1E: 512 Luminous Case Beacon Jewels + Selected/Twin Target Reticles
  // -------------------------------------------------------------------------
  const PINS_VS_BODY = `
layout(location = 0) in vec2 aXY;
layout(location = 1) in vec2 aCats;
layout(location = 2) in vec2 aKind;

out vec2 vAt;
out vec4 vLook; // cd, ca, kind, radius

void emitPin(bool hiddenPass) {
  float kind = hiddenPass ? min(aKind.x, 0.0) : aKind.x;
  if (kind < -0.5) {
    gl_Position = vec4(2.0, 2.0, 0.5, 1.0);
    vAt = vec2(0.0);
    vLook = vec4(0.0);
    return;
  }
  vec4 q = proj(vec3(aXY, zOf(aXY) + uPar2.z));
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  float r0 = uPar5.y;
  float r = r0;
  float padExtra = 3.2;
  if (kind > 1.5) {
    r = r0 * 2.35;
    padExtra = 9.5; // room for outer glowing reticle ring on selected case
  } else if (kind > 0.5) {
    r = r0 * 1.85;
    padExtra = 7.0; // room for corona ring on cross-field twins / hover
  }
  if (hiddenPass) {
    r = r0 * 0.80;
    padExtra = 2.0;
  }
  float pad = r + padExtra;
  float dep = kind > 0.5 ? -1.6 : (q.z - 0.012);
  gl_Position = vec4(ndcOf(q.xy + c * pad), depthNdcOf(dep), 1.0);
  vAt = c * pad;
  vLook = vec4(aCats, kind, r);
}
`;

  const PINS_VS = COMMON_HEAD + PINS_VS_BODY + `void main() { emitPin(false); }`;
  const PINS_HID_VS = COMMON_HEAD + PINS_VS_BODY + `void main() { emitPin(true); }`;

  const PINS_FS = COMMON_HEAD + `
in vec2 vAt;
in vec4 vLook;
out vec4 fragColor;

void main() {
  float d = length(vAt);
  float r = vLook.w;
  float kind = vLook.z;
  float dark = uPar2.y;

  int cd = clamp(int(floor(vLook.x + 0.5)), 0, 7);
  int ca = clamp(int(floor(vLook.y + 0.5)), 0, 7);
  vec3 colSrgb = mix(uCat[cd], uCat[ca], uPar1.w);
  vec3 colLin = srgbToLin(colSrgb);

  int iso = int(floor(uPar1.z + 0.5));
  int nowCat = uPar1.w > 0.5 ? ca : cd;
  float dimAmt = (iso >= 0 && nowCat != iso) ? uPar3.z : 0.0;
  bool hot = kind > 0.5;
  bool sel = kind > 1.5;

  // Light archival pin
  vec4 outLight = vec4(0.0);
  if (dark < 0.999) {
    float rimW = hot ? (sel ? 2.4 : 1.4) : 0.6;
    float rimA = hot ? 1.0 : 0.55;
    float inside = 1.0 - smoothstep(r - 0.5, r + 0.5, d);
    float rim = smoothstep(r - rimW - 0.5, r - rimW + 0.5, d) * rimA;
    float aL = inside * mix(1.0, 0.13, hot ? 0.0 : dimAmt);
    outLight = vec4(mix(colSrgb, uInk, rim), aL);
  }

  // Dark volumetric HDR jewel beacon
  vec4 outDark = vec4(0.0);
  if (dark > 0.001) {
    float visMul = hot ? 1.0 : mix(1.0, 0.14, dimAmt);
    float collarR = r + (sel ? 2.1 : (hot ? 1.75 : 0.85));
    float collar = (1.0 - smoothstep(collarR - 0.45, collarR + 0.45, d));
    float inner = (1.0 - smoothstep(r - 0.55, r + 0.35, d));
    float specSpot = exp(-2.4 * (d * d) / max(r * r * 0.25, 0.5));

    vec3 darkCollar = vec3(0.003, 0.005, 0.012);
    float hdrGain = sel ? 2.35 : (hot ? 1.90 : 1.22);
    vec3 jewel = colLin * hdrGain + vec3(0.48) * specSpot * (hot ? 1.0 : 0.40);
    if (sel) jewel = mix(jewel, vec3(1.65, 1.95, 2.25), specSpot * 0.60);

    vec3 rgb = mix(darkCollar, jewel, inner);
    float aD = collar * visMul;

    // Soft outer glow halo around beacon
    float haloSigma = sel ? (r * 1.20) : (hot ? (r * 1.00) : (r * 0.72));
    float halo = exp(-(d * d) / max(2.0 * haloSigma * haloSigma, 1.0)) * (sel ? 0.58 : (hot ? 0.40 : 0.14)) * visMul;
    if (d > r * 0.85) {
      rgb = mix(colLin * (sel ? 1.70 : 1.30), rgb, collar);
      aD = max(aD, halo);
    }

    // Precision outer glowing target reticle ring on selected case & twins
    if (hot) {
      float ringR = r + (sel ? 5.2 : 3.6);
      float ringW = sel ? 1.45 : 1.05;
      float ring = 1.0 - smoothstep(ringW * 0.4, ringW * 0.4 + 0.7, abs(d - ringR));
      if (ring > 0.01) {
        vec3 ringCol = mix(colLin, vec3(0.75, 0.96, 1.0), sel ? 0.75 : 0.55) * (sel ? 2.25 : 1.75);
        rgb = mix(rgb, ringCol, ring);
        aD = max(aD, ring * (sel ? 0.98 : 0.84));
      }
    }

    outDark = vec4(rgb, clamp(aD, 0.0, 1.0));
  }

  vec4 outC = mix(outLight, outDark, dark);
  if (outC.a < 0.004) discard;
  fragColor = outC;
}
`;

  const PINS_HID_FS = COMMON_HEAD + `
in vec2 vAt;
in vec4 vLook;
out vec4 fragColor;

void main() {
  float d = length(vAt);
  float r = vLook.w;
  int cd = clamp(int(floor(vLook.x + 0.5)), 0, 7);
  int ca = clamp(int(floor(vLook.y + 0.5)), 0, 7);
  vec3 colSrgb = mix(uCat[cd], uCat[ca], uPar1.w);
  vec3 col = mix(colSrgb, srgbToLin(colSrgb) * 0.75, uPar2.y);

  int iso = int(floor(uPar1.z + 0.5));
  int nowCat = uPar1.w > 0.5 ? ca : cd;
  float dimAmt = (iso >= 0 && nowCat != iso) ? uPar3.z : 0.0;
  float a = (1.0 - smoothstep(r - 0.5, r + 0.5, d)) * mix(0.18, 0.05, dimAmt);
  if (a < 0.004) discard;
  fragColor = vec4(col, a);
}
`;

  // -------------------------------------------------------------------------
  // Post-Process Passes 2, 3, 4: Soft-Knee Bright, 9-Tap Gaussian Blur,
  // ACES Filmic Composite + Optical Magnifier Loupe + Ripple Shockwaves
  // -------------------------------------------------------------------------
  const QUAD_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  float x = float((gl_VertexID & 1) << 2) - 1.0;
  float y = float((gl_VertexID & 2) << 1) - 1.0;
  vUv = vec2(x * 0.5 + 0.5, y * 0.5 + 0.5);
  gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

  const BRIGHT_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene;
uniform float uThreshold;
uniform float uKnee;
out vec4 fragColor;
void main() {
  vec3 c = texture(uScene, vUv).rgb;
  float peak = max(c.r, max(c.g, c.b));
  float soft = clamp(peak - uThreshold + uKnee, 0.0, 2.0 * uKnee);
  soft = (soft * soft) / max(4.0 * uKnee, 1e-4);
  float contrib = max(soft, peak - uThreshold) / max(peak, 1e-4);
  fragColor = vec4(max(c * contrib, vec3(0.0)), 1.0);
}
`;

  const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uStep;
out vec4 fragColor;
void main() {
  vec3 s = texture(uTex, vUv).rgb * 0.227027;
  s += (texture(uTex, vUv + uStep * 1.0).rgb + texture(uTex, vUv - uStep * 1.0).rgb) * 0.1945946;
  s += (texture(uTex, vUv + uStep * 2.0).rgb + texture(uTex, vUv - uStep * 2.0).rgb) * 0.1216216;
  s += (texture(uTex, vUv + uStep * 3.0).rgb + texture(uTex, vUv - uStep * 3.0).rgb) * 0.054054;
  s += (texture(uTex, vUv + uStep * 4.0).rgb + texture(uTex, vUv - uStep * 4.0).rgb) * 0.016216;
  fragColor = vec4(s, 1.0);
}
`;

  const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uBloomTight;
uniform sampler2D uBloomWide;
uniform vec4 uRes;       // tw, th, dpr, time
uniform vec4 uLens;      // cx*dpr, cy*dpr, R*dpr, M (top-down CSS*dpr coords)
uniform vec4 uInk;       // ink rgb, dark (0..1)
uniform vec4 uBloomPar;  // tightWeight, wideWeight, exposure, vignette
uniform vec4 uMisc;      // ringSpeed*dpr, 0, 0, 0
uniform vec4 uRings[4];  // x*dpr, y*dpr, age, amp
out vec4 fragColor;

vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

// Exact inverse barrel-lens warp matching app.js lensed(x, y) + transient click ripples
vec2 bendCss(vec2 p, float chromaK) {
  vec2 q = p;
  for (int i = 0; i < 4; i++) {
    vec4 r = uRings[i];
    if (r.w > 0.0001) {
      vec2 d = q - r.xy;
      float dist = length(d);
      float front = r.z * uMisc.x;
      float e = (dist - front) / (26.0 * uRes.z);
      float f = exp(-e * e) * r.w;
      q -= (d / max(dist, 1e-3)) * f * 11.0 * uRes.z * chromaK;
    }
  }
  if (uLens.w > 1.001) {
    vec2 d = q - uLens.xy;
    float rr = length(d) / max(uLens.z, 1.0);
    if (rr < 1.0) {
      q = uLens.xy + d * mix(1.0 / uLens.w, 1.0, smoothstep(0.45, 1.0, rr));
    }
  }
  return q;
}

vec2 cssToUv(vec2 pCss) {
  return clamp(vec2(pCss.x / uRes.x, 1.0 - pCss.y / uRes.y), vec2(0.0), vec2(1.0));
}

void main() {
  vec2 pCss = vec2(vUv.x * uRes.x, (1.0 - vUv.y) * uRes.y);
  vec2 uvR = cssToUv(bendCss(pCss, 1.0));
  vec2 uvG = cssToUv(bendCss(pCss, 0.86));
  vec2 uvB = cssToUv(bendCss(pCss, 0.72));

  vec3 scene = vec3(
    texture(uScene, uvR).r,
    texture(uScene, uvG).g,
    texture(uScene, uvB).b
  );

  float dark = uInk.w;
  vec3 bloomT = texture(uBloomTight, uvG).rgb;
  vec3 bloomW = texture(uBloomWide, uvG).rgb;

  // Dark volumetric HDR -> Dual-Scale Gaussian Bloom -> ACES Filmic -> sRGB gamma
  vec3 hdr = scene + bloomT * uBloomPar.x + bloomW * uBloomPar.y;
  vec2 nd = vUv * 2.0 - 1.0;
  hdr *= (1.0 - uBloomPar.w * dot(nd, nd));
  vec3 darkOut = pow(aces(max(hdr * uBloomPar.z, vec3(0.0))), vec3(1.0 / 2.2));

  // Blend smoothly with crisp direct light-paper output when Light mode is toggled
  vec3 col = mix(clamp(scene, 0.0, 1.0), darkOut, dark);

  // Sleek precision optical magnifier glass bezel rim & subtle lens depth
  if (uLens.w > 1.001) {
    float strength = clamp((uLens.w - 1.0) * 4.0, 0.0, 1.0);
    vec2 d = pCss - uLens.xy;
    float dist = length(d);
    float rr = dist / max(uLens.z, 1.0);
    float innerShade = smoothstep(0.76, 1.0, rr) * step(rr, 1.0) * 0.16 * strength;
    col *= (1.0 - innerShade * dark);

    float rimDist = abs(rr - 1.0) * uLens.z;
    float rim = (1.0 - smoothstep(0.0, 1.55 * uRes.z, rimDist)) * strength;
    float outerGlow = exp(-0.08 * pow(rimDist / max(uRes.z, 1.0), 2.0)) * 0.28 * strength * dark;
    // Delicate top-left optical specular arc on the glass bezel
    float specArc = pow(max(0.0, dot(normalize(d + vec2(1e-4)), normalize(vec2(-0.65, -0.76)))), 6.0);
    vec3 bezelDark = mix(vec3(0.28, 0.72, 0.98), vec3(0.92, 0.98, 1.0), specArc * 0.75);
    vec3 bezelCol = mix(uInk.rgb, bezelDark, dark);
    col = mix(col, bezelCol, rim * mix(0.55, 0.88, dark));
    col += vec3(0.18, 0.58, 0.92) * outerGlow;
  }

  fragColor = vec4(col, 1.0);
}
`;

  // -------------------------------------------------------------------------
  // Engine State & Telemetry
  // -------------------------------------------------------------------------
  const G = {
    ok: false,
    why: "",
    errors: [],
    onLost: null,
    isWebGL2: false,
    floatFbo: false,
    particleCount: 0,
    rendererName: "",
  };

  let gl = null, canvas = null;
  let progWash, progTerrain, progSlab, progParticles, progLines, progLinesHid, progPins, progPinsHid;
  let progBright, progBlur, progComposite;

  let surfTex = null, denTex = null, blankDyeTex = null;
  let washRT = [null, null], washAt = 0, washLive = false;
  let sceneRT = null, brightRT = null, tightRT = [null, null], wideRT = [null, null];
  let tw = 0, th = 0;

  let terrainVao = null, terrainVbo = null, terrainIbo = null, nIdx = 0;
  let slabVao = null, slabVbo = null;
  let particleVao = null, particleVbo = null;
  let quadVao = null;

  const bufs = {}; // named instanced VAO/VBO entries: { vao, vbo, n, cap, kind }
  const pal = { cur: null, to: null, dark: 1 };
  let shown = null;

  function logErr(msg) {
    G.errors.push(String(msg));
    console.error("relief WebGL2:", msg);
  }

  function compileShader(type, src, label) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(sh) || "compile error";
      logErr(label + ": " + info);
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  function linkProgram(vsSrc, fsSrc, label) {
    const vs = compileShader(gl.VERTEX_SHADER, vsSrc, label + " VS");
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc, label + " FS");
    if (!vs || !fs) return null;
    const p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const info = gl.getProgramInfoLog(p) || "link error";
      logErr(label + " link: " + info);
      gl.deleteProgram(p);
      return null;
    }
    const u = {};
    const nU = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < nU; i++) {
      const info = gl.getActiveUniform(p, i);
      if (!info) continue;
      const base = info.name.replace(/\[0\]$/, "");
      u[base] = gl.getUniformLocation(p, base);
    }
    return { p, u };
  }

  function createRT(w, h, useFloat, withDepth) {
    w = Math.max(2, w | 0);
    h = Math.max(2, h | 0);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const internalFmt = useFloat ? gl.RGBA16F : gl.RGBA8;
    const type = useFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    let depthRb = null;
    if (withDepth) {
      depthRb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
    }

    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return { fbo, tex, depthRb, w, h, ok };
  }

  function destroyRT(rt) {
    if (!rt) return;
    if (rt.fbo) gl.deleteFramebuffer(rt.fbo);
    if (rt.tex) gl.deleteTexture(rt.tex);
    if (rt.depthRb) gl.deleteRenderbuffer(rt.depthRb);
  }

  // Deterministic PRNG for reproducible 78,400-particle volumetric field
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function buildParticleCloud() {
    const rng = mulberry32(0x50746632);
    const nx0 = 280, ny0 = 210; // 58,800 primary surface manifold micro-particles
    const nx1 = 160, ny1 = 90;  // 14,400 elevated gossamer upper ridge veil particles
    const n2 = 5200;            // 5,200 crystalline ridge & summit spark particles
    const total = nx0 * ny0 + nx1 * ny1 + n2; // 78,400 total GPU-sampled particles
    const data = new Float32Array(total * 4);
    let o = 0;

    for (let j = 0; j < ny0; j++) {
      for (let i = 0; i < nx0; i++) {
        const u = Math.min(0.999, Math.max(0.001, (i + 0.15 + 0.70 * rng()) / nx0));
        const v = Math.min(0.999, Math.max(0.001, (j + 0.15 + 0.70 * rng()) / ny0));
        data[o++] = u;
        data[o++] = v;
        data[o++] = 0.0;
        data[o++] = rng();
      }
    }
    for (let j = 0; j < ny1; j++) {
      for (let i = 0; i < nx1; i++) {
        const u = Math.min(0.998, Math.max(0.002, (i + 0.10 + 0.80 * rng()) / nx1));
        const v = Math.min(0.998, Math.max(0.002, (j + 0.10 + 0.80 * rng()) / ny1));
        data[o++] = u;
        data[o++] = v;
        data[o++] = 1.0;
        data[o++] = rng();
      }
    }
    for (let k = 0; k < n2; k++) {
      data[o++] = 0.004 + 0.992 * rng();
      data[o++] = 0.004 + 0.992 * rng();
      data[o++] = 2.0;
      data[o++] = rng();
    }
    G.particleCount = total;
    return data;
  }

  function setupLineAttrs(vao, vbo) {
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    const stride = 16 * 4;
    // loc 0: aA (vec3, offset 0)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(0, 1);
    // loc 1: aB (vec3, offset 12)
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.vertexAttribDivisor(1, 1);
    // loc 2: aM0 (vec4, offset 24)
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 24);
    gl.vertexAttribDivisor(2, 1);
    // loc 3: aM1 (vec4, offset 40)
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 40);
    gl.vertexAttribDivisor(3, 1);
    // loc 4: aLand (vec2, offset 56)
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 2, gl.FLOAT, false, stride, 56);
    gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);
  }

  function setupPinAttrs(vao, vbo) {
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    const stride = 6 * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, stride, 8);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 16);
    gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);
  }

  function inst(name, data, stride) {
    if (!G.ok) return;
    const n = (data.length / stride) | 0;
    let b = bufs[name];
    if (!b) {
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      const isLine = stride === 16;
      if (isLine) setupLineAttrs(vao, vbo);
      else setupPinAttrs(vao, vbo);
      b = bufs[name] = { vao, vbo, n: 0, cap: 0 };
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.vbo);
    const need = Math.max(256, data.byteLength);
    if (b.cap < need) {
      b.cap = need * 2;
      gl.bufferData(gl.ARRAY_BUFFER, b.cap, gl.DYNAMIC_DRAW);
    }
    if (n > 0) gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    b.n = n;
  }

  async function init(cv) {
    canvas = cv;
    G.errors = [];
    try {
      gl = cv.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true,
      });
      if (!gl) throw new Error("this browser has no WebGL2 context");
      G.isWebGL2 = true;

      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      G.rendererName = dbg
        ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || gl.getParameter(gl.RENDERER))
        : String(gl.getParameter(gl.RENDERER) || "WebGL2");

      cv.addEventListener("webglcontextlost", e => {
        e.preventDefault();
        if (!G.ok) return;
        G.ok = false;
        G.why = "the WebGL2 graphics context was lost";
        if (G.onLost) G.onLost();
      });

      const extFloat = gl.getExtension("EXT_color_buffer_float");
      const extHalf = gl.getExtension("EXT_color_buffer_half_float");
      let useFloat = Boolean(extFloat || extHalf);
      if (useFloat) {
        const probe = createRT(4, 4, true, false);
        useFloat = probe.ok;
        destroyRT(probe);
      }
      G.floatFbo = useFloat;

      // Compile all shader programs
      progWash = linkProgram(WASH_VS, WASH_FS, "WASH");
      progTerrain = linkProgram(TERRAIN_VS, TERRAIN_FS, "TERRAIN");
      progSlab = linkProgram(SLAB_VS, SLAB_FS, "SLAB");
      progParticles = linkProgram(PARTICLE_VS, PARTICLE_FS, "PARTICLES");
      progLines = linkProgram(LINES_VS, LINES_FS, "LINES");
      progLinesHid = linkProgram(LINES_VS, LINES_HID_FS, "LINES_HID");
      progPins = linkProgram(PINS_VS, PINS_FS, "PINS");
      progPinsHid = linkProgram(PINS_HID_VS, PINS_HID_FS, "PINS_HID");
      progBright = linkProgram(QUAD_VS, BRIGHT_FS, "BRIGHT");
      progBlur = linkProgram(QUAD_VS, BLUR_FS, "BLUR");
      progComposite = linkProgram(QUAD_VS, COMPOSITE_FS, "COMPOSITE");

      if (
        !progWash || !progTerrain || !progSlab || !progParticles ||
        !progLines || !progLinesHid || !progPins || !progPinsHid ||
        !progBright || !progBlur || !progComposite || G.errors.length > 0
      ) {
        throw new Error("WebGL2 shader compilation failed: " + G.errors.join("; "));
      }

      // Allocate TEXTURE_2D_ARRAY textures using RGBA16F & R16F (guaranteed LINEAR filterable in WebGL2!)
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

      surfTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, surfTex);
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA16F, GXN, GYN, 2, 0, gl.RGBA, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      denTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, denTex);
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R16F, GXN, GYN, 16, 0, gl.RED, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);

      blankDyeTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, blankDyeTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.bindTexture(gl.TEXTURE_2D, null);

      washRT[0] = createRT(DW, DH, G.floatFbo, false);
      washRT[1] = createRT(DW, DH, G.floatFbo, false);

      // Static 129x97 terrain grid mesh
      const nodes = new Float32Array(NODES * 2);
      for (let j = 0; j < GYN; j++) {
        for (let i = 0; i < GXN; i++) {
          nodes[2 * (j * GXN + i)] = i;
          nodes[2 * (j * GXN + i) + 1] = j;
        }
      }
      const idx = new Uint16Array(NCX * NCY * 6);
      let o = 0;
      for (let j = 0; j < NCY; j++) {
        for (let i = 0; i < NCX; i++) {
          const n = j * GXN + i;
          idx[o++] = n; idx[o++] = n + 1; idx[o++] = n + GXN + 1;
          idx[o++] = n; idx[o++] = n + GXN + 1; idx[o++] = n + GXN;
        }
      }
      nIdx = idx.length;

      terrainVao = gl.createVertexArray();
      gl.bindVertexArray(terrainVao);
      terrainVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, terrainVbo);
      gl.bufferData(gl.ARRAY_BUFFER, nodes, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
      terrainIbo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, terrainIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);

      // Static slab skirt geometry
      const ring = [[0, 0], [1, 0], [1, SH], [0, SH]];
      const slab = [];
      ring.forEach((a, q) => {
        const b = ring[(q + 1) & 3], k = q & 1;
        slab.push(
          a[0], a[1], 0, k, b[0], b[1], 0, k, b[0], b[1], -SLAB, k,
          a[0], a[1], 0, k, b[0], b[1], -SLAB, k, a[0], a[1], -SLAB, k
        );
      });
      slabVao = gl.createVertexArray();
      gl.bindVertexArray(slabVao);
      slabVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, slabVbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(slab), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12);
      gl.bindVertexArray(null);

      // Static 78,400 volumetric manifold micro-particle cloud VBO
      const cloudData = buildParticleCloud();
      particleVao = gl.createVertexArray();
      gl.bindVertexArray(particleVao);
      particleVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, particleVbo);
      gl.bufferData(gl.ARRAY_BUFFER, cloudData, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
      gl.bindVertexArray(null);

      quadVao = gl.createVertexArray();

      const glErr = gl.getError();
      if (glErr !== gl.NO_ERROR) throw new Error("WebGL2 init error code: " + glErr);
      G.ok = true;
    } catch (e) {
      G.ok = false;
      G.why = e && e.message ? e.message : String(e);
      console.warn("relief: drawing with Canvas 2D instead:", G.why);
    }
    return G.ok;
  }

  function clearWash() {
    if (!G.ok || !washLive) return;
    washLive = false;
    for (let i = 0; i < 2; i++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, washRT[i].fbo);
      gl.viewport(0, 0, DW, DH);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  function resize(w, h) {
    if (!G.ok) return;
    w = Math.max(2, w | 0);
    h = Math.max(2, h | 0);
    if (w === tw && h === th) return;
    tw = w;
    th = h;
    canvas.width = w;
    canvas.height = h;

    destroyRT(sceneRT);
    destroyRT(brightRT);
    destroyRT(tightRT[0]);
    destroyRT(tightRT[1]);
    destroyRT(wideRT[0]);
    destroyRT(wideRT[1]);

    const hw = Math.max(2, (w / 2) | 0), hh = Math.max(2, (h / 2) | 0);
    const qw = Math.max(2, (w / 4) | 0), qh = Math.max(2, (h / 4) | 0);
    sceneRT = createRT(w, h, G.floatFbo, true);
    brightRT = createRT(hw, hh, G.floatFbo, false);
    tightRT[0] = createRT(hw, hh, G.floatFbo, false);
    tightRT[1] = createRT(hw, hh, G.floatFbo, false);
    wideRT[0] = createRT(qw, qh, G.floatFbo, false);
    wideRT[1] = createRT(qw, qh, G.floatFbo, false);
  }

  function packed(mo) {
    if (mo.gpu) return mo.gpu;
    const surf = new Float32Array(2 * NODES * 4);
    const den = new Float32Array(16 * NODES);
    ["d", "a"].forEach((k, layer) => {
      const top = mo[k].top, D = mo[k].D, so = layer * NODES * 4, dn = layer * 8 * NODES;
      for (let j = 0; j < GYN; j++) {
        for (let i = 0; i < GXN; i++) {
          const n = j * GXN + i;
          const i0 = Math.max(0, i - 1), i1 = Math.min(NCX, i + 1);
          const j0 = Math.max(0, j - 1), j1 = Math.min(NCY, j + 1);
          surf[so + 4 * n] = top[n];
          surf[so + 4 * n + 1] = ((top[j * GXN + i1] - top[j * GXN + i0]) / ((i1 - i0) * CELL)) * VS;
          surf[so + 4 * n + 2] = ((top[j1 * GXN + i] - top[j0 * GXN + i]) / ((j1 - j0) * CELL)) * VS;
          surf[so + 4 * n + 3] = 1.0;
        }
      }
      den.set(D, dn);
    });
    return (mo.gpu = { surf, den });
  }

  function setModel(mo) {
    if (!G.ok || shown === mo) return;
    shown = mo;
    const p = packed(mo);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, surfTex);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, GXN, GYN, 2, gl.RGBA, gl.FLOAT, p.surf);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, denTex);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, GXN, GYN, 16, gl.RED, gl.FLOAT, p.den);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    if (!mo.keep) mo.gpu = null;
  }

  function palette(darkHint, instant) {
    const K = inks();
    const n3 = c => [c[0] / 255, c[1] / 255, c[2] / 255];
    const hx = h => n3(hex3(h));
    const paper = hex3(P.paper), ink = hex3(P.ink);
    const to = [].concat(
      hx(P.paper),
      hx(P.ink),
      hx(P.ink2),
      hx(P.water),
      hx(P.revise),
      n3(mix3(paper, hex3(P.water), K.dark ? 0.2 : 0.13)),
      n3(K.shade),
      n3(K.glint),
      n3(K.grey),
      n3(mix3(paper, ink, K.dark ? 0.1 : 0.12)),
      n3(mix3(paper, ink, K.dark ? 0.18 : 0.22)),
      ...P.s.map(hx),
      [K.dark ? 1 : 0]
    );
    pal.to = Float32Array.from(to);
    pal.dark = K.dark ? 1 : 0;
    if (!pal.cur || instant) pal.cur = Float32Array.from(to);
  }

  function easePalette(dt) {
    if (!pal.cur || !pal.to) return false;
    let moving = false;
    const f = 1 - Math.exp(-dt * 9);
    for (let i = 0; i < pal.cur.length; i++) {
      const d = pal.to[i] - pal.cur[i];
      if (Math.abs(d) > 0.002) {
        pal.cur[i] += d * f;
        moving = true;
      } else {
        pal.cur[i] = pal.to[i];
      }
    }
    return moving;
  }

  function bindCommonUniforms(prog, s, darkVal) {
    const u = prog.u;
    const c = s.cam;
    const pc = pal.cur;
    gl.useProgram(prog.p);

    if (u.uCam0) gl.uniform4f(u.uCam0, c.ca, c.sa, c.st, c.ct);
    if (u.uCam1) gl.uniform4f(u.uCam1, c.k, c.S, c.cx, c.cy);
    if (u.uCam2) gl.uniform4f(u.uCam2, c.tx, c.ty, s.w, s.h);
    if (u.uPar0) gl.uniform4f(u.uPar0, s.sea, VS, GXN, GYN);
    if (u.uPar1) gl.uniform4f(u.uPar1, CONTOUR, INDEX, s.iso, s.keyMix);
    if (u.uPar2) gl.uniform4f(u.uPar2, s.time, darkVal, PIN, tw / Math.max(1, s.w));
    if (u.uPar3) gl.uniform4f(u.uPar3, RL.maxRise, s.growSel, s.isoAmt, SLAB);
    if (u.uPar4) gl.uniform4f(u.uPar4, s.hoverCat, s.hoverAmt, CELL, SH);
    if (u.uPar5) gl.uniform4f(u.uPar5, s.growLinks, s.pinR, s.wash ? 1 : 0, s.motion ? 1 : 0);
    if (u.uPar6) gl.uniform4f(u.uPar6, s.dt || 0.016, s.shed ? 1 : 0, s.shadow ? 1 : 0, s.zoom || 1);

    if (u.uPaper) gl.uniform3f(u.uPaper, pc[0], pc[1], pc[2]);
    if (u.uInk) gl.uniform3f(u.uInk, pc[3], pc[4], pc[5]);
    if (u.uInk2) gl.uniform3f(u.uInk2, pc[6], pc[7], pc[8]);
    if (u.uWater) gl.uniform3f(u.uWater, pc[9], pc[10], pc[11]);
    if (u.uRevise) gl.uniform3f(u.uRevise, pc[12], pc[13], pc[14]);
    if (u.uSea) gl.uniform3f(u.uSea, pc[15], pc[16], pc[17]);
    if (u.uShade) gl.uniform3f(u.uShade, pc[18], pc[19], pc[20]);
    if (u.uGlint) gl.uniform3f(u.uGlint, pc[21], pc[22], pc[23]);
    if (u.uGrey) gl.uniform3f(u.uGrey, pc[24], pc[25], pc[26]);
    if (u.uSlabA) gl.uniform3f(u.uSlabA, pc[27], pc[28], pc[29]);
    if (u.uSlabB) gl.uniform3f(u.uSlabB, pc[30], pc[31], pc[32]);
    if (u.uCat) gl.uniform3fv(u.uCat, pc.subarray(33, 57));

    if (u.uSurf) gl.uniform1i(u.uSurf, 0);
    if (u.uDen) gl.uniform1i(u.uDen, 1);
    if (u.uDye) gl.uniform1i(u.uDye, 2);
  }

  function runBlur(srcTex, rtA, rtB, stepScale) {
    gl.useProgram(progBlur.p);
    gl.bindVertexArray(quadVao);
    gl.activeTexture(gl.TEXTURE0);

    // Horizontal 9-tap Gaussian
    gl.bindFramebuffer(gl.FRAMEBUFFER, rtA.fbo);
    gl.viewport(0, 0, rtA.w, rtA.h);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(progBlur.u.uTex, 0);
    gl.uniform2f(progBlur.u.uStep, stepScale / rtA.w, 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Vertical 9-tap Gaussian
    gl.bindFramebuffer(gl.FRAMEBUFFER, rtB.fbo);
    gl.viewport(0, 0, rtB.w, rtB.h);
    gl.bindTexture(gl.TEXTURE_2D, rtA.tex);
    gl.uniform2f(progBlur.u.uStep, 0.0, stepScale / rtB.h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function frame(s) {
    if (!G.ok || !sceneRT || !pal.cur) return;
    const pc = pal.cur;
    const darkVal = pc[57];

    // Bind model texture arrays to units 0 and 1
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, surfTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, denTex);

    // --- Pass 0: Bioluminescent pigment-drift wash (when hills are moving) ---
    if (s.wash) {
      const dst = 1 - washAt;
      gl.bindFramebuffer(gl.FRAMEBUFFER, washRT[dst].fbo);
      gl.viewport(0, 0, DW, DH);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, washRT[washAt].tex);
      bindCommonUniforms(progWash, s, darkVal);
      gl.bindVertexArray(quadVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      washAt = dst;
      washLive = true;
    }

    // Bind active dye texture on unit 2
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, s.wash ? washRT[washAt].tex : blankDyeTex);

    // --- Pass 1: Full-Res RGBA16F HDR Volumetric Scene Pass ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, sceneRT.fbo);
    gl.viewport(0, 0, tw, th);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.BLEND);

    // Clear: pitch obsidian linear HDR in dark mode, archival paper in light mode
    const cr = pc[0] * (1 - darkVal) + 0.0010 * darkVal;
    const cg = pc[1] * (1 - darkVal) + 0.0018 * darkVal;
    const cb = pc[2] * (1 - darkVal) + 0.0045 * darkVal;
    gl.clearColor(cr, cg, cb, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1A: Plasma terrain shell + incandescent contours
    bindCommonUniforms(progTerrain, s, darkVal);
    gl.bindVertexArray(terrainVao);
    gl.drawElements(gl.TRIANGLES, nIdx, gl.UNSIGNED_SHORT, 0);

    // 1B: Isometric slab skirt
    if (!s.flat) {
      bindCommonUniforms(progSlab, s, darkVal);
      gl.bindVertexArray(slabVao);
      gl.drawArrays(gl.TRIANGLES, 0, 24);
    }

    // 1C: 78,400 GPU-sampled additive volumetric manifold micro-particles (dark mode)
    if (darkVal > 0.02) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
      gl.depthFunc(gl.LEQUAL);
      bindCommonUniforms(progParticles, s, darkVal);
      gl.bindVertexArray(particleVao);
      gl.drawArrays(gl.POINTS, 0, G.particleCount);
    }

    // Helper for instanced quads (lines & pins)
    const drawInst = (prog, name, depthFn, depthWrite, blendAdditive) => {
      const b = bufs[name];
      if (!b || !b.n) return;
      gl.enable(gl.BLEND);
      if (blendAdditive) gl.blendFunc(gl.ONE, gl.ONE);
      else gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthFunc(depthFn);
      gl.depthMask(depthWrite);
      bindCommonUniforms(prog, s, darkVal);
      gl.bindVertexArray(b.vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.n);
    };

    // 1D: Isometric base wireframe & vertical pin stems
    drawInst(progLines, "base", gl.LEQUAL, false, false);

    // 1E: 512 Failure Case Beacons (occluded ghost pass, then visible pass)
    if (!s.flat) drawInst(progPinsHid, "pins", gl.GREATER, false, false);
    drawInst(progPins, "pins", gl.LEQUAL, true, false);

    // 1F: 128 Unseen-Field Holdout Test Arcs (Step 6)
    if (s.links) {
      drawInst(progLinesHid, "links", gl.GREATER, false, false);
      drawInst(progLines, "links", gl.LEQUAL, false, false);
    }

    // 1G: Selected Case's 3 Cross-Field Twin Arcs (Step 5)
    drawInst(progLinesHid, "sel", gl.GREATER, false, false);
    drawInst(progLines, "sel", gl.LEQUAL, false, false);

    // 1H: Hot Beacons (Selected case + 3 twins + hovered pin) on top with reticle
    drawInst(progPins, "hot", gl.ALWAYS, false, false);

    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);

    // --- Pass 2: Soft-Knee HDR Bright-Pass (W/2 x H/2) ---
    if (darkVal > 0.02) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, brightRT.fbo);
      gl.viewport(0, 0, brightRT.w, brightRT.h);
      gl.useProgram(progBright.p);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sceneRT.tex);
      gl.uniform1i(progBright.u.uScene, 0);
      gl.uniform1f(progBright.u.uThreshold, 0.94);
      gl.uniform1f(progBright.u.uKnee, 0.40);
      gl.bindVertexArray(quadVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // --- Pass 3: Dual-Scale 9-Tap Separable Gaussian Bloom ---
      runBlur(brightRT.tex, tightRT[0], tightRT[1], 1.15);
      runBlur(tightRT[1].tex, wideRT[0], wideRT[1], 1.85);
    }

    // --- Pass 4: ACES Filmic Composite + Optical Magnifier Loupe + Ripple Shockwaves ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, tw, th);
    gl.useProgram(progComposite.p);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneRT.tex);
    gl.uniform1i(progComposite.u.uScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, tightRT[1].tex);
    gl.uniform1i(progComposite.u.uBloomTight, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, wideRT[1].tex);
    gl.uniform1i(progComposite.u.uBloomWide, 2);

    const k = tw / Math.max(1, s.w);
    gl.uniform4f(progComposite.u.uRes, tw, th, k, s.time);
    gl.uniform4f(progComposite.u.uLens, s.lens[0] * k, s.lens[1] * k, s.lens[2] * k, s.lens[3]);
    gl.uniform4f(progComposite.u.uInk, pc[3], pc[4], pc[5], darkVal);
    gl.uniform4f(progComposite.u.uBloomPar, 0.44 * darkVal, 0.30 * darkVal, 1.08, 0.08 * darkVal);
    gl.uniform4f(progComposite.u.uMisc, 520.0 * k, 0.0, 0.0, 0.0);

    const rData = new Float32Array(16);
    for (let i = 0; i < 4; i++) {
      const r = s.rings[i];
      if (r) {
        rData[4 * i] = r.x * k;
        rData[4 * i + 1] = r.y * k;
        rData[4 * i + 2] = r.age;
        rData[4 * i + 3] = r.amp;
      }
    }
    gl.uniform4fv(progComposite.u.uRings, rData);

    gl.bindVertexArray(quadVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  function glInfo() {
    return {
      renderer: G.rendererName,
      isWebGL2: G.isWebGL2,
      floatFbo: G.floatFbo,
      particleCount: G.particleCount,
      badParity: typeof S3 !== "undefined" ? Boolean(S3.bad) : false,
    };
  }

  Object.defineProperty(G, "gl", { get: () => gl });
  return Object.assign(G, {
    init,
    resize,
    setModel,
    palette,
    easePalette,
    frame,
    draw: frame,
    inst,
    clearWash,
    glInfo,
  });
})();
