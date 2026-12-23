/**
 * GLSL for the particle field (WebGL 2).
 *
 * All motion happens in the vertex shader: the CPU only updates a handful of
 * uniforms per frame, so the cost stays flat no matter how many particles
 * there are.
 */

export const VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 aFormation0;
in vec2 aFormation1;
in vec2 aFormation2;
in vec2 aFormation3;
in vec2 aFormation4;
in vec4 aAccentA;  // accent weight in formations 0–3
in float aAccentB; // accent weight in formation 4
in vec4 aSeed;     // x: timing, y: path bend, z: drift phase, w: size

uniform int uFrom;
uniform int uTo;
uniform float uMorph;
uniform float uPhase; // position in the loop, 0–2π
uniform float uChaosFrom;
uniform float uChaosTo;
// Positions are worked out in "field space": CSS pixels from the canvas
// centre, y up. Formations come in two frames:
//   stage   design units, fitted into the stage box (uStageCenter, uUnit)
//   spread  -1…1 across the spread frame (uSpreadCenter, uSpreadHalf)
uniform float uUnit;          // CSS px per design unit
uniform vec2 uStageCenter;
uniform vec2 uSpreadCenter;
uniform vec2 uSpreadHalf;
uniform vec2 uHalfViewport;   // half the canvas size, CSS px
uniform int uSpreadIndex;     // formation in the spread frame, or -1
uniform vec4 uMasks[4];       // rects (min x, min y, max x, max y) over the page copy:
                              // spread points dim there so the text stays readable
uniform vec2 uPointer;        // field space
uniform float uPointerStrength;
uniform float uPointSize;
uniform float uPixelRatio;

out float vAccent;
out float vAlpha;
out float vFade;

const float STAGGER = 0.35;
const float PI = 3.14159265;
const float MASK_SOFTNESS = 32.0; // px
// Behind the copy most points drop out and the few that stay are faint.
// Dropping, not just fading, matters where points stack, as in grid dots.
const float MASK_KEEP = 0.15;     // share of points that stay
const float MASK_FADE = 0.35;     // their opacity

vec2 formation(int index) {
  if (index == 0) return aFormation0;
  if (index == 1) return aFormation1;
  if (index == 2) return aFormation2;
  if (index == 3) return aFormation3;
  return aFormation4;
}

float accentWeight(int index) {
  if (index == 0) return aAccentA.x;
  if (index == 1) return aAccentA.y;
  if (index == 2) return aAccentA.z;
  if (index == 3) return aAccentA.w;
  return aAccentB;
}

vec2 toField(int index, vec2 point) {
  return index == uSpreadIndex ? uSpreadCenter + point * uSpreadHalf : uStageCenter + point * uUnit;
}

/** 1 inside the rect, easing to 0 over MASK_SOFTNESS outside it. */
float insideRect(vec4 rect, vec2 point) {
  vec2 outside = max(rect.xy - point, point - rect.zw);
  return 1.0 - smoothstep(0.0, MASK_SOFTNESS, max(outside.x, outside.y));
}

float easeInOutCubic(float x) {
  return x < 0.5 ? 4.0 * x * x * x : 1.0 - pow(-2.0 * x + 2.0, 3.0) / 2.0;
}

void main() {
  // Each particle starts its journey a little later than its neighbours.
  float delay = aSeed.x * STAGGER;
  float progress = clamp((uMorph - delay) / (1.0 - STAGGER), 0.0, 1.0);
  float eased = easeInOutCubic(progress);

  vec2 from = toField(uFrom, formation(uFrom));
  vec2 to = toField(uTo, formation(uTo));
  vec2 position = mix(from, to, eased);

  // Bend the path sideways mid-flight so the swarm curves instead of sliding.
  vec2 travel = to - from;
  position += vec2(-travel.y, travel.x) * sin(eased * PI) * (aSeed.y - 0.5) * 0.7;

  // Idle drift: strong for raw data, a gentle breath for ordered shapes.
  // Whole-number frequencies of the loop phase keep the cycle seamless.
  float chaos = mix(uChaosFrom, uChaosTo, eased);
  float drift = (0.0025 + chaos * 0.028) * uUnit;
  position += vec2(
    sin(uPhase * 3.0 + aSeed.z * 6.2832),
    cos(uPhase * 2.0 + aSeed.w * 6.2832)
  ) * drift;

  // Particles part around the pointer.
  vec2 away = position - uPointer;
  float distance = length(away);
  float push = uPointerStrength * smoothstep(0.2 * uUnit, 0.0, distance);
  position += (away / max(distance, 0.0001)) * push * 0.06 * uUnit;

  gl_Position = vec4(position / uHalfViewport, 0.0, 1.0);

  float spread = mix(float(uFrom == uSpreadIndex), float(uTo == uSpreadIndex), eased);
  float covered = 0.0;
  for (int index = 0; index < 4; index++) covered = max(covered, insideRect(uMasks[index], position));
  float kept = aSeed.y < MASK_KEEP ? MASK_FADE : 0.0;
  vFade = mix(1.0, kept, covered * spread);

  vAccent = mix(accentWeight(uFrom), accentWeight(uTo), eased);
  vAlpha = 0.55 + aSeed.z * 0.45;
  gl_PointSize = uPointSize * uPixelRatio * (0.7 + aSeed.w * 0.6) * (1.0 + vAccent * 0.5);
}
`;

export const FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;

uniform vec3 uInkColor;
uniform vec3 uAccentColor;
uniform float uOpacity;

in float vAccent;
in float vAlpha;
in float vFade;

out vec4 outColor;

void main() {
  // Round, softly antialiased dot.
  float radius = length(gl_PointCoord - 0.5);
  float coverage = smoothstep(0.5, 0.32, radius);
  if (coverage <= 0.0) discard;

  vec3 color = mix(uInkColor, uAccentColor, vAccent);
  float alpha = coverage * mix(vAlpha, 1.0, vAccent) * uOpacity * vFade;
  outColor = vec4(color * alpha, alpha); // premultiplied
}
`;
