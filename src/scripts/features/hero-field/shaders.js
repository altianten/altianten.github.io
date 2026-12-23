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
uniform vec2 uScale;   // design units → clip space
uniform vec2 uOffset;  // clip-space centre of the stage
uniform vec2 uPointer; // design units
uniform float uPointerStrength;
uniform float uPointSize;
uniform float uPixelRatio;

out float vAccent;
out float vAlpha;

const float STAGGER = 0.35;
const float PI = 3.14159265;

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

float easeInOutCubic(float x) {
  return x < 0.5 ? 4.0 * x * x * x : 1.0 - pow(-2.0 * x + 2.0, 3.0) / 2.0;
}

void main() {
  // Each particle starts its journey a little later than its neighbours.
  float delay = aSeed.x * STAGGER;
  float progress = clamp((uMorph - delay) / (1.0 - STAGGER), 0.0, 1.0);
  float eased = easeInOutCubic(progress);

  vec2 from = formation(uFrom);
  vec2 to = formation(uTo);
  vec2 position = mix(from, to, eased);

  // Bend the path sideways mid-flight so the swarm curves instead of sliding.
  vec2 travel = to - from;
  position += vec2(-travel.y, travel.x) * sin(eased * PI) * (aSeed.y - 0.5) * 0.7;

  // Idle drift: strong for raw data, a gentle breath for ordered shapes.
  // Whole-number frequencies of the loop phase keep the cycle seamless.
  float chaos = mix(uChaosFrom, uChaosTo, eased);
  float drift = 0.0025 + chaos * 0.028;
  position += vec2(
    sin(uPhase * 3.0 + aSeed.z * 6.2832),
    cos(uPhase * 2.0 + aSeed.w * 6.2832)
  ) * drift;

  // Particles part around the pointer.
  vec2 away = position - uPointer;
  float distance = length(away);
  float push = uPointerStrength * smoothstep(0.2, 0.0, distance);
  position += (away / max(distance, 0.0001)) * push * 0.06;

  gl_Position = vec4(position * uScale + uOffset, 0.0, 1.0);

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

out vec4 outColor;

void main() {
  // Round, softly antialiased dot.
  float radius = length(gl_PointCoord - 0.5);
  float coverage = smoothstep(0.5, 0.32, radius);
  if (coverage <= 0.0) discard;

  vec3 color = mix(uInkColor, uAccentColor, vAccent);
  float alpha = coverage * mix(vAlpha, 1.0, vAccent) * uOpacity;
  outColor = vec4(color * alpha, alpha); // premultiplied
}
`;
