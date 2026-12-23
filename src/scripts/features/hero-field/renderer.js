/**
 * Minimal WebGL 2 renderer for the particle field. It knows nothing about the
 * page: give it a canvas, formations and a frame description, and it draws.
 */
import { DESIGN_HEIGHT, DESIGN_WIDTH, FORMATION_COUNT } from "./formations.js";
import { FRAGMENT_SHADER, VERTEX_SHADER } from "./shaders.js";

const POINT_SIZE_CSS_PX = 2.1;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Hero shader failed to compile: ${log}`);
  }
  return shader;
}

function createProgram(gl) {
  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
  gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Hero program failed to link: ${gl.getProgramInfoLog(program)}`);
  }
  return program;
}

function bindAttribute(gl, program, name, data, size) {
  const location = gl.getAttribLocation(program, name);
  if (location < 0) return;
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(location);
  gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
}

/** Interleave the first four formations' accents into one vec4 attribute. */
function packAccents(accents, count) {
  const packed = new Float32Array(count * 4);
  for (let index = 0; index < count; index += 1) {
    for (let formation = 0; formation < 4; formation += 1) {
      packed[index * 4 + formation] = accents[formation][index];
    }
  }
  return packed;
}

/** @typedef {{ x: number, y: number, width: number, height: number }} Rect */

/**
 * @param {HTMLCanvasElement | OffscreenCanvas} canvas
 * @param {ReturnType<typeof import("./formations.js").createFormations>} formations
 * @returns {null | {
 *   resize(width: number, height: number, pixelRatio: number): void,
 *   setLayout(layout: { stage: Rect, spread?: Rect | null, masks?: Rect[] }): void,
 *   setColors(colors: { ink: number[], accent: number[] }): void,
 *   render(frame: object): void,
 *   toFieldSpace(x: number, y: number): { x: number, y: number },
 * }}  null when WebGL 2 is unavailable.
 */
export function createParticleRenderer(canvas, formations) {
  const gl = canvas.getContext("webgl2", {
    alpha: true,
    antialias: false,
    premultipliedAlpha: true,
    powerPreference: "high-performance",
  });
  if (!gl) return null;

  const program = createProgram(gl);
  const count = formations.seeds.length / 4;

  const vertexArray = gl.createVertexArray();
  gl.bindVertexArray(vertexArray);
  for (let index = 0; index < FORMATION_COUNT; index += 1) {
    bindAttribute(gl, program, `aFormation${index}`, formations.positions[index], 2);
  }
  bindAttribute(gl, program, "aAccentA", packAccents(formations.accents, count), 4);
  bindAttribute(gl, program, "aAccentB", formations.accents[4], 1);
  bindAttribute(gl, program, "aSeed", formations.seeds, 4);

  const uniformNames = [
    "uFrom", "uTo", "uMorph", "uPhase", "uChaosFrom", "uChaosTo",
    "uUnit", "uStageCenter", "uSpreadCenter", "uSpreadHalf", "uHalfViewport", "uSpreadIndex", "uMasks[0]",
    "uPointer", "uPointerStrength", "uPointSize", "uPixelRatio", "uInkColor", "uAccentColor", "uOpacity",
  ];
  const uniforms = Object.fromEntries(uniformNames.map((name) => [name, gl.getUniformLocation(program, name)]));

  gl.useProgram(program);
  gl.disable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  // Premultiplied "over" blending: colours stay true where dots pile up,
  // so the accent reads as the accent in both themes.
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.uniform1f(uniforms.uOpacity, 0.88);
  gl.uniform1i(uniforms.uSpreadIndex, formations.spreadIndex ?? -1);

  let viewport = { width: 1, height: 1, pixelRatio: 1 };
  let layout = { stage: { x: 0, y: 0, width: 1, height: 1 }, spread: null, masks: [] };

  /** Canvas-relative CSS px (y down) → field space (px from the centre, y up). */
  const toField = (x, y) => ({ x: x - viewport.width / 2, y: viewport.height / 2 - y });

  const rectCenter = (rect) => toField(rect.x + rect.width / 2, rect.y + rect.height / 2);

  const MASK_COUNT = 4;

  /** Mask rects as field-space (min x, min y, max x, max y); unused slots sit far off canvas. */
  const packMasks = (rects) => {
    const packed = new Float32Array(MASK_COUNT * 4).fill(1e6);
    rects.slice(0, MASK_COUNT).forEach((rect, index) => {
      const topLeft = toField(rect.x, rect.y);
      packed.set([topLeft.x, topLeft.y - rect.height, topLeft.x + rect.width, topLeft.y], index * 4);
    });
    return packed;
  };

  const applyLayout = () => {
    const { stage, masks } = layout;
    const spread = layout.spread ?? stage;
    const stageCenter = rectCenter(stage);
    const spreadCenter = rectCenter(spread);
    gl.uniform1f(uniforms.uUnit, Math.min(stage.width / DESIGN_WIDTH, stage.height / DESIGN_HEIGHT));
    gl.uniform2f(uniforms.uStageCenter, stageCenter.x, stageCenter.y);
    gl.uniform2f(uniforms.uSpreadCenter, spreadCenter.x, spreadCenter.y);
    gl.uniform2f(uniforms.uSpreadHalf, spread.width / 2, spread.height / 2);
    gl.uniform2f(uniforms.uHalfViewport, viewport.width / 2, viewport.height / 2);
    gl.uniform4fv(uniforms["uMasks[0]"], packMasks(masks));
  };

  return {
    resize(width, height, pixelRatio) {
      viewport = { width, height, pixelRatio };
      canvas.width = Math.round(width * pixelRatio);
      canvas.height = Math.round(height * pixelRatio);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform1f(uniforms.uPixelRatio, pixelRatio);
      gl.uniform1f(uniforms.uPointSize, POINT_SIZE_CSS_PX);
      applyLayout();
    },

    /**
     * Rects in CSS px relative to the canvas: the stage box for the formations,
     * the frame for a spread ending (defaults to the stage), and up to four
     * rects over the page copy where a spread ending dims.
     */
    setLayout({ stage, spread = null, masks = [] }) {
      layout = { stage, spread, masks };
      applyLayout();
    },

    setColors({ ink, accent }) {
      gl.uniform3f(uniforms.uInkColor, ...ink);
      gl.uniform3f(uniforms.uAccentColor, ...accent);
    },

    /** Convert a canvas-relative CSS pixel position into field space (for the pointer). */
    toFieldSpace(x, y) {
      return toField(x, y);
    },

    /**
     * @param {{ from: number, to: number, morph: number, phase: number,
     *   chaosFrom: number, chaosTo: number,
     *   pointer?: { x: number, y: number, strength: number } }} frame
     */
    render(frame) {
      const pointer = frame.pointer ?? { x: 1e6, y: 1e6, strength: 0 };
      gl.uniform1i(uniforms.uFrom, frame.from);
      gl.uniform1i(uniforms.uTo, frame.to);
      gl.uniform1f(uniforms.uMorph, frame.morph);
      gl.uniform1f(uniforms.uPhase, frame.phase);
      gl.uniform1f(uniforms.uChaosFrom, frame.chaosFrom);
      gl.uniform1f(uniforms.uChaosTo, frame.chaosTo);
      gl.uniform2f(uniforms.uPointer, pointer.x, pointer.y);
      gl.uniform1f(uniforms.uPointerStrength, pointer.strength);

      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.drawArrays(gl.POINTS, 0, count);
    },
  };
}
