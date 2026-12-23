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

/**
 * @param {HTMLCanvasElement | OffscreenCanvas} canvas
 * @param {ReturnType<typeof import("./formations.js").createFormations>} formations
 * @returns {null | {
 *   resize(width: number, height: number, pixelRatio: number): void,
 *   setStage(stage: { x: number, y: number, width: number, height: number }): void,
 *   setColors(colors: { ink: number[], accent: number[] }): void,
 *   render(frame: object): void,
 *   toDesignSpace(x: number, y: number): { x: number, y: number },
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
    "uFrom", "uTo", "uMorph", "uPhase", "uChaosFrom", "uChaosTo", "uScale", "uOffset",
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

  let viewport = { width: 1, height: 1, pixelRatio: 1 };
  let stage = { x: 0, y: 0, width: 1, height: 1 };
  let pixelsPerUnit = 1;

  const applyLayout = () => {
    pixelsPerUnit = Math.min(stage.width / DESIGN_WIDTH, stage.height / DESIGN_HEIGHT);
    const centerX = stage.x + stage.width / 2;
    const centerY = stage.y + stage.height / 2;
    gl.uniform2f(uniforms.uScale, (2 * pixelsPerUnit) / viewport.width, (2 * pixelsPerUnit) / viewport.height);
    gl.uniform2f(uniforms.uOffset, (centerX / viewport.width) * 2 - 1, 1 - (centerY / viewport.height) * 2);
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

    /** Stage rectangle in CSS pixels, relative to the canvas. */
    setStage(nextStage) {
      stage = nextStage;
      applyLayout();
    },

    setColors({ ink, accent }) {
      gl.uniform3f(uniforms.uInkColor, ...ink);
      gl.uniform3f(uniforms.uAccentColor, ...accent);
    },

    /** Convert a canvas-relative CSS pixel position into design units. */
    toDesignSpace(x, y) {
      return {
        x: (x - (stage.x + stage.width / 2)) / pixelsPerUnit,
        y: -(y - (stage.y + stage.height / 2)) / pixelsPerUnit,
      };
    },

    /**
     * @param {{ from: number, to: number, morph: number, phase: number,
     *   chaosFrom: number, chaosTo: number,
     *   pointer?: { x: number, y: number, strength: number } }} frame
     */
    render(frame) {
      const pointer = frame.pointer ?? { x: 99, y: 99, strength: 0 };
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
