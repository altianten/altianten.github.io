/**
 * Particle formations for the hero animation.
 *
 * Every formation places the same number of points inside a design box
 * (x from -0.8 to 0.8, y from -0.5 to 0.5, y pointing up). Point i of one
 * formation flies to point i of the next. Points are ordered roughly left to
 * right in every formation, so a morph reads as data re-arranging itself
 * rather than a random swap.
 *
 *   0 raw data   a loose, noisy cloud
 *   1 table      a spreadsheet: cells, values, grid lines
 *   2 dashboard  a bar chart with a trend line
 *   3 model      a small neural network with one active path
 *   4 name       the owner's name, set in the display face, in the accent colour
 */
import { createRandom, gaussian } from "../../core/random.js";

export const DESIGN_WIDTH = 1.6;
export const DESIGN_HEIGHT = 1;
export const FORMATION_COUNT = 5;

const HALF_WIDTH = DESIGN_WIDTH / 2;
const HALF_HEIGHT = DESIGN_HEIGHT / 2;
const SEED = 20261220;

// Primitives ------------------------------------------------------------------
// Each formation is described as rectangles, lines and discs. Points are then
// shared out between primitives by weight (roughly: how much ink each needs).

const rect = (x0, y0, x1, y1, { accent = 0, density = 1 } = {}) => ({
  kind: "rect",
  x0,
  y0,
  x1,
  y1,
  accent,
  weight: Math.abs((x1 - x0) * (y1 - y0)) * density,
});

const line = (ax, ay, bx, by, { accent = 0, thickness = 0.004, density = 1 } = {}) => ({
  kind: "line",
  ax,
  ay,
  bx,
  by,
  thickness,
  accent,
  weight: Math.hypot(bx - ax, by - ay) * thickness * density,
});

const disc = (cx, cy, radius, { accent = 0, density = 1 } = {}) => ({
  kind: "disc",
  cx,
  cy,
  radius,
  accent,
  weight: Math.PI * radius * radius * density,
});

function samplePrimitive(primitive, random) {
  switch (primitive.kind) {
    case "rect":
      return [
        primitive.x0 + (primitive.x1 - primitive.x0) * random(),
        primitive.y0 + (primitive.y1 - primitive.y0) * random(),
      ];
    case "line": {
      const t = random();
      const length = Math.hypot(primitive.bx - primitive.ax, primitive.by - primitive.ay) || 1;
      const normalX = -(primitive.by - primitive.ay) / length;
      const normalY = (primitive.bx - primitive.ax) / length;
      const offset = (random() - 0.5) * primitive.thickness;
      return [
        primitive.ax + (primitive.bx - primitive.ax) * t + normalX * offset,
        primitive.ay + (primitive.by - primitive.ay) * t + normalY * offset,
      ];
    }
    case "disc": {
      const angle = random() * Math.PI * 2;
      const distance = Math.sqrt(random()) * primitive.radius;
      return [primitive.cx + Math.cos(angle) * distance, primitive.cy + Math.sin(angle) * distance];
    }
    default:
      return [0, 0];
  }
}

/** Share `count` points between primitives by weight (largest remainder). */
function allocate(primitives, count) {
  const totalWeight = primitives.reduce((sum, primitive) => sum + primitive.weight, 0);
  const exact = primitives.map((primitive) => (primitive.weight / totalWeight) * count);
  const shares = exact.map(Math.floor);
  let remaining = count - shares.reduce((sum, share) => sum + share, 0);

  exact
    .map((value, index) => ({ index, remainder: value - Math.floor(value) }))
    .sort((a, b) => b.remainder - a.remainder)
    .forEach(({ index }) => {
      if (remaining > 0) {
        shares[index] += 1;
        remaining -= 1;
      }
    });

  return shares;
}

/** Turn primitives into `count` points, ordered roughly left to right. */
function pointsFromPrimitives(primitives, count, random) {
  const shares = allocate(primitives, count);
  const points = [];

  primitives.forEach((primitive, index) => {
    for (let n = 0; n < shares[index]; n += 1) {
      const [x, y] = samplePrimitive(primitive, random);
      points.push({ x, y, accent: primitive.accent, order: x + (random() - 0.5) * 0.18 });
    }
  });

  return points.sort((a, b) => a.order - b.order);
}

// Formations --------------------------------------------------------------------

function createRawData(count, random) {
  const points = [];
  for (let index = 0; index < count; index += 1) {
    const isOutlier = random() < 0.08;
    const x = isOutlier ? (random() * 2 - 1) * HALF_WIDTH * 0.95 : gaussian(random) * 0.34;
    const y = isOutlier ? (random() * 2 - 1) * HALF_HEIGHT * 0.9 : gaussian(random) * 0.17;
    points.push({
      x: Math.max(-HALF_WIDTH, Math.min(HALF_WIDTH, x)),
      y: Math.max(-HALF_HEIGHT, Math.min(HALF_HEIGHT, y)),
      accent: random() < 0.04 ? 1 : 0,
      order: x + (random() - 0.5) * 0.18,
    });
  }
  return points.sort((a, b) => a.order - b.order);
}

function createTable(count, random) {
  const columns = 10;
  const rows = 13;
  const left = -0.7;
  const right = 0.7;
  const top = 0.43;
  const bottom = -0.43;
  const cellWidth = (right - left) / columns;
  const cellHeight = (top - bottom) / rows;
  const selectedRow = 5;
  const primitives = [];

  // Grid lines.
  for (let row = 0; row <= rows; row += 1) {
    const y = top - row * cellHeight;
    primitives.push(line(left, y, right, y, { thickness: 0.0025, density: 0.55 }));
  }
  for (let column = 0; column <= columns; column += 1) {
    const x = left + column * cellWidth;
    primitives.push(line(x, top, x, bottom, { thickness: 0.0025, density: 0.55 }));
  }

  // Cell values: short bars of varying length, some cells left empty.
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      const isHeader = row === 0;
      if (!isHeader && random() < 0.12) continue;

      const length = isHeader ? 0.75 : 0.25 + random() * 0.6;
      const x0 = left + column * cellWidth + cellWidth * 0.14;
      const x1 = x0 + (cellWidth * 0.72) * length;
      const yCenter = top - (row + 0.5) * cellHeight;
      const halfThickness = isHeader ? 0.009 : 0.006;

      primitives.push(
        rect(x0, yCenter - halfThickness, x1, yCenter + halfThickness, {
          accent: row === selectedRow ? 1 : 0,
          density: 1.4,
        }),
      );
    }
  }

  return pointsFromPrimitives(primitives, count, random);
}

function createDashboard(count, random) {
  const values = [0.38, 0.47, 0.34, 0.56, 0.52, 0.64, 0.46, 0.61, 0.72, 0.57, 0.68, 0.86];
  const left = -0.66;
  const right = 0.66;
  const baseline = -0.4;
  const chartHeight = 0.78;
  const slot = (right - left) / values.length;
  const barWidth = slot * 0.56;
  const tallest = values.indexOf(Math.max(...values));
  const primitives = [];

  values.forEach((value, index) => {
    const x0 = left + index * slot + (slot - barWidth) / 2;
    primitives.push(
      rect(x0, baseline, x0 + barWidth, baseline + value * chartHeight, {
        accent: index === tallest ? 1 : 0,
      }),
    );
  });

  // Axis.
  primitives.push(line(left - 0.03, baseline - 0.025, right + 0.03, baseline - 0.025, { thickness: 0.003, density: 2 }));

  // Trend line floating above the bars.
  for (let index = 0; index < values.length - 1; index += 1) {
    const ax = left + (index + 0.5) * slot;
    const bx = left + (index + 1.5) * slot;
    const ay = baseline + values[index] * chartHeight + 0.07;
    const by = baseline + values[index + 1] * chartHeight + 0.07;
    primitives.push(line(ax, ay, bx, by, { thickness: 0.006, accent: 1, density: 3 }));
  }

  return pointsFromPrimitives(primitives, count, random);
}

function createModel(count, random) {
  const layers = [4, 6, 6, 4, 2];
  const left = -0.62;
  const right = 0.62;
  const spread = 0.76;
  const nodeRadius = 0.026;
  const activePath = [1, 3, 2, 2, 0];
  const primitives = [];

  // Smaller layers sit closer together, giving the classic diamond silhouette.
  const largest = Math.max(...layers);
  const nodes = layers.map((size, layer) => {
    const x = left + ((right - left) * layer) / (layers.length - 1);
    const layerSpread = (spread * (size - 1)) / (largest - 1);
    return Array.from({ length: size }, (_, index) => ({
      x,
      y: size === 1 ? 0 : layerSpread / 2 - (layerSpread * index) / (size - 1),
    }));
  });

  // Edges between neighbouring layers.
  for (let layer = 0; layer < layers.length - 1; layer += 1) {
    nodes[layer].forEach((from, fromIndex) => {
      nodes[layer + 1].forEach((to, toIndex) => {
        const isActive = activePath[layer] === fromIndex && activePath[layer + 1] === toIndex;
        primitives.push(
          line(from.x, from.y, to.x, to.y, {
            thickness: isActive ? 0.006 : 0.0028,
            accent: isActive ? 1 : 0,
            density: isActive ? 2.5 : 1,
          }),
        );
      });
    });
  }

  nodes.forEach((layerNodes, layer) => {
    layerNodes.forEach((node, index) => {
      primitives.push(
        disc(node.x, node.y, nodeRadius, { accent: activePath[layer] === index ? 1 : 0, density: 1.2 }),
      );
    });
  });

  return pointsFromPrimitives(primitives, count, random);
}

/**
 * Rasterise the name with the display font, then sample filled pixels.
 * Needs the font to be loaded first (see createFormations).
 */
function createName(count, random, { name, fontFamily }) {
  const canvas = document.createElement("canvas");
  canvas.width = 1600;
  canvas.height = 520;
  const context = canvas.getContext("2d", { willReadFrequently: true });

  context.fillStyle = "#fff";
  context.textAlign = "center";
  context.textBaseline = "alphabetic";
  let fontSize = 360;
  context.font = `760 ${fontSize}px ${fontFamily}`;
  const measured = context.measureText(name).width;
  fontSize = Math.min(fontSize, (fontSize * 1480) / measured);
  context.font = `760 ${fontSize}px ${fontFamily}`;
  context.fillText(name, canvas.width / 2, 390);

  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  const filled = [];
  for (let y = 0; y < canvas.height; y += 2) {
    for (let x = 0; x < canvas.width; x += 2) {
      if (data[(y * canvas.width + x) * 4 + 3] > 128) filled.push([x, y]);
    }
  }

  // Map canvas pixels into the design box (1600 px → 1.44 units wide).
  const unitsPerPixel = 1.44 / canvas.width;
  const toDesign = ([x, y]) => [(x - canvas.width / 2) * unitsPerPixel, (300 - y) * unitsPerPixel];

  const underlineCount = Math.round(count * 0.06);
  const letterCount = count - underlineCount;
  const points = [];

  for (let index = 0; index < letterCount; index += 1) {
    const pixel = filled[Math.floor(random() * filled.length)] ?? [canvas.width / 2, 300];
    const [x, y] = toDesign([pixel[0] + random() * 2, pixel[1] + random() * 2]);
    points.push({ x, y, accent: 1, order: x + (random() - 0.5) * 0.18 });
  }

  const underline = rect(-0.3, -0.142, 0.3, -0.13);
  for (let index = 0; index < underlineCount; index += 1) {
    const [x, y] = samplePrimitive(underline, random);
    points.push({ x, y, accent: 0, order: x + (random() - 0.5) * 0.18 });
  }

  return points.sort((a, b) => a.order - b.order);
}

/**
 * @param {{ count: number, name: string, fontFamily: string }} options
 * @returns {{ positions: Float32Array[], accents: Float32Array[], seeds: Float32Array }}
 *   positions[f] holds x,y pairs for formation f; accents[f] one value per point;
 *   seeds holds four random values per point (timing, path, drift, size).
 */
export function createFormations({ count, name, fontFamily }) {
  const random = createRandom(SEED);
  const builders = [createRawData, createTable, createDashboard, createModel, createName];

  const formations = builders.map((build) => build(count, random, { name, fontFamily }));

  const positions = formations.map((points) => {
    const array = new Float32Array(count * 2);
    points.forEach((point, index) => {
      array[index * 2] = point.x;
      array[index * 2 + 1] = point.y;
    });
    return array;
  });

  const accents = formations.map((points) => Float32Array.from(points, (point) => point.accent));

  const seeds = new Float32Array(count * 4);
  for (let index = 0; index < seeds.length; index += 1) seeds[index] = random();

  return { positions, accents, seeds };
}
