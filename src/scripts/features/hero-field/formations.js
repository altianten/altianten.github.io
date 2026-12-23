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
 *   4 ending     one of ENDINGS, chosen in profile.js (`heroEnding`):
 *                  grid    the points burst out and settle into a dot grid over the whole hero
 *                  scatter no shape: the points burst out over the whole hero
 *                  app     a finished app window: sidebar, KPI cards, charts
 *                  web     a live website spread across the whole hero
 *                  logo    the nine-dot mark from the header
 *                  growth  a rising trend line with the area beneath it
 *                  name    the owner's name, set in the display face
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

const ring = (cx, cy, radius, { accent = 0, thickness = 0.006, density = 1 } = {}) => ({
  kind: "ring",
  cx,
  cy,
  radius,
  thickness,
  accent,
  weight: 2 * Math.PI * radius * thickness * density,
});

/** The four sides of a rectangle as lines. */
const outline = (x0, y0, x1, y1, options) => [
  line(x0, y0, x1, y0, options),
  line(x1, y0, x1, y1, options),
  line(x1, y1, x0, y1, options),
  line(x0, y1, x0, y0, options),
];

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
    case "ring": {
      const angle = random() * Math.PI * 2;
      const distance = primitive.radius + (random() - 0.5) * primitive.thickness;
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

// Endings ----------------------------------------------------------------------------

/** A finished app: window chrome, a sidebar menu, three KPI cards, a bar chart and a line chart. */
function createApp(count, random) {
  const left = -0.68;
  const right = 0.68;
  const top = 0.44;
  const bottom = -0.44;
  const titleBar = 0.36;
  const sidebar = -0.42;
  const frame = { thickness: 0.004, density: 1.6 };
  const primitives = [
    ...outline(left, bottom, right, top, frame),
    line(left, titleBar, right, titleBar, frame),
    line(sidebar, titleBar, sidebar, bottom, frame),
  ];

  // Window controls and the address bar.
  [0, 1, 2].forEach((index) => primitives.push(disc(left + 0.05 + index * 0.045, 0.4, 0.013, { density: 3 })));
  primitives.push(rect(-0.4, 0.394, 0.12, 0.406, { density: 1.2 }));

  // Sidebar menu, one item active.
  [0.28, 0.2, 0.12, 0.04, -0.04].forEach((y, index) => {
    const width = [0.18, 0.14, 0.16, 0.12, 0.15][index];
    primitives.push(rect(left + 0.06, y - 0.009, left + 0.06 + width, y + 0.009, { accent: index === 1 ? 1 : 0, density: 1.4 }));
  });

  // KPI cards: an outline, a big value and a small label each.
  const cardTop = 0.29;
  const cardBottom = 0.1;
  const cardWidth = 0.3;
  [0, 1, 2].forEach((index) => {
    const x0 = sidebar + 0.06 + index * (cardWidth + 0.04);
    primitives.push(...outline(x0, cardBottom, x0 + cardWidth, cardTop, { thickness: 0.003, density: 1.2 }));
    primitives.push(rect(x0 + 0.03, 0.18, x0 + 0.03 + [0.14, 0.18, 0.12][index], 0.235, { accent: index === 0 ? 1 : 0 }));
    primitives.push(rect(x0 + 0.03, 0.135, x0 + 0.2, 0.147, { density: 0.8 }));
  });

  // Bar chart.
  const bars = [0.32, 0.5, 0.42, 0.66, 0.58, 0.8, 0.7, 0.92];
  const barsLeft = sidebar + 0.06;
  const barsRight = 0.12;
  const chartBottom = -0.38;
  const chartHeight = 0.36;
  const slot = (barsRight - barsLeft) / bars.length;
  bars.forEach((value, index) => {
    const x0 = barsLeft + index * slot + slot * 0.2;
    primitives.push(rect(x0, chartBottom, x0 + slot * 0.6, chartBottom + value * chartHeight));
  });

  // Line chart, drawn in the accent colour.
  const trend = [0.3, 0.42, 0.36, 0.55, 0.5, 0.68, 0.78, 0.74, 0.92];
  const lineLeft = 0.2;
  const lineRight = 0.62;
  primitives.push(line(lineLeft, chartBottom, lineRight, chartBottom, { thickness: 0.003, density: 1.2 }));
  for (let index = 0; index < trend.length - 1; index += 1) {
    const step = (lineRight - lineLeft) / (trend.length - 1);
    primitives.push(
      line(
        lineLeft + index * step,
        chartBottom + 0.02 + trend[index] * (chartHeight - 0.02),
        lineLeft + (index + 1) * step,
        chartBottom + 0.02 + trend[index + 1] * (chartHeight - 0.02),
        { thickness: 0.007, accent: 1, density: 3 },
      ),
    );
  }

  return pointsFromPrimitives(primitives, count, random);
}

/**
 * The nine-dot mark from the header and favicon: a 3 × 3 grid where six dots
 * are filled (a rising staircase) and the top-right one is the accent.
 * The three empty places are drawn as rings, like the empty dots in the site's charts.
 */
function createLogo(count, random) {
  const spacing = 0.27;
  const radius = 0.09;
  const filled = [
    [false, false, true],
    [false, true, true],
    [true, true, true],
  ];
  const primitives = [];

  filled.forEach((row, rowIndex) => {
    row.forEach((isFilled, columnIndex) => {
      const x = (columnIndex - 1) * spacing;
      const y = (1 - rowIndex) * spacing;
      const isAccent = rowIndex === 0 && columnIndex === 2;
      primitives.push(
        isFilled
          ? disc(x, y, radius, { accent: isAccent ? 1 : 0 })
          : ring(x, y, radius - 0.006, { thickness: 0.008, density: 1.6 }),
      );
    });
  });

  return pointsFromPrimitives(primitives, count, random);
}

const GROWTH_VALUES = [0.18, 0.24, 0.2, 0.3, 0.27, 0.38, 0.35, 0.48, 0.56, 0.52, 0.66, 0.8, 0.94];

/**
 * A trend that dips, recovers and climbs, inside the given box: axes, faint
 * gridlines, a lightly filled area, and the final climb in the accent colour.
 */
function growthPrimitives({ left, right, baseline, height, scale = 1, axes = true, grid = true, endRing = true }) {
  const values = GROWTH_VALUES;
  const step = (right - left) / (values.length - 1);
  const pointAt = (index) => [left + index * step, baseline + values[index] * height];
  const lastIndex = values.length - 1;
  const primitives = [];

  if (axes) {
    primitives.push(
      line(left - 0.03, baseline, right + 0.05, baseline, { thickness: 0.003, density: 2 }),
      line(left - 0.03, baseline, left - 0.03, baseline + height + 0.04, { thickness: 0.003, density: 2 }),
    );
  }

  if (grid) {
    [0.25, 0.5, 0.75].forEach((fraction) => {
      const y = baseline + fraction * height;
      primitives.push(line(left, y, right, y, { thickness: 0.002, density: 0.6 }));
    });
  }

  // Area under the curve, as thin vertical strips.
  const strips = 60;
  for (let strip = 0; strip < strips; strip += 1) {
    const position = (strip / strips) * lastIndex;
    const index = Math.min(Math.floor(position), lastIndex - 1);
    const t = position - index;
    const value = values[index] + (values[index + 1] - values[index]) * t;
    const x0 = left + (strip / strips) * (right - left);
    const top = baseline + value * height - 0.03 * scale;
    if (top > baseline) primitives.push(rect(x0, baseline, x0 + (right - left) / strips, top, { density: 0.07 }));
  }

  for (let index = 0; index < lastIndex; index += 1) {
    const [ax, ay] = pointAt(index);
    const [bx, by] = pointAt(index + 1);
    const isFinalClimb = index >= lastIndex - 3;
    primitives.push(line(ax, ay, bx, by, { thickness: 0.009 * scale, accent: isFinalClimb ? 1 : 0, density: 3 }));
  }

  const [endX, endY] = pointAt(lastIndex);
  primitives.push(disc(endX, endY, 0.03 * scale, { accent: 1, density: 1.4 }));
  if (endRing) primitives.push(ring(endX, endY, 0.06 * scale, { accent: 1, thickness: 0.004, density: 1.6 }));

  return primitives;
}

/** A rising trend line: the result in numbers. */
function createGrowth(count, random) {
  return pointsFromPrimitives(growthPrimitives({ left: -0.66, right: 0.66, baseline: -0.4, height: 0.8 }), count, random);
}

/**
 * A live website, spread across the whole hero rather than the stage box.
 * Coordinates are in the spread frame: x and y from -1 to 1 over the frame
 * (see SPREAD_ENDINGS), so shapes stretch with the screen; it only uses
 * rectangles and lines, which stretch well.
 *
 * Layout, matching where the real hero copy is not: the page's 12-column
 * grid as faint guides, a headline with buttons top left, three stat cards
 * top right, and a rising trend running across the page underneath. Where the
 * real copy sits on top, the shader dims the points (see the mask uniforms).
 */
function createWebsite(count, random) {
  const text = (x0, y, width, half, options = {}) => rect(x0, y - half, x0 + width, y + half, options);
  const primitives = [];

  // Column guides.
  const columns = 12;
  for (let column = 0; column <= columns; column += 1) {
    const x = -0.92 + (1.84 * column) / columns;
    primitives.push(line(x, -0.95, x, 0.78, { thickness: 0.0016, density: 0.3 }));
  }

  // Headline, two lines of copy, a primary and a secondary button.
  primitives.push(text(-0.9, 0.66, 0.6, 0.02, { density: 1.2 }), text(-0.9, 0.56, 0.44, 0.02, { density: 1.2 }));
  primitives.push(text(-0.9, 0.47, 0.5, 0.005), text(-0.9, 0.42, 0.36, 0.005, { density: 0.8 }));
  primitives.push(rect(-0.9, 0.29, -0.76, 0.35, { accent: 1 }));
  primitives.push(...outline(-0.73, 0.29, -0.59, 0.35, { thickness: 0.003, density: 1.4 }));

  // Stat cards: outline, a value, a label.
  [0, 1, 2].forEach((index) => {
    const x0 = 0.1 + index * 0.27;
    primitives.push(...outline(x0, 0.5, x0 + 0.24, 0.7, { thickness: 0.0025, density: 1.2 }));
    primitives.push(text(x0 + 0.03, 0.63, [0.1, 0.13, 0.08][index], 0.02, { accent: index === 2 ? 1 : 0 }));
    primitives.push(text(x0 + 0.03, 0.56, 0.15, 0.005, { density: 0.9 }));
  });

  // The trend, from bottom left to the top right of the page.
  primitives.push(
    ...growthPrimitives({ left: -0.86, right: 0.86, baseline: -0.6, height: 1.0, scale: 0.75, axes: false, grid: false, endRing: false }),
    line(-0.92, -0.6, 0.92, -0.6, { thickness: 0.003, density: 2 }),
  );

  return pointsFromPrimitives(primitives, count, random);
}

/**
 * Hand `targets` (in the -1…1 spread frame) to the previous formation's points
 * so the change reads as a burst: both sets are cut into angular sectors
 * around the centre, and within a sector the innermost point takes the
 * innermost target. Every point flies off along its own direction, out to all
 * sides, and nothing crosses the middle.
 *
 * Returns points indexed like `previous`, not sorted: the pairing is the point.
 */
const BURST_SECTORS = 72;

function burstInto(previous, targets) {
  const count = previous.length;
  const angleOf = (x, y) => Math.atan2(y, x);
  const destinations = targets.map((target) => ({ ...target, angle: angleOf(target.x, target.y), radius: Math.hypot(target.x, target.y) }));

  // The previous formation is in design units (1.6 × 1): normalise it to the same square.
  const sources = previous.map((point, index) => {
    const x = point.x / (DESIGN_WIDTH / 2);
    const y = point.y / (DESIGN_HEIGHT / 2);
    return { index, angle: angleOf(x, y), radius: Math.hypot(x, y) };
  });

  const byAngle = (a, b) => a.angle - b.angle;
  const byRadius = (a, b) => a.radius - b.radius;
  destinations.sort(byAngle);
  sources.sort(byAngle);

  const points = new Array(count);
  const sectorSize = Math.ceil(count / BURST_SECTORS);
  for (let start = 0; start < count; start += sectorSize) {
    const sectorTargets = destinations.slice(start, start + sectorSize).sort(byRadius);
    const sectorSources = sources.slice(start, start + sectorSize).sort(byRadius);
    sectorSources.forEach((source, offset) => {
      const { x, y, accent } = sectorTargets[offset];
      points[source.index] = { x, y, accent };
    });
  }
  return points;
}

/** No shape at all: the model bursts and its points land at random over the whole frame. */
function createScatter(count, random, { previous }) {
  const targets = Array.from({ length: count }, () => ({
    x: (random() * 2 - 1) * 0.97,
    y: (random() * 2 - 1) * 0.94,
    accent: random() < 0.05 ? 1 : 0,
  }));
  return burstInto(previous, targets);
}

/**
 * The model bursts and settles into an even grid of dots over the whole
 * frame, the same dot language as the site's charts: order, everywhere.
 * Each grid dot is a small cluster of points; a few light up in the accent.
 * `aspect` (frame width / height) keeps the spacing and the dots square.
 */
const GRID_POINTS_PER_DOT = 18;
const GRID_DOT_RADIUS = 0.045; // of the spacing

function createGrid(count, random, { previous, aspect }) {
  const dots = Math.max(1, Math.floor(count / GRID_POINTS_PER_DOT));
  const columns = Math.max(2, Math.round(Math.sqrt(dots * aspect)));
  const rows = Math.max(2, Math.round(dots / columns));
  const stepX = 2 / columns;
  const stepY = 2 / rows;
  const accentDots = new Set();
  for (let index = 0; index < columns * rows; index += 1) if (random() < 0.05) accentDots.add(index);

  const targets = Array.from({ length: count }, (_, index) => {
    const dot = index % (columns * rows);
    const column = dot % columns;
    const row = Math.floor(dot / columns);
    const angle = random() * Math.PI * 2;
    const distance = Math.sqrt(random()) * GRID_DOT_RADIUS;
    return {
      x: -1 + (column + 0.5) * stepX + Math.cos(angle) * distance * stepX,
      y: -1 + (row + 0.5) * stepY + Math.sin(angle) * distance * stepY,
      accent: accentDots.has(dot) ? 1 : 0,
    };
  });
  return burstInto(previous, targets);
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

/** Builders for the last formation, keyed by `heroEnding` in profile.js. */
const ENDING_BUILDERS = {
  grid: createGrid,
  scatter: createScatter,
  web: createWebsite,
  app: createApp,
  logo: createLogo,
  growth: createGrowth,
  name: createName,
};

export const ENDINGS = Object.keys(ENDING_BUILDERS);
export const DEFAULT_ENDING = "app";

/**
 * Endings laid out in the spread frame (-1…1 over the frame the page gives
 * the renderer, usually the whole hero) instead of the stage's design box.
 * `narrow`: whether it still spreads on narrow screens, where the copy sits
 * under the stage. A shapeless scatter can; a layout like `web` can't.
 */
const SPREAD_ENDINGS = { grid: { narrow: true }, scatter: { narrow: true }, web: { narrow: false } };

/**
 * @param {{ count: number, name: string, fontFamily: string, ending?: string, aspect?: number }} options
 *   `aspect`: width / height of the spread frame, for endings that need square spacing.
 * @returns {{
 *   positions: Float32Array[], accents: Float32Array[], seeds: Float32Array,
 *   spreadIndex: number, spreadsOnNarrow: boolean,
 * }}
 *   positions[f] holds x,y pairs for formation f; accents[f] one value per point;
 *   seeds holds four random values per point (timing, path, drift, size);
 *   spreadIndex is the formation laid out in the spread frame, or -1;
 *   spreadsOnNarrow says whether it spreads on narrow screens too.
 */
export function createFormations({ count, name, fontFamily, ending = DEFAULT_ENDING, aspect = DESIGN_WIDTH / DESIGN_HEIGHT }) {
  const random = createRandom(SEED);
  const builders = [createRawData, createTable, createDashboard, createModel, ENDING_BUILDERS[ending] ?? createApp];

  const formations = [];
  builders.forEach((build) => {
    formations.push(build(count, random, { name, fontFamily, aspect, previous: formations.at(-1) }));
  });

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

  const spread = Object.hasOwn(SPREAD_ENDINGS, ending) ? SPREAD_ENDINGS[ending] : null;
  const spreadIndex = spread ? builders.length - 1 : -1;

  return { positions, accents, seeds, spreadIndex, spreadsOnNarrow: Boolean(spread?.narrow) };
}
