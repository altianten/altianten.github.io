/**
 * Generated project covers.
 *
 * Each pattern is a small function that draws into a 400×250 (16:10) SVG. Colours
 * are applied through CSS classes (styles/components/cover.css), so a cover
 * follows the active theme and stays sharp at any pixel density.
 */
import { createElement, createSvgElement } from "../core/dom.js";
import { localize } from "./i18n.js";

const WIDTH = 400;
const HEIGHT = 250;
const LABEL_SIZE = 22;
const LABEL_MAX_WIDTH = WIDTH - 48;
// Rough advance width of Mona Sans Expanded Bold, in em, for sizing the label.
const LABEL_EM_PER_CHAR = 0.72;

/** Lontara letters are built from rhombic strokes, so: nested diamonds on a dot grid. */
function drawGrid() {
  const shapes = [];

  for (let column = 0; column <= 12; column += 1) {
    for (let row = 0; row <= 8; row += 1) {
      shapes.push(
        createSvgElement("circle", {
          class: "cover__fill cover__line--faint",
          cx: 20 + column * 30,
          cy: 15 + row * 30,
          r: 1.6,
        }),
      );
    }
  }

  const centerX = 260;
  const centerY = 115;
  [95, 65, 38].forEach((size) => {
    shapes.push(
      createSvgElement("path", {
        class: "cover__line",
        d: `M${centerX} ${centerY - size} L${centerX + size} ${centerY} L${centerX} ${centerY + size} L${centerX - size} ${centerY} Z`,
      }),
    );
  });

  shapes.push(
    createSvgElement("path", {
      class: "cover__mark",
      d: `M${centerX} ${centerY - 14} L${centerX + 14} ${centerY} L${centerX} ${centerY + 14} L${centerX - 14} ${centerY} Z`,
    }),
  );

  return shapes;
}

/** A market's daily rounds: concentric orbits with one stop marked. */
function drawOrbits() {
  const shapes = [];
  const centerX = 300;
  const centerY = 105;

  for (let radius = 28; radius <= 280; radius += 28) {
    shapes.push(
      createSvgElement("circle", {
        class: radius % 56 === 0 ? "cover__line" : "cover__line cover__line--faint",
        cx: centerX,
        cy: centerY,
        r: radius,
      }),
    );
  }

  const angle = (-200 * Math.PI) / 180;
  shapes.push(
    createSvgElement("circle", {
      class: "cover__mark",
      cx: centerX + Math.cos(angle) * 112,
      cy: centerY + Math.sin(angle) * 112,
      r: 12,
    }),
  );
  shapes.push(createSvgElement("circle", { class: "cover__fill", cx: centerX, cy: centerY, r: 5 }));

  return shapes;
}

/** Stock levels as horizontal bars, one batch highlighted. */
function drawStripes() {
  const shapes = [];
  const widths = [210, 260, 150, 300, 230, 120];
  const highlighted = 3;

  for (let offset = -HEIGHT; offset < WIDTH; offset += 16) {
    shapes.push(
      createSvgElement("line", {
        class: "cover__line cover__line--faint",
        x1: offset,
        y1: HEIGHT,
        x2: offset + HEIGHT,
        y2: 0,
      }),
    );
  }

  widths.forEach((width, index) => {
    shapes.push(
      createSvgElement("rect", {
        class: index === highlighted ? "cover__mark" : "cover__fill",
        x: 24,
        y: 24 + index * 28,
        width,
        height: 14,
        rx: 2,
      }),
    );
  });

  return shapes;
}

/** Tide lines with a low sun. */
function drawWaves() {
  const shapes = [];
  const highlighted = 4;

  for (let index = 0; index < 8; index += 1) {
    const baseline = 60 + index * 20;
    const amplitude = 6 + index * 0.8;
    const phase = index * 0.6;
    let d = "";

    for (let x = 0; x <= WIDTH; x += 8) {
      const y = baseline + Math.sin(x / 38 + phase) * amplitude;
      d += `${x === 0 ? "M" : "L"}${x} ${y.toFixed(1)} `;
    }

    shapes.push(
      createSvgElement("path", {
        class: index === highlighted ? "cover__line cover__line--mark" : "cover__line cover__line--faint",
        d: d.trim(),
      }),
    );
  }

  shapes.push(createSvgElement("circle", { class: "cover__mark", cx: 320, cy: 40, r: 20 }));
  return shapes;
}

/** Project title in the bottom-left corner, shrunk to fit long names. */
function createLabel(title) {
  const estimatedWidth = title.length * LABEL_SIZE * LABEL_EM_PER_CHAR;
  const fontSize = Math.min(LABEL_SIZE, (LABEL_SIZE * LABEL_MAX_WIDTH) / estimatedWidth);

  const label = createSvgElement("text", {
    class: "cover__label",
    x: 24,
    y: HEIGHT - 22,
    "font-size": fontSize.toFixed(1),
  });
  label.textContent = title;
  return label;
}

const PATTERNS = {
  grid: drawGrid,
  orbits: drawOrbits,
  stripes: drawStripes,
  waves: drawWaves,
};

/**
 * @param {{ title: string | object, image?: string, cover?: { pattern?: string, tone?: string } }} project
 * @param {{ eager?: boolean }} [options]  Load a screenshot right away instead of lazily.
 * @returns {Element}
 */
export function createCover(project, { eager = false } = {}) {
  if (project.image) {
    return createElement("img", {
      className: "cover-image",
      attributes: {
        src: project.image,
        alt: "",
        loading: eager ? "eager" : "lazy",
        decoding: "async",
      },
    });
  }

  const pattern = PATTERNS[project.cover?.pattern] ?? drawGrid;
  const tone = project.cover?.tone ?? "ink";

  return createSvgElement(
    "svg",
    {
      class: `cover cover--${tone}`,
      viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
      preserveAspectRatio: "xMidYMid slice",
      "aria-hidden": "true",
      focusable: "false",
    },
    [
      createSvgElement("rect", { class: "cover__bg", width: WIDTH, height: HEIGHT }),
      ...pattern(),
      createLabel(localize(project.title)),
    ],
  );
}
