/**
 * The link-preview image (1200 × 630) shown when the site is shared on
 * WhatsApp, LinkedIn, X and the like. Same look as the site's dark theme:
 * the name, the role, and a small dot chart echoing the hero animation.
 */
import { profile } from "../src/content/profile.js";
import { COLORS, FONT_FACES, escapeHtml, localize } from "./shared.mjs";

export const OG_SIZE = { width: 1200, height: 630 };

/** Column heights of the dot chart: scattered data on the left settling into rising bars. */
const BAR_HEIGHTS = [2, 4, 1, 3, 5, 3, 6, 4, 7, 6, 8, 9];
const CHART_ROWS = 9;

function renderDotChart() {
  const columns = BAR_HEIGHTS.map((height, column) => {
    const dots = Array.from({ length: CHART_ROWS }, (_, row) => {
      const fromBottom = CHART_ROWS - row;
      const isFilled = fromBottom <= height;
      const isTop = fromBottom === height;
      const className = isTop && column === BAR_HEIGHTS.length - 1 ? "dot dot--accent" : isFilled ? "dot dot--filled" : "dot";
      return `<span class="${className}"></span>`;
    });
    return `<span class="chart__column">${dots.join("")}</span>`;
  });
  return `<div class="chart">${columns.join("")}</div>`;
}

export function renderOgImage() {
  const role = localize(profile.role, "en");
  const location = localize(profile.location, "en");

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  ${FONT_FACES}
  * { box-sizing: border-box; margin: 0; }
  html, body { width: ${OG_SIZE.width}px; height: ${OG_SIZE.height}px; overflow: hidden; }
  body {
    display: grid;
    grid-template-columns: 1fr auto;
    align-items: end;
    gap: 64px;
    padding: 72px 80px;
    font-family: "Funnel Sans", sans-serif;
    color: ${COLORS.inkBlue100};
    background: ${COLORS.inkBlue950};
  }
  .mark { position: absolute; top: 72px; left: 80px; display: grid; grid-template-columns: repeat(3, 12px); gap: 7px; }
  .mark span { width: 12px; height: 12px; border-radius: 50%; background: ${COLORS.inkBlue100}; }
  .mark span:nth-child(1), .mark span:nth-child(2), .mark span:nth-child(4) { visibility: hidden; }
  .mark span:nth-child(3) { background: ${COLORS.mint300}; }
  .name {
    font-family: "Funnel Display", sans-serif;
    font-size: 148px;
    font-weight: 600;
    line-height: 0.9;
    letter-spacing: -0.045em;
  }
  .role { margin-top: 28px; font-size: 40px; font-weight: 500; letter-spacing: -0.01em; }
  .place { margin-top: 14px; font-size: 26px; color: ${COLORS.inkBlue300}; }
  .chart { display: flex; gap: 14px; align-items: end; padding-bottom: 8px; }
  .chart__column { display: grid; gap: 14px; }
  .dot { width: 18px; height: 18px; border-radius: 50%; border: 2.5px solid ${COLORS.inkBlue700}; }
  .dot--filled { background: ${COLORS.inkBlue200}; border-color: ${COLORS.inkBlue200}; }
  .dot--accent { background: ${COLORS.mint300}; border-color: ${COLORS.mint300}; }
</style>
</head>
<body>
  <div class="mark" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span></div>
  <div>
    <p class="name">${escapeHtml(profile.name)}</p>
    <p class="role">${escapeHtml(role)}</p>
    <p class="place">${escapeHtml(location)}</p>
  </div>
  ${renderDotChart()}
</body>
</html>`;
}
