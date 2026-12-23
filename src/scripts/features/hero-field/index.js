/**
 * Hero animation: thousands of data points that keep re-forming as raw data,
 * a table, a dashboard, a model, and finally the ending chosen in profile.js
 * (a finished app by default; see ENDINGS in formations.js).
 *
 * Drawn live with WebGL 2, so it stays sharp at any size, runs at the
 * display's refresh rate and reacts to the pointer. Devices without WebGL 2
 * (rare) get a still of the final formation drawn with Canvas 2D instead.
 */
import { select } from "../../core/dom.js";
import { damp, prefersReducedMotion } from "../../core/motion.js";
import { onLanguageChange, t } from "../i18n.js";
import { DEFAULT_ENDING, DESIGN_HEIGHT, DESIGN_WIDTH, ENDINGS, createFormations } from "./formations.js";
import { createParticleRenderer } from "./renderer.js";
import { ENDING_STILL_SECONDS, HERO_STEPS, getTimelineState } from "./timeline.js";

export const DISPLAY_FONT_FAMILY = '"Funnel Display"';

const MAX_PIXEL_RATIO = 2;
const POINTER_LAMBDA = 10;

/** Wide enough for a spread ending to fill the whole hero beside the copy. */
const SPREAD_MEDIA = window.matchMedia("(min-width: 64rem)");

/** Scale the particle count with the hero's area: dense on desktop, lighter on phones. */
export function particleCountFor(width, height) {
  return Math.round(Math.min(16000, Math.max(6000, (width * height) / 90)));
}

function parseHexColor(value) {
  const hex = value.trim().replace("#", "");
  const full = hex.length === 3 ? [...hex].map((c) => c + c).join("") : hex;
  return [0, 2, 4].map((offset) => parseInt(full.slice(offset, offset + 2), 16) / 255);
}

/** Particle colours come from the theme tokens, so they always match the page. */
export function readThemeColors() {
  const styles = getComputedStyle(document.documentElement);
  return {
    ink: parseHexColor(styles.getPropertyValue("--color-field-ink")),
    accent: parseHexColor(styles.getPropertyValue("--color-field-accent")),
  };
}

/** Run `callback` whenever the theme attribute on <html> changes. */
const onThemeChange = (callback) =>
  new MutationObserver(callback).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });

/**
 * Where things are, in CSS px relative to the canvas: the stage box, the
 * frame a spread ending fills (the whole canvas on wide screens, or always
 * when `spreadsOnNarrow`; else the stage) and the copy it should dim behind.
 */
function measureLayout(canvas, stage, masks, spreadsOnNarrow) {
  const canvasBounds = canvas.getBoundingClientRect();
  const relative = (element) => {
    const bounds = element.getBoundingClientRect();
    return { x: bounds.left - canvasBounds.left, y: bounds.top - canvasBounds.top, width: bounds.width, height: bounds.height };
  };
  const stageRect = relative(stage);
  const isSpread = spreadsOnNarrow || SPREAD_MEDIA.matches;

  return {
    canvasWidth: canvasBounds.width,
    canvasHeight: canvasBounds.height,
    stage: stageRect,
    spread: isSpread ? { x: 0, y: 0, width: canvasBounds.width, height: canvasBounds.height } : stageRect,
    masks: isSpread ? masks.map(relative) : [],
  };
}

/** The ending from profile.js; in dev, `?ending=` in the URL overrides it for quick comparison. */
function resolveEnding(ending) {
  const override = import.meta.env.DEV ? new URLSearchParams(location.search).get("ending") : null;
  const chosen = override ?? ending;
  return ENDINGS.includes(chosen) ? chosen : DEFAULT_ENDING;
}

// Caption -------------------------------------------------------------------------

function createCaption(root, ending) {
  const number = select("[data-hero-step-number]", root);
  const label = select("[data-hero-step-label]", root);
  const progress = select("[data-hero-step-progress]", root);
  let shownStep = -1;

  const showStep = (stepIndex) => {
    shownStep = stepIndex;
    number.textContent = String(stepIndex + 1).padStart(2, "0");
    const { key } = HERO_STEPS[stepIndex];
    label.textContent = t(key === "ending" ? `hero.endings.${ending}` : `hero.steps.${key}`);
  };

  onLanguageChange(() => shownStep >= 0 && showStep(shownStep));

  return {
    update(state) {
      if (state.stepIndex !== shownStep) showStep(state.stepIndex);
      progress.style.transform = `scaleX(${state.cycleProgress.toFixed(4)})`;
    },
  };
}

// Realtime ---------------------------------------------------------------------------

async function startRealtime({ hero, canvas, stage, masks, caption, name, ending }) {
  await document.fonts.load(`760 100px ${DISPLAY_FONT_FAMILY}`).catch(() => {});

  const heroBounds = hero.getBoundingClientRect();
  const formations = createFormations({
    count: particleCountFor(heroBounds.width, heroBounds.height),
    name,
    ending,
    aspect: heroBounds.width / heroBounds.height,
    fontFamily: DISPLAY_FONT_FAMILY,
  });

  const renderer = createParticleRenderer(canvas, formations);
  if (!renderer) return false;

  const pointer = { x: 1e6, y: 1e6, strength: 0, targetX: 1e6, targetY: 1e6, targetStrength: 0 };
  let elapsed = 0;
  let lastFrame = 0;
  let frameId = 0;
  let isVisible = true;

  const draw = (seconds, deltaMs = 16.7) => {
    pointer.x = damp(pointer.x, pointer.targetX, POINTER_LAMBDA, deltaMs);
    pointer.y = damp(pointer.y, pointer.targetY, POINTER_LAMBDA, deltaMs);
    pointer.strength = damp(pointer.strength, pointer.targetStrength, POINTER_LAMBDA * 0.6, deltaMs);

    const state = getTimelineState(seconds);
    renderer.render({ ...state, pointer });
    caption.update(state);
  };

  const drawStill = () => draw(prefersReducedMotion() ? ENDING_STILL_SECONDS : elapsed);

  const tick = (now) => {
    const deltaMs = Math.min(now - lastFrame, 100);
    lastFrame = now;
    elapsed += deltaMs / 1000;
    draw(elapsed, deltaMs);
    frameId = requestAnimationFrame(tick);
  };

  const shouldRun = () => isVisible && !document.hidden && !prefersReducedMotion();

  const syncLoop = () => {
    if (shouldRun() && !frameId) {
      lastFrame = performance.now();
      frameId = requestAnimationFrame(tick);
    } else if (!shouldRun() && frameId) {
      cancelAnimationFrame(frameId);
      frameId = 0;
    }
  };

  const layout = () => {
    const { canvasWidth, canvasHeight, ...rects } = measureLayout(canvas, stage, masks, formations.spreadsOnNarrow);
    renderer.resize(canvasWidth, canvasHeight, Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO));
    renderer.setLayout(rects);
    if (!frameId) drawStill();
  };

  renderer.setColors(readThemeColors());
  layout();
  new ResizeObserver(layout).observe(hero);
  SPREAD_MEDIA.addEventListener("change", layout);

  // Theme switch: recolour immediately (the view transition captures the live canvas).
  onThemeChange(() => {
    renderer.setColors(readThemeColors());
    if (!frameId) drawStill();
  });

  // Pointer: particles part around a fine pointer.
  if (window.matchMedia("(pointer: fine)").matches) {
    hero.addEventListener("pointermove", (event) => {
      const canvasBounds = canvas.getBoundingClientRect();
      const point = renderer.toFieldSpace(event.clientX - canvasBounds.left, event.clientY - canvasBounds.top);
      pointer.targetX = point.x;
      pointer.targetY = point.y;
      pointer.targetStrength = 1;
      if (pointer.strength === 0) {
        pointer.x = point.x;
        pointer.y = point.y;
      }
    });
    hero.addEventListener("pointerleave", () => {
      pointer.targetStrength = 0;
    });
  }

  new IntersectionObserver(([entry]) => {
    isVisible = entry.isIntersecting;
    syncLoop();
  }).observe(hero);
  document.addEventListener("visibilitychange", syncLoop);
  window.matchMedia("(prefers-reduced-motion: reduce)").addEventListener("change", () => {
    syncLoop();
    if (!frameId) drawStill();
  });

  syncLoop();
  return true;
}

// Still fallback (no WebGL 2) --------------------------------------------------------

/** Draw the final formation once with Canvas 2D, and again on resize or theme change. */
async function startStill({ hero, canvas, stage, masks, caption, name, ending }) {
  await document.fonts.load(`760 100px ${DISPLAY_FONT_FAMILY}`).catch(() => {});
  const context = canvas.getContext("2d");
  if (!context) return;

  const heroBounds = hero.getBoundingClientRect();
  const formations = createFormations({
    count: 6000,
    name,
    ending,
    aspect: heroBounds.width / heroBounds.height,
    fontFamily: DISPLAY_FONT_FAMILY,
  });
  const endingFormation = HERO_STEPS.at(-1).formation;
  const positions = formations.positions[endingFormation];
  const accents = formations.accents[endingFormation];
  const isSpread = formations.spreadIndex === endingFormation;
  const toCss = (rgb) => `rgb(${rgb.map((channel) => Math.round(channel * 255)).join(" ")})`;
  const isCovered = (x, y, rects) =>
    rects.some((rect) => x >= rect.x && x <= rect.x + rect.width && y >= rect.y && y <= rect.y + rect.height);

  const draw = () => {
    const { canvasWidth, canvasHeight, stage: stageRect, spread, masks: maskRects } = measureLayout(
      canvas,
      stage,
      masks,
      formations.spreadsOnNarrow,
    );
    const pixelRatio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    canvas.width = Math.round(canvasWidth * pixelRatio);
    canvas.height = Math.round(canvasHeight * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

    // Design units (stage) or -1…1 (spread) → canvas px.
    const frame = isSpread ? spread : stageRect;
    const unit = Math.min(stageRect.width / DESIGN_WIDTH, stageRect.height / DESIGN_HEIGHT);
    const scaleX = isSpread ? frame.width / 2 : unit;
    const scaleY = isSpread ? frame.height / 2 : unit;
    const centerX = frame.x + frame.width / 2;
    const centerY = frame.y + frame.height / 2;
    const colors = readThemeColors();

    context.clearRect(0, 0, canvasWidth, canvasHeight);
    for (let index = 0; index < accents.length; index += 1) {
      const x = centerX + positions[index * 2] * scaleX;
      const y = centerY - positions[index * 2 + 1] * scaleY;
      const covered = isSpread && isCovered(x, y, maskRects);
      if (covered && index % 7 !== 0) continue;
      context.globalAlpha = covered ? 0.35 : 1;
      context.fillStyle = toCss(accents[index] > 0.5 ? colors.accent : colors.ink);
      context.fillRect(x - 1, y - 1, 2, 2);
    }
    context.globalAlpha = 1;
  };

  draw();
  caption.update(getTimelineState(ENDING_STILL_SECONDS));
  new ResizeObserver(draw).observe(hero);
  onThemeChange(draw);
}

/**
 * @param {{
 *   hero: HTMLElement, canvas: HTMLCanvasElement, stage: HTMLElement,
 *   captionRoot: HTMLElement, name: string, ending?: string,
 *   masks?: HTMLElement[],
 * }} options  `masks`: page copy a spread ending dims behind (up to four).
 * @returns {Promise<void>} Resolves once the first frame is on screen.
 */
export async function initHeroField({ hero, canvas, stage, captionRoot, name, ending, masks = [] }) {
  const resolvedEnding = resolveEnding(ending);
  const caption = createCaption(captionRoot, resolvedEnding);
  const options = { hero, stage, masks: masks.filter(Boolean).slice(0, 4), caption, name, ending: resolvedEnding };

  try {
    if (await startRealtime({ ...options, canvas })) return;
  } catch (error) {
    console.warn("WebGL hero unavailable, showing a still instead.", error);
  }

  // A canvas that failed to give a WebGL context can't give a 2D one: swap it.
  const stillCanvas = canvas.cloneNode(false);
  canvas.replaceWith(stillCanvas);
  await startStill({ ...options, canvas: stillCanvas });
}
