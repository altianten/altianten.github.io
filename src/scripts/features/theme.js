/**
 * Light/dark theme.
 *
 * The initial theme is set by the inline script in index.html (saved choice,
 * otherwise dark, the site's home look). This module handles the dial and the switch
 * itself: with the View Transitions API the new theme grows out of the dial
 * as a circle; otherwise it swaps instantly.
 */
import { createSvgElement, select } from "../core/dom.js";
import { prefersReducedMotion } from "../core/motion.js";
import { STORAGE_KEYS, writeStorage } from "../core/storage.js";
import { onLanguageChange, t } from "./i18n.js";

const REVEAL_DURATION_MS = 760;
const REVEAL_EASING = "cubic-bezier(0.65, 0, 0.35, 1)";

const root = document.documentElement;

const getTheme = () => (root.dataset.theme === "dark" ? "dark" : "light");

// Toggle dots ----------------------------------------------------------------------
// Nine dots in a 24×24 box: a sun (core + eight rays) in light mode, a crescent
// moon in dark mode. CSS (theme-toggle.css) animates between the two layouts.

const CORE_RADIUS = 3.2;
const RAY_RADIUS = 1.35;

function getDotLayouts() {
  const sunRays = Array.from({ length: 8 }, (_, index) => {
    const angle = (-90 + index * 45) * (Math.PI / 180);
    return { x: 12 + Math.cos(angle) * 8.6, y: 12 + Math.sin(angle) * 8.6, scale: 1 };
  });

  // Moon: six rays trace the outer edge of a crescent, two trace the inner
  // edge, and the core settles into its thick middle.
  const onArc = (cx, cy, radius, degrees) => {
    const angle = degrees * (Math.PI / 180);
    return { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius, scale: 1.1 };
  };
  const moonRays = [
    ...[70, 115, 160, 200, 245, 290].map((degrees) => onArc(12, 12, 8.6, degrees)),
    ...[128, 232].map((degrees) => onArc(16.5, 12, 6.2, degrees)),
  ];

  return {
    sun: [{ x: 12, y: 12, scale: 1 }, ...sunRays],
    moon: [{ x: 6.6, y: 12, scale: 0.72 }, ...moonRays],
  };
}

function renderToggleDots(svg) {
  const { sun, moon } = getDotLayouts();
  const dots = sun.map((sunDot, index) => {
    const moonDot = moon[index];
    const dot = createSvgElement("circle", {
      class: index === 0 ? "theme-toggle__dot theme-toggle__dot--core" : "theme-toggle__dot",
      cx: 0,
      cy: 0,
      r: index === 0 ? CORE_RADIUS : RAY_RADIUS,
    });
    dot.style.setProperty("--dot-index", String(index));
    dot.style.setProperty("--sun-x", `${sunDot.x}px`);
    dot.style.setProperty("--sun-y", `${sunDot.y}px`);
    dot.style.setProperty("--sun-scale", String(sunDot.scale));
    dot.style.setProperty("--moon-x", `${moonDot.x}px`);
    dot.style.setProperty("--moon-y", `${moonDot.y}px`);
    dot.style.setProperty("--moon-scale", String(moonDot.scale));
    return dot;
  });
  svg.replaceChildren(...dots);
}

function syncThemeColorMeta() {
  const meta = select('meta[name="theme-color"]');
  if (!meta) return;
  meta.content = getComputedStyle(root).getPropertyValue("--color-bg").trim();
}

function getRevealRadius({ x, y }) {
  return Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
}

/**
 * @param {"light" | "dark"} theme
 * @param {{ x: number, y: number } | null} origin  Viewport point the reveal grows from.
 * @param {() => void} onApplied
 */
function switchTheme(theme, origin, onApplied) {
  const apply = () => {
    root.dataset.theme = theme;
    onApplied();
  };

  const canReveal = origin && typeof document.startViewTransition === "function" && !prefersReducedMotion();

  if (!canReveal) {
    apply();
    return;
  }

  const transition = document.startViewTransition(apply);
  const radius = getRevealRadius(origin);

  transition.ready
    .then(() => {
      root.animate(
        {
          clipPath: [
            `circle(0px at ${origin.x}px ${origin.y}px)`,
            `circle(${radius}px at ${origin.x}px ${origin.y}px)`,
          ],
        },
        {
          duration: REVEAL_DURATION_MS,
          easing: REVEAL_EASING,
          pseudoElement: "::view-transition-new(root)",
        },
      );
    })
    .catch(() => {
      // Transition was skipped (e.g. tab hidden); the theme is already applied.
    });
}

/** @param {HTMLButtonElement} button */
export function initThemeToggle(button) {
  const label = select("[data-theme-label]", button);
  renderToggleDots(select("[data-theme-toggle-dots]", button));

  const syncControl = () => {
    const actionLabel = t(getTheme() === "dark" ? "theme.toLight" : "theme.toDark");
    label.textContent = actionLabel;
    button.title = actionLabel;
    syncThemeColorMeta();
  };

  button.addEventListener("click", () => {
    const nextTheme = getTheme() === "dark" ? "light" : "dark";
    const bounds = button.getBoundingClientRect();
    const origin = { x: bounds.left + bounds.width / 2, y: bounds.top + bounds.height / 2 };

    writeStorage(STORAGE_KEYS.theme, nextTheme);
    switchTheme(nextTheme, origin, syncControl);
  });

  onLanguageChange(syncControl);
  syncControl();
}
