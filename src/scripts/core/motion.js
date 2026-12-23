/** Motion utilities shared by interactive features. */

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

export const prefersReducedMotion = () => reducedMotionQuery.matches;

export const clamp = (value, min, max) => Math.min(Math.max(value, min), max);

/**
 * Frame-rate independent smoothing. Moves `current` toward `target` by the
 * same amount per second whether the display runs at 60, 90 or 120 Hz.
 *
 * @param {number} current
 * @param {number} target
 * @param {number} lambda   Higher is snappier (roughly "1 / seconds to settle").
 * @param {number} deltaMs  Time since the previous frame.
 */
export function damp(current, target, lambda, deltaMs) {
  return current + (target - current) * (1 - Math.exp((-lambda * deltaMs) / 1000));
}

/**
 * Resolve when `element` finishes a transition on `propertyName`, or after
 * `timeoutMs` as a fallback (e.g. reduced motion, or no transition at all).
 */
export function waitForTransition(element, propertyName, timeoutMs) {
  return new Promise((resolve) => {
    const finish = () => {
      element.removeEventListener("transitionend", handleEnd);
      clearTimeout(timer);
      resolve();
    };
    const handleEnd = (event) => {
      if (event.target === element && event.propertyName === propertyName) finish();
    };
    const timer = setTimeout(finish, timeoutMs);
    element.addEventListener("transitionend", handleEnd);
  });
}

/** Resolve on the frame after next, so a starting style is painted before it changes. */
export const nextPaint = () =>
  new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
