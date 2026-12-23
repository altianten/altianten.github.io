/**
 * The hero animation's script: which formation shows when, and for how long.
 * Shared by the live renderer, the caption, the video player and the video
 * capture tool, so all of them stay in step.
 *
 * Each step holds its formation, then morphs into the next one. After the
 * last step the cycle morphs back to the first, so it loops seamlessly.
 */

/** `chaos` (0–1) controls how much the particles drift while holding. */
export const HERO_STEPS = [
  { key: "raw", formation: 0, hold: 1.6, chaos: 1 },
  { key: "table", formation: 1, hold: 2.2, chaos: 0 },
  { key: "dashboard", formation: 2, hold: 2.2, chaos: 0 },
  { key: "model", formation: 3, hold: 2.2, chaos: 0.15 },
  { key: "ending", formation: 4, hold: 2.8, chaos: 0 },
];

export const MORPH_SECONDS = 1.7;

export const CYCLE_SECONDS = HERO_STEPS.reduce((sum, step) => sum + step.hold + MORPH_SECONDS, 0);

/** Time (s) at which the final formation is fully formed: used for the reduced-motion still. */
export const ENDING_STILL_SECONDS = HERO_STEPS.slice(0, 4).reduce((sum, step) => sum + step.hold + MORPH_SECONDS, 0) + 0.5;

/**
 * @param {number} seconds  Any time; wrapped into the cycle.
 * @returns {{
 *   from: number, to: number, morph: number,
 *   chaosFrom: number, chaosTo: number,
 *   stepIndex: number, cycleProgress: number,
 *   phase: number,
 * }}  `phase` is the position in the loop in radians (0–2π).
 */
export function getTimelineState(seconds) {
  const time = ((seconds % CYCLE_SECONDS) + CYCLE_SECONDS) % CYCLE_SECONDS;
  let start = 0;

  for (let index = 0; index < HERO_STEPS.length; index += 1) {
    const step = HERO_STEPS[index];
    const end = start + step.hold + MORPH_SECONDS;

    if (time < end) {
      const next = HERO_STEPS[(index + 1) % HERO_STEPS.length];
      const local = time - start;
      const morph = local <= step.hold ? 0 : (local - step.hold) / MORPH_SECONDS;

      return {
        from: step.formation,
        to: morph === 0 ? step.formation : next.formation,
        morph,
        chaosFrom: step.chaos,
        chaosTo: next.chaos,
        // The caption switches halfway through a morph, when the new shape reads.
        stepIndex: morph < 0.5 ? index : (index + 1) % HERO_STEPS.length,
        cycleProgress: time / CYCLE_SECONDS,
        phase: (time / CYCLE_SECONDS) * Math.PI * 2,
      };
    }

    start = end;
  }

  return { from: 0, to: 0, morph: 0, chaosFrom: 1, chaosTo: 1, stepIndex: 0, cycleProgress: 0, phase: 0 };
}
