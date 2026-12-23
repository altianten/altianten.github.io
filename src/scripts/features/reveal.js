/**
 * Adds .is-visible to [data-reveal] elements the first time they scroll into
 * view. CSS decides what that reveals (dot charts filling, the process line
 * drawing). Reduced-motion visitors get everything visible straight away.
 */
import { selectAll } from "../core/dom.js";
import { prefersReducedMotion } from "../core/motion.js";

export function initReveal(scope = document) {
  const targets = selectAll("[data-reveal]", scope);

  if (prefersReducedMotion() || !("IntersectionObserver" in window)) {
    targets.forEach((target) => target.classList.add("is-visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      });
    },
    { rootMargin: "0px 0px -15% 0px" },
  );

  targets.forEach((target) => observer.observe(target));
}
