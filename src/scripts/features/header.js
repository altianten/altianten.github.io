/**
 * Header state: a hairline once the page scrolls, and the nav link for the
 * section currently in view.
 */
import { selectAll } from "../core/dom.js";

const SCROLLED_OFFSET_PX = 8;

function trackScrolledState(header) {
  let isQueued = false;

  const update = () => {
    header.classList.toggle("is-scrolled", window.scrollY > SCROLLED_OFFSET_PX);
    isQueued = false;
  };

  window.addEventListener(
    "scroll",
    () => {
      if (isQueued) return;
      isQueued = true;
      requestAnimationFrame(update);
    },
    { passive: true },
  );

  update();
}

function trackActiveSection(header) {
  const links = selectAll('.site-nav a[href^="#"]', header);
  const linkBySectionId = new Map(links.map((link) => [link.hash.slice(1), link]));
  const sections = [...linkBySectionId.keys()]
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  const setActive = (activeId) => {
    links.forEach((link) => {
      if (link.hash.slice(1) === activeId) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });
  };

  // A section counts as active while it crosses the middle band of the viewport.
  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries.find((entry) => entry.isIntersecting);
      if (visible) setActive(visible.target.id);
    },
    { rootMargin: "-45% 0px -50% 0px" },
  );

  sections.forEach((section) => observer.observe(section));

  // Clear the highlight when back in the hero.
  const hero = document.getElementById("top");
  if (hero) {
    new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) setActive(null);
      },
      { rootMargin: "-45% 0px -50% 0px" },
    ).observe(hero);
  }
}

/** @param {HTMLElement} header */
export function initHeader(header) {
  trackScrolledState(header);
  trackActiveSection(header);
}
