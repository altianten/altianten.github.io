import { profile } from "../content/profile.js";
import { select, selectAll } from "./core/dom.js";
import { initAbout } from "./features/about.js";
import { initClocks } from "./features/clock.js";
import { initContact } from "./features/contact.js";
import { initFooter } from "./features/footer.js";
import { initHeader } from "./features/header.js";
import { initHeroField } from "./features/hero-field/index.js";
import { applyTranslations } from "./features/i18n.js";
import { initLanguageSwitch } from "./features/language-switch.js";
import { initLog } from "./features/log.js";
import { initProfile } from "./features/profile.js";
import { initReveal } from "./features/reveal.js";
import { createProjectDialog } from "./features/project-dialog.js";
import { initShowcase } from "./features/showcase.js";
import { initThemeToggle } from "./features/theme.js";

const FONT_WAIT_LIMIT_MS = 1200;

const whenFontsReady = () =>
  Promise.race([document.fonts.ready, new Promise((resolve) => setTimeout(resolve, FONT_WAIT_LIMIT_MS))]);

function boot() {
  applyTranslations();
  initProfile();

  initThemeToggle(select("[data-theme-toggle]"));
  initLanguageSwitch(select("[data-lang-switch]"));
  initHeader(select("[data-site-header]"));

  const dialog = createProjectDialog(select("[data-project-dialog]"));

  initShowcase({ root: select("[data-showcase]"), dialog });

  const log = initLog({
    section: select("#log"),
    navItems: selectAll('[data-nav-item="log"]'),
    list: select("[data-log-list]"),
    filters: select("[data-log-filters]"),
    emptyMessage: select("[data-log-empty]"),
  });

  initAbout({
    bio: select("[data-about-bio]"),
    now: {
      section: select("[data-now-section]"),
      updated: select("[data-now-updated]"),
      role: select("[data-now-role]"),
      summary: select("[data-now-summary]"),
      list: select("[data-now-list]"),
    },
    usage: select("[data-about-usage]"),
    usageNote: select("[data-about-usage-note]"),
    usageExtra: select("[data-about-usage-extra]"),
    mix: select("[data-about-mix]"),
    mixNote: select("[data-about-mix-note]"),
    principles: select("[data-principle-list]"),
    experience: select("[data-experience-list]"),
    experienceSection: select("[data-experience-section]"),
    dialog,
  });

  initContact({
    day: select("[data-contact-day]"),
    button: select("[data-copy-email]"),
    copyStatus: select("[data-copy-status]"),
    links: select("[data-contact-links]"),
    composer: select("[data-composer]"),
  });

  initFooter(select("[data-site-footer]"));

  initReveal();

  initClocks(selectAll("[data-clock]"), profile);

  const heroReady = initHeroField({
    hero: select("[data-hero]"),
    canvas: select("[data-hero-canvas]"),
    stage: select("[data-hero-stage]"),
    captionRoot: select("[data-hero-caption]"),
    name: profile.name,
    ending: profile.heroEnding,
    masks: ["[data-hero-copy]", "[data-hero-status]", "[data-hero-caption]", "[data-site-header]"].map((query) =>
      select(query),
    ),
  });

  // Reveal once fonts are in and the first hero frame is drawn.
  Promise.all([whenFontsReady(), heroReady]).finally(() => {
    log.refreshLayout();
    requestAnimationFrame(() => {
      document.documentElement.classList.remove("is-booting");
      document.documentElement.classList.add("is-ready");
    });
  });
}

boot();
