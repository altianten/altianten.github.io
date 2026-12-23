/**
 * Work showcase: renders the case studies and keeps the pinned media frame
 * in step with whichever case is in the middle of the viewport.
 */
import { projects } from "../../content/projects.js";
import { createElement, select } from "../core/dom.js";
import { createCover } from "./covers.js";
import { localize, onLanguageChange, t } from "./i18n.js";

const pad = (value) => String(value).padStart(2, "0");

function createMetrics(project) {
  return createElement(
    "dl",
    { className: "case__metrics" },
    (project.metrics ?? []).map(({ value, label }) =>
      createElement("div", { className: "case__metric" }, [
        // dt must precede dd in markup; CSS flips them so the number sits on top.
        createElement("dt", { className: "case__metric-label", text: localize(label) }),
        createElement("dd", { className: "case__metric-value", text: localize(value) }),
      ]),
    ),
  );
}

function createCase(project, index) {
  const title = localize(project.title);

  return createElement("li", { className: "case", attributes: { "data-case-index": String(index) } }, [
    createElement("div", { className: "case__media", attributes: { "aria-hidden": "true" } }, [createCover(project)]),
    createElement("p", { className: "case__category", text: localize(project.category) }),
    createElement("h3", { className: "case__title", text: title }),
    createElement("p", { className: "case__summary", text: localize(project.summary) }),
    createMetrics(project),
    createElement("p", { className: "case__stack", text: (project.stack ?? []).join(", ") }),
    createElement("div", { className: "case__actions" }, [
      createElement(
        "button",
        {
          className: "button",
          attributes: {
            type: "button",
            "data-open-case": String(index),
            "aria-haspopup": "dialog",
            "aria-label": t("work.openCaseFor", { title }),
          },
        },
        [createElement("span", { text: t("work.openCase") })],
      ),
    ]),
  ]);
}

/**
 * @param {{
 *   root: HTMLElement,
 *   dialog: ReturnType<typeof import("./project-dialog.js").createProjectDialog>,
 * }} options
 */
export function initShowcase({ root, dialog }) {
  const list = select("[data-showcase-list]", root);
  const frames = select("[data-showcase-frames]", root);
  const current = select("[data-showcase-current]", root);
  const total = select("[data-showcase-total]", root);
  const progress = select("[data-showcase-progress]", root);

  let activeIndex = 0;
  let observer = null;

  const setActive = (index) => {
    activeIndex = index;
    [...frames.children].forEach((slide, slideIndex) => slide.classList.toggle("is-active", slideIndex === index));
    [...list.children].forEach((item, itemIndex) => item.classList.toggle("is-active", itemIndex === index));
    current.textContent = pad(index + 1);
    const ratio = projects.length > 1 ? index / (projects.length - 1) : 1;
    progress.style.setProperty("--showcase-progress", ratio.toFixed(3));
  };

  const render = () => {
    frames.replaceChildren(
      ...projects.map((project) =>
        createElement("div", { className: "showcase__slide" }, [createCover(project, { eager: true })]),
      ),
    );
    list.replaceChildren(...projects.map(createCase));
    total.textContent = pad(projects.length);

    // A case is active while it crosses the middle band of the viewport.
    observer?.disconnect();
    observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.find((entry) => entry.isIntersecting);
        if (visible) setActive(Number(visible.target.dataset.caseIndex));
      },
      { rootMargin: "-45% 0px -45% 0px" },
    );
    [...list.children].forEach((item) => observer.observe(item));

    setActive(activeIndex);
  };

  list.addEventListener("click", (event) => {
    const button = event.target.closest("[data-open-case]");
    if (button) dialog.open(projects[Number(button.dataset.openCase)]);
  });

  render();
  onLanguageChange(render);
}
