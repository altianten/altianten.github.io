/**
 * Project detail panel built on <dialog>, which brings focus trapping,
 * Escape to close and focus return for free. This module fills the panel
 * from a project entry and adds the slide-in and slide-out timing around
 * showModal() and close().
 */
import { createElement, select, selectAll } from "../core/dom.js";
import { nextPaint, waitForTransition } from "../core/motion.js";
import { createCover } from "./covers.js";
import { localize, onLanguageChange } from "./i18n.js";

const CLOSE_TIMEOUT_MS = 700;

const createList = (items, className) =>
  items.map((text) => createElement("li", { className, text }));

/** @param {HTMLDialogElement} dialog */
export function createProjectDialog(dialog) {
  const panel = select(".project-dialog__panel", dialog);
  const fields = Object.fromEntries(
    selectAll("[data-dialog-field]", dialog).map((element) => [element.dataset.dialogField, element]),
  );

  let currentProject = null;
  let isClosing = false;

  const fill = (project) => {
    const meta = [localize(project.category), project.year].filter(Boolean).join(", ");
    fields.meta.textContent = meta;
    fields.title.textContent = localize(project.title);
    fields.summary.textContent = localize(project.summary);

    fields.metrics.replaceChildren(
      ...(project.metrics ?? []).map(({ value, label }) =>
        createElement("div", { className: "project-dialog__metric" }, [
          // dt must precede dd in markup; CSS flips them so the number sits on top.
          createElement("dt", { className: "project-dialog__metric-label", text: localize(label) }),
          createElement("dd", { className: "project-dialog__metric-value", text: localize(value) }),
        ]),
      ),
    );

    fields.challenge.textContent = localize(project.challenge) ?? "";
    fields.solution.textContent = localize(project.solution) ?? "";
    fields.features.replaceChildren(...createList(localize(project.features) ?? [], "project-dialog__feature"));
    fields.result.textContent = localize(project.result) ?? "";
    fields.stack.replaceChildren(...createList(project.stack ?? [], "project-dialog__tool"));

    fields.links.replaceChildren(
      ...(project.links ?? []).map(({ label, href }) =>
        createElement("li", {}, [
          createElement("a", {
            className: "text-link",
            text: localize(label),
            attributes: { href, target: "_blank", rel: "noopener noreferrer" },
          }),
        ]),
      ),
    );

    // Hide sections a project doesn't fill in.
    selectAll(".project-dialog__section", dialog).forEach((section) => {
      section.hidden = !section.querySelector("p:not(:empty), li");
    });
  };

  const open = async (project) => {
    currentProject = project;
    fill(project);
    fields.cover.replaceChildren(createCover(project, { eager: true }));

    panel.scrollTop = 0;
    dialog.showModal();
    await nextPaint();
    dialog.classList.add("is-visible");
  };

  const close = async () => {
    if (!dialog.open || isClosing) return;
    isClosing = true;
    dialog.classList.remove("is-visible");
    await waitForTransition(panel, "transform", CLOSE_TIMEOUT_MS);
    dialog.close();
    isClosing = false;
  };

  // Escape: run the exit animation instead of closing instantly.
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    close();
  });

  // A click that lands on the dialog itself (not the panel) is a backdrop click.
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) close();
  });

  select("[data-dialog-close]", dialog).addEventListener("click", close);

  onLanguageChange(() => {
    if (currentProject && dialog.open) fill(currentProject);
  });

  return { open, close };
}
