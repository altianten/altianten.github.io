/**
 * About section: bio, what I'm working on now (the current role), two small
 * dot charts, the working process and earlier experience.
 *
 * - Skills: one row per skill in src/content/skills.js, dots filled up to its
 *   level, plus how many projects use it (counted from each project's stack).
 *   Grouped skills list their tools in small type. Stack tools no skill
 *   covers are listed underneath as "also used".
 * - Kinds of projects: counted from each project's category and any
 *   secondaryCategories, one dot per project.
 *
 * Both read the content files, so they stay accurate as projects change.
 */
import { profile } from "../../content/profile.js";
import { projects } from "../../content/projects.js";
import { SKILL_LEVEL_MAX, skills } from "../../content/skills.js";
import { createElement } from "../core/dom.js";
import { getLocale, localize, onLanguageChange, t } from "./i18n.js";

/** Count how many projects mention each value; most frequent first, ties A–Z. */
function countBy(values) {
  const counts = new Map();
  values.forEach((value) => counts.set(value, (counts.get(value) ?? 0) + 1));
  return [...counts]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

/**
 * One chart row: label (with an optional detail line), a track of `slots`
 * dots with the first `filled` ones filled, and the figure. Dots carry their
 * index so CSS can stagger them in.
 */
function createDotRow({ label, detail = "", filled, slots, value }, rowIndex) {
  const track = createElement(
    "span",
    { className: "dot-chart__track", attributes: { "aria-hidden": "true" } },
    Array.from({ length: slots }, (_, index) => {
      const dot = createElement("span", {
        className: index < filled ? "dot-chart__dot is-filled" : "dot-chart__dot",
      });
      dot.style.setProperty("--dot-index", String(index));
      return dot;
    }),
  );

  const row = createElement("li", { className: "dot-chart__row" }, [
    createElement("span", { className: "dot-chart__label", text: label }),
    track,
    createElement("span", { className: "dot-chart__value", text: value }),
    detail && createElement("span", { className: "dot-chart__detail", text: detail }),
  ]);
  row.style.setProperty("--row-index", String(rowIndex));
  return row;
}

/** Skills with how many projects use them; strongest first, then most used, then A–Z. */
function rankSkills() {
  return skills
    .map((skill) => ({
      ...skill,
      projectCount: projects.filter((project) => (project.stack ?? []).some((tool) => skill.uses.includes(tool))).length,
    }))
    .sort((a, b) => b.level - a.level || b.projectCount - a.projectCount || localize(a.label).localeCompare(localize(b.label)));
}

/** The tools behind a skill, unless it is just the one tool it's named after. */
function describeSkillTools(skill) {
  const [onlyTool] = skill.uses;
  return skill.uses.length === 1 && onlyTool === localize(skill.label) ? "" : skill.uses.join(", ");
}

/**
 * Fill a chart's list. Rows run top to bottom, then into the next column
 * where the layout has two, so the ranking reads down each column.
 * With `columns: 1` every row stays in the first column.
 */
function renderRows(list, rows, { columns = 2 } = {}) {
  list.style.setProperty("--row-count", String(Math.ceil(rows.length / columns)));
  list.replaceChildren(...rows.map((row, index) => createDotRow(row, index)));
}

/** Stack tools that no skill covers, most used first. */
function findUncoveredTools() {
  const covered = new Set(skills.flatMap((skill) => skill.uses));
  return countBy(projects.flatMap((project) => project.stack ?? []).filter((tool) => !covered.has(tool))).map(
    ({ label }) => label,
  );
}

function formatProjectCount(count) {
  const form = new Intl.PluralRules(getLocale()).select(count) === "one" ? "one" : "other";
  return t(`about.projectCount.${form}`, { count });
}

function createStep({ lead, text }, index) {
  const step = createElement("li", { className: "process__step" }, [
    createElement("span", { className: "process__number", text: String(index + 1).padStart(2, "0") }),
    createElement("span", { className: "process__node", attributes: { "aria-hidden": "true" } }),
    createElement("p", { className: "process__lead", text: localize(lead) }),
    createElement("p", { className: "process__text", text: localize(text) }),
  ]);
  step.style.setProperty("--step-index", String(index));
  return step;
}

/** What a past role involved: one sentence, then its projects, each opening its case study. */
function createRoleDetails(summary, work = []) {
  const items = work
    .map((slug) => projects.findIndex((project) => project.slug === slug))
    .filter((index) => index !== -1)
    .map((index) => {
      const title = localize(projects[index].title);
      return createElement("li", {}, [
        createElement("button", {
          className: "experience-item__case text-link",
          text: title,
          attributes: {
            type: "button",
            "data-open-case": String(index),
            "aria-haspopup": "dialog",
            "aria-label": t("work.openCaseFor", { title }),
          },
        }),
      ]);
    });

  return createElement("div", { className: "experience-item__details" }, [
    ...(summary ? [createElement("p", { className: "experience-item__summary", text: localize(summary) })] : []),
    ...(items.length ? [createElement("ul", { className: "experience-item__work" }, items)] : []),
  ]);
}

/** The current role: who and where, what I'm doing there, and on which projects. */
function renderNow(elements, { period, role, place, now }) {
  elements.updated.textContent = t("about.nowUpdated", { date: localize(now.updated) });
  elements.role.replaceChildren(
    createElement("span", { className: "now__title", text: localize(role) }),
    createElement("span", { className: "now__place", text: localize(place) }),
    createElement("span", { className: "now__period", text: localize(period) }),
  );
  elements.summary.textContent = localize(now.summary);
  elements.list.replaceChildren(
    ...now.projects.map(({ name, note }) =>
      createElement("li", { className: "now__item" }, [
        createElement("span", { className: "now__name", text: name }),
        ...(note ? [createElement("span", { className: "now__note", text: localize(note) })] : []),
      ]),
    ),
  );
}

/**
 * @param {{
 *   bio: HTMLElement,
 *   usage: HTMLElement, usageNote: HTMLElement, usageExtra: HTMLElement,
 *   mix: HTMLElement, mixNote: HTMLElement,
 *   now: { section: HTMLElement, updated: HTMLElement, role: HTMLElement, summary: HTMLElement, list: HTMLElement },
 *   principles: HTMLElement,
 *   experience: HTMLElement, experienceSection: HTMLElement,
 *   dialog: ReturnType<typeof import("./project-dialog.js").createProjectDialog>,
 * }} elements
 */
export function initAbout({
  bio,
  now,
  usage,
  usageNote,
  usageExtra,
  mix,
  mixNote,
  principles,
  experience,
  experienceSection,
  dialog,
}) {
  const total = projects.length;
  const rankedSkills = rankSkills();
  const uncoveredTools = findUncoveredTools();
  // The role with a `now` gets its own block; the rest stay in Experience.
  const currentRole = profile.experience.find((entry) => entry.now);
  const pastRoles = profile.experience.filter((entry) => !entry.now);
  now.section.hidden = !currentRole;
  experienceSection.hidden = pastRoles.length === 0;
  usageExtra.hidden = uncoveredTools.length === 0;

  const render = () => {
    bio.replaceChildren(...localize(profile.bio).map((paragraph) => createElement("p", { text: paragraph })));

    if (currentRole) renderNow(now, currentRole);

    renderRows(
      usage,
      rankedSkills.map((skill) => ({
        label: localize(skill.label),
        detail: describeSkillTools(skill),
        filled: skill.level,
        slots: SKILL_LEVEL_MAX,
        value: formatProjectCount(skill.projectCount),
      })),
    );
    usageNote.textContent = t("about.usageNote", { max: SKILL_LEVEL_MAX });
    usageExtra.textContent = t("about.alsoUsed", {
      list: new Intl.ListFormat(getLocale(), { style: "long", type: "conjunction" }).format(uncoveredTools),
    });

    const kinds = countBy(
      projects.flatMap((project) => [project.category, ...(project.secondaryCategories ?? [])].map(localize)),
    );
    renderRows(
      mix,
      kinds.map(({ label, count }) => ({
        label,
        filled: count,
        slots: total,
        value: t("about.countOf", { count, total }),
      })),
      { columns: 1 },
    );
    mixNote.textContent = t("about.mixNote", { total });

    principles.replaceChildren(...profile.principles.map(createStep));

    experience.replaceChildren(
      ...pastRoles.map(({ period, role, place, summary, work }) =>
        createElement("li", { className: "experience-item" }, [
          createElement("span", { className: "experience-item__period", text: localize(period) }),
          createElement("span", { className: "experience-item__role", text: localize(role) }),
          createElement("span", { className: "experience-item__place", text: localize(place) }),
          ...(summary || work ? [createRoleDetails(summary, work)] : []),
        ]),
      ),
    );
  };

  experience.addEventListener("click", (event) => {
    const button = event.target.closest("[data-open-case]");
    if (button) dialog.open(projects[Number(button.dataset.openCase)]);
  });

  render();
  onLanguageChange(render);
}
