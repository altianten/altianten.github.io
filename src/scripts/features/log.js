/** Log: filterable list of recent activity. */
import { LOG_KINDS, logEntries } from "../../content/log.js";
import { createElement, select } from "../core/dom.js";
import { prefersReducedMotion } from "../core/motion.js";
import { getLocale, localize, onLanguageChange, t } from "./i18n.js";

const ALL_KINDS = "all";
const ENTER_STAGGER_MS = 35;

const sortedEntries = [...logEntries].sort((a, b) => b.date.localeCompare(a.date));

function formatDate(isoDate) {
  // Parse as UTC and format in UTC so the day never shifts with the visitor's time zone.
  return new Intl.DateTimeFormat(getLocale(), {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(`${isoDate}T00:00:00Z`));
}

function createLogItem(entry) {
  const title = localize(entry.title);
  const titleContent = entry.href
    ? createElement("a", { text: title, attributes: { href: entry.href, target: "_blank", rel: "noopener noreferrer" } })
    : title;

  return createElement("li", { className: "log-item", attributes: { "data-kind": entry.kind } }, [
    createElement("time", { className: "log-item__date", text: formatDate(entry.date), attributes: { datetime: entry.date } }),
    createElement("span", { className: "log-item__kind", text: t(`log.kinds.${entry.kind}`) }),
    createElement("p", { className: "log-item__title" }, [titleContent]),
  ]);
}

function countByKind(kind) {
  return kind === ALL_KINDS ? sortedEntries.length : sortedEntries.filter((entry) => entry.kind === kind).length;
}

/**
 * @param {{
 *   section: HTMLElement,
 *   navItems: HTMLElement[],
 *   list: HTMLElement,
 *   filters: HTMLElement,
 *   emptyMessage: HTMLElement,
 * }} elements
 */
export function initLog({ section, navItems, list, filters, emptyMessage }) {
  // Nothing logged yet: hide the section and its links (header and footer) entirely.
  if (sortedEntries.length === 0) {
    section.hidden = true;
    navItems.forEach((item) => (item.hidden = true));
    return { refreshLayout: () => {} };
  }

  const indicator = select(".log-filters__indicator", filters);
  let activeKind = ALL_KINDS;

  /** Slide the accent bar under the active filter. Reads layout only on change. */
  const moveIndicator = () => {
    const active = select('[aria-pressed="true"]', filters);
    if (!active) return;
    filters.style.setProperty("--indicator-x", `${active.offsetLeft}px`);
    filters.style.setProperty("--indicator-width", String(active.offsetWidth));
    filters.style.setProperty("--indicator-y", `${active.offsetTop + active.offsetHeight}px`);
  };

  const renderFilters = () => {
    const kinds = [ALL_KINDS, ...LOG_KINDS.filter((kind) => countByKind(kind) > 0)];

    const buttons = kinds.map((kind) =>
      createElement(
        "button",
        {
          className: "log-filters__option",
          attributes: { type: "button", "data-kind": kind, "aria-pressed": String(kind === activeKind) },
        },
        [
          kind === ALL_KINDS ? t("log.all") : t(`log.kinds.${kind}`),
          createElement("span", { className: "log-filters__count", text: String(countByKind(kind)) }),
        ],
      ),
    );

    filters.replaceChildren(indicator, ...buttons);
    moveIndicator();
  };

  const applyFilter = ({ animate }) => {
    const items = [...list.children];
    let shownCount = 0;

    items.forEach((item) => {
      const isMatch = activeKind === ALL_KINDS || item.dataset.kind === activeKind;
      item.hidden = !isMatch;
      if (!isMatch) return;

      if (animate && !prefersReducedMotion()) {
        item.animate(
          [
            { opacity: 0, transform: "translateY(0.5rem)" },
            { opacity: 1, transform: "translateY(0)" },
          ],
          {
            duration: 420,
            delay: shownCount * ENTER_STAGGER_MS,
            easing: "cubic-bezier(0.22, 1, 0.36, 1)",
            fill: "backwards",
          },
        );
      }
      shownCount += 1;
    });

    emptyMessage.hidden = shownCount > 0;
  };

  const renderEntries = () => {
    list.replaceChildren(...sortedEntries.map(createLogItem));
    applyFilter({ animate: false });
  };

  filters.addEventListener("click", (event) => {
    const option = event.target.closest(".log-filters__option");
    if (!option || option.dataset.kind === activeKind) return;

    activeKind = option.dataset.kind;
    filters.querySelectorAll(".log-filters__option").forEach((button) => {
      button.setAttribute("aria-pressed", String(button === option));
    });
    moveIndicator();
    applyFilter({ animate: true });
  });

  renderFilters();
  renderEntries();

  onLanguageChange(() => {
    renderFilters();
    renderEntries();
  });

  new ResizeObserver(moveIndicator).observe(filters);

  return { refreshLayout: moveIndicator };
}
