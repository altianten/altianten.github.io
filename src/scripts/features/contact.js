/**
 * Contact section:
 * - a strip of the day in my city: one dot per hour, working hours filled,
 *   the current hour marked, plus a line saying whether I'm at my desk
 * - a letter: the message written as a sentence with blanks. Visitors fill in
 *   their name, pick what they need, add a few words, and send it through
 *   WhatsApp or email already filled in. Nothing is sent from the page
 *   itself; it only builds the links.
 * - copy-to-clipboard email and outbound links
 */
import { profile } from "../../content/profile.js";
import { createElement, select } from "../core/dom.js";
import { getLocale, localize, onLanguageChange, t } from "./i18n.js";

const COPIED_STATE_MS = 2200;
const STATUS_REFRESH_MS = 60_000;
const HOURS_IN_DAY = 24;
const TICK_HOURS = [0, 6, 12, 18];

/** Keys under `composer.needs` in src/i18n/*.js, in display order. */
const NEEDS = ["website", "dashboard", "ml", "llm", "data", "other"];

// Day strip -------------------------------------------------------------------------

const VISITOR_TIME_ZONE = Intl.DateTimeFormat().resolvedOptions().timeZone;

function formatTime(date, timeZone) {
  return new Intl.DateTimeFormat(getLocale(), {
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    timeZone,
  }).format(date);
}

function getHourIn(date, timeZone) {
  const hour = new Intl.DateTimeFormat("en-GB", { hour: "numeric", hourCycle: "h23", timeZone }).format(date);
  return Number(hour);
}

const padHour = (hour) => String(hour).padStart(2, "0");

/** Build the 24 dots and hour ticks once; `update` only moves classes and labels. */
function initDayStrip(root) {
  const label = select("[data-day-label]", root);
  const track = select("[data-day-track]", root);
  const status = select("[data-day-status]", root);
  const { start, end } = profile.workingHours;

  const dots = Array.from({ length: HOURS_IN_DAY }, (_, hour) => {
    const dot = createElement("span", { className: "day__hour" });
    dot.style.setProperty("--hour-index", String(hour));
    dot.style.gridColumn = String(hour + 1);
    dot.classList.toggle("is-work", hour >= start && hour < end);
    return dot;
  });

  const ticks = TICK_HOURS.map((hour) => {
    const tick = createElement("span", { className: "day__tick", text: padHour(hour) });
    tick.style.gridColumn = String(hour + 1);
    tick.classList.toggle("is-start", hour === 0);
    return tick;
  });

  const nowLabel = createElement("span", { className: "day__now" });
  track.replaceChildren(nowLabel, ...dots, ...ticks);

  const update = () => {
    const now = new Date();
    const hour = getHourIn(now, profile.timeZone);
    const isWorking = hour >= start && hour < end;
    const time = formatTime(now, profile.timeZone);

    dots.forEach((dot, index) => dot.classList.toggle("is-now", index === hour));
    nowLabel.textContent = time;
    nowLabel.style.gridColumn = String(hour + 1);
    nowLabel.classList.toggle("is-start", hour < 2);
    nowLabel.classList.toggle("is-end", hour > HOURS_IN_DAY - 3);

    label.textContent = t("contact.dayLabel", {
      city: profile.city,
      start: padHour(start),
      end: padHour(end),
      zone: profile.timeZoneLabel,
    });

    let text = t(isWorking ? "contact.statusWorking" : "contact.statusAway", {
      time: `${time} ${profile.timeZoneLabel}`,
      city: profile.city,
    });
    const visitorTime = formatTime(now, VISITOR_TIME_ZONE);
    if (visitorTime !== time) text += ` ${t("contact.visitorTime", { time: visitorTime })}`;
    status.textContent = text;

    root.classList.toggle("is-working", isWorking);
  };

  update();
  window.setInterval(update, STATUS_REFRESH_MS);
  onLanguageChange(update);
}

// Links -----------------------------------------------------------------------------

/** Outbound links, then the CV for the current language (when profile.cv is set). */
function renderLinks(container) {
  const links = profile.links.map(({ label, href }) =>
    createElement("a", {
      className: "text-link",
      text: label,
      attributes: { href, target: "_blank", rel: "noopener noreferrer" },
    }),
  );

  if (profile.cv) {
    const path = localize(profile.cv);
    links.push(
      createElement("a", {
        className: "text-link",
        text: t("contact.cv"),
        attributes: { href: `${import.meta.env.BASE_URL}${path}`, download: path.split("/").pop() },
      }),
    );
  }

  container.replaceChildren(...links.map((link) => createElement("li", {}, [link])));
}

function initCopyEmail(button, status) {
  let resetTimer = 0;

  const syncLabel = () => button.setAttribute("aria-label", `${t("contact.copy")}: ${profile.email}`);

  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(profile.email);
    } catch {
      // Clipboard can be unavailable (insecure context, permissions): open the mail app instead.
      window.location.href = `mailto:${profile.email}`;
      return;
    }

    button.classList.add("is-copied");
    status.textContent = t("contact.copiedAnnouncement");
    window.clearTimeout(resetTimer);
    resetTimer = window.setTimeout(() => {
      button.classList.remove("is-copied");
      status.textContent = "";
    }, COPIED_STATE_MS);
  });

  syncLabel();
  onLanguageChange(syncLabel);
}

// Composer ----------------------------------------------------------------------------

function renderNeedChips(container, selected) {
  container.replaceChildren(
    ...NEEDS.map((key) => {
      const input = createElement("input", {
        className: "chip__input",
        attributes: { type: "checkbox", name: "needs", value: key, id: `composer-need-${key}` },
      });
      input.checked = selected.has(key);
      return createElement("label", { className: "chip", attributes: { for: `composer-need-${key}` } }, [
        input,
        createElement("span", { className: "chip__text", text: t(`composer.needs.${key}`) }),
      ]);
    }),
  );
}

/** Build the message text from the form, in the current language. */
function composeMessage({ name, needs, details }) {
  const lines = [name ? t("composer.message.greetingNamed", { name }) : t("composer.message.greeting")];

  if (needs.length) {
    const labels = needs.map((key) => t(`composer.needsInMessage.${key}`));
    const list = new Intl.ListFormat(getLocale(), { style: "long", type: "conjunction" }).format(labels);
    lines.push(t("composer.message.needs", { list }));
  }

  lines.push(details || t("composer.message.fallback"));
  return lines.join("\n\n");
}

function initComposer(form) {
  const needsContainer = select("[data-composer-needs]", form);
  const whatsappLink = select("[data-composer-whatsapp]", form);
  const emailLink = select("[data-composer-email]", form);
  const nameInput = form.elements.namedItem("name");
  const detailsInput = form.elements.namedItem("details");
  const selected = new Set();

  if (!profile.whatsapp) whatsappLink.hidden = true;

  const update = () => {
    const message = composeMessage({
      name: nameInput.value.trim(),
      needs: NEEDS.filter((key) => selected.has(key)),
      details: detailsInput.value.trim(),
    });

    whatsappLink.href = `https://wa.me/${profile.whatsapp}?text=${encodeURIComponent(message)}`;
    emailLink.href = `mailto:${profile.email}?subject=${encodeURIComponent(t("composer.emailSubject"))}&body=${encodeURIComponent(message)}`;
  };

  needsContainer.addEventListener("change", (event) => {
    const input = event.target;
    if (input.name !== "needs") return;
    if (input.checked) selected.add(input.value);
    else selected.delete(input.value);
    update();
  });

  form.addEventListener("input", update);
  form.addEventListener("submit", (event) => event.preventDefault());

  const render = () => {
    renderNeedChips(needsContainer, selected);
    update();
  };

  render();
  onLanguageChange(render);
}

/**
 * @param {{
 *   day: HTMLElement, button: HTMLButtonElement, copyStatus: HTMLElement,
 *   links: HTMLElement, composer: HTMLFormElement,
 * }} elements
 */
export function initContact({ day, button, copyStatus, links, composer }) {
  initDayStrip(day);
  renderLinks(links);
  onLanguageChange(() => renderLinks(links));
  initCopyEmail(button, copyStatus);
  initComposer(composer);
}
