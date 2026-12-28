/**
 * Contact section:
 * - a strip of the day in my city: one dot per hour, working hours filled,
 *   the current hour marked, plus a line saying whether I'm at my desk
 * - a letter: the message written as a sentence with blanks. Visitors fill in
 *   their name, pick what they need and add a few words. When VITE_API_URL is
 *   set, the letter is posted to the contact API (server/) and lands on my
 *   phone; WhatsApp and email stay available as links. Without it, the page
 *   only builds WhatsApp and email links with the message filled in.
 * - copy-to-clipboard email and outbound links
 */
import { profile } from "../../content/profile.js";
import { API_URL } from "../core/config.js";
import { createElement, select, selectAll } from "../core/dom.js";
import { getLanguage, getLocale, onLanguageChange, t } from "./i18n.js";
import { renderProfileLinks } from "./profile-links.js";

const API_TIMEOUT_MS = 70_000;
const SLOW_SEND_MS = 3500;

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

// Copy email -------------------------------------------------------------------------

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

/**
 * Fill a translated sentence whose `{placeholders}` stand for nodes (links), not text.
 * @param {string} template
 * @param {Record<string, Node>} nodes
 */
function fillWithNodes(template, nodes) {
  return template.split(/\{(\w+)\}/).map((part, index) => (index % 2 ? nodes[part] ?? part : part));
}

/** Same rule as the API (server/app/schemas.py): an email address, or a phone number with 8–15 digits. */
function isReachable(value) {
  if (/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(value)) return true;
  const digits = value.replace(/\D/g, "").length;
  return /^\+?[\d\s().-]{8,20}$/.test(value) && digits >= 8 && digits <= 15;
}

/**
 * Talks to the contact API in server/. Render's free plan sleeps when idle, so the
 * first request after a quiet spell can take half a minute: `wake` pings it early.
 */
function createMessageApi(baseUrl) {
  let woken = false;

  return {
    wake() {
      if (woken) return;
      woken = true;
      fetch(`${baseUrl}/health`, { mode: "cors" }).catch(() => {
        woken = false;
      });
    },

    /** @returns {Promise<"sent" | "rate_limited" | "failed">} */
    async send(payload) {
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), API_TIMEOUT_MS);
      try {
        const response = await fetch(`${baseUrl}/messages`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });
        if (response.ok) return "sent";
        return response.status === 429 ? "rate_limited" : "failed";
      } catch {
        return "failed";
      } finally {
        window.clearTimeout(timer);
      }
    },
  };
}

function initComposer(form) {
  const needsContainer = select("[data-composer-needs]", form);
  const whatsappLink = select("[data-composer-whatsapp]", form);
  const emailLink = select("[data-composer-email]", form);
  const hint = select("[data-composer-hint]", form);
  const status = select("[data-composer-status]", form);
  const submitButton = select("[data-composer-submit]", form);
  const submitLabel = select("[data-composer-submit-label]", form);
  const sent = select("[data-composer-sent]", form);
  const nameInput = form.elements.namedItem("name");
  const detailsInput = form.elements.namedItem("details");
  const replyInput = form.elements.namedItem("reply_to");
  const trapInput = form.elements.namedItem("website");
  const selected = new Set();

  const api = API_URL ? createMessageApi(API_URL) : null;
  let message = "";
  let lastSent = null;
  let errorKey = "";

  // With the API, the form sends itself; WhatsApp and email move into the hint as plain links.
  selectAll("[data-composer-api-only]", form).forEach((element) => (element.hidden = !api));
  selectAll("[data-composer-link-only]", form).forEach((element) => (element.hidden = Boolean(api)));
  if (!profile.whatsapp) whatsappLink.hidden = true;

  const whatsappHref = () => `https://wa.me/${profile.whatsapp}?text=${encodeURIComponent(message)}`;
  const emailHref = () =>
    `mailto:${profile.email}?subject=${encodeURIComponent(t("composer.emailSubject"))}&body=${encodeURIComponent(message)}`;

  const renderHint = () => {
    if (!api) {
      hint.textContent = t("composer.hint");
      return;
    }
    const link = (channel, href, external) =>
      createElement("a", {
        className: "text-link",
        text: t(`composer.${channel}Link`),
        attributes: {
          href,
          "data-composer-alt": channel,
          ...(external && { target: "_blank", rel: "noopener noreferrer" }),
        },
      });
    const links = { email: link("email", emailHref(), false) };
    if (profile.whatsapp) links.whatsapp = link("whatsapp", whatsappHref(), true);
    hint.replaceChildren(...fillWithNodes(t(profile.whatsapp ? "composer.hintApi" : "composer.hintApiEmail"), links));
  };

  const update = () => {
    message = composeMessage({
      name: nameInput.value.trim(),
      needs: NEEDS.filter((key) => selected.has(key)),
      details: detailsInput.value.trim(),
    });
    whatsappLink.href = whatsappHref();
    emailLink.href = emailHref();
    selectAll("[data-composer-alt]", form).forEach((link) => {
      link.href = link.dataset.composerAlt === "email" ? emailHref() : whatsappHref();
    });
  };

  const showError = (key, field) => {
    errorKey = key;
    status.textContent = key ? t(`composer.errors.${key}`) : "";
    form.classList.toggle("has-error", Boolean(key));
    replyInput.toggleAttribute("aria-invalid", field === replyInput);
    if (field) field.focus();
  };

  const renderSent = () => {
    if (!lastSent) return;
    select("[data-composer-sent-title]", sent).textContent = t("composer.sentTitle");
    select("[data-composer-sent-text]", sent).textContent = t(lastSent.name ? "composer.sentTextNamed" : "composer.sentText", {
      name: lastSent.name,
      reply: lastSent.reply_to,
    });
  };

  const setSending = (isSending) => {
    form.classList.toggle("is-sending", isSending);
    submitButton.disabled = isSending;
    submitButton.setAttribute("aria-busy", String(isSending));
    submitLabel.textContent = t(isSending ? "composer.sending" : "composer.send");
  };

  const submit = async () => {
    const payload = {
      name: nameInput.value.trim(),
      reply_to: replyInput.value.trim(),
      needs: NEEDS.filter((key) => selected.has(key)),
      details: detailsInput.value.trim(),
      lang: getLanguage(),
      website: trapInput.value,
    };

    if (!payload.needs.length && !payload.details) return showError("empty", detailsInput);
    if (!payload.reply_to) return showError("reply", replyInput);
    if (!isReachable(payload.reply_to)) return showError("replyInvalid", replyInput);

    showError("");
    setSending(true);
    const slowTimer = window.setTimeout(() => (status.textContent = t("composer.waking")), SLOW_SEND_MS);
    const result = await api.send(payload);
    window.clearTimeout(slowTimer);
    setSending(false);

    if (result !== "sent") return showError(result === "rate_limited" ? "rateLimited" : "failed");

    status.textContent = "";
    lastSent = payload;
    renderSent();
    form.classList.add("is-sent");
    sent.hidden = false;
    sent.focus();
  };

  needsContainer.addEventListener("change", (event) => {
    const input = event.target;
    if (input.name !== "needs") return;
    if (input.checked) selected.add(input.value);
    else selected.delete(input.value);
    update();
  });

  form.addEventListener("input", () => {
    update();
    if (errorKey) showError("");
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (api && !form.classList.contains("is-sending")) submit();
  });

  if (api) {
    // Wake the server once the visitor starts writing, or when the section comes close.
    form.addEventListener("focusin", api.wake, { once: true });
    new IntersectionObserver((entries, observer) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      api.wake();
      observer.disconnect();
    }, { rootMargin: "600px 0px" }).observe(form);
  }

  select("[data-composer-reset]", form).addEventListener("click", () => {
    form.reset();
    selected.clear();
    lastSent = null;
    sent.hidden = true;
    form.classList.remove("is-sent");
    render();
    nameInput.focus();
  });

  const render = () => {
    renderNeedChips(needsContainer, selected);
    update();
    renderHint();
    renderSent();
    if (!form.classList.contains("is-sending")) submitLabel.textContent = t("composer.send");
    if (errorKey) status.textContent = t(`composer.errors.${errorKey}`);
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
  renderProfileLinks(links);
  onLanguageChange(() => renderProfileLinks(links));
  initCopyEmail(button, copyStatus);
  initComposer(composer);
}
