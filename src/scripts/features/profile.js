/**
 * Fills every [data-profile="field"] element and the page metadata from
 * src/content/profile.js, and keeps them in sync with the language.
 */
import { profile } from "../../content/profile.js";
import { select, selectAll } from "../core/dom.js";
import { localize, onLanguageChange, t } from "./i18n.js";

export function getInitials(name) {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join("");
}

function getProfileField(field) {
  if (field === "initials") return profile.initials || getInitials(profile.name);
  return localize(profile[field]) ?? "";
}

/** Email gets a line-break opportunity after "@" so it never splits mid-word. */
function renderEmail(element) {
  const [user, domain] = profile.email.split("@");
  if (!domain) {
    element.textContent = profile.email;
    return;
  }
  element.replaceChildren(`${user}@`, document.createElement("wbr"), domain);
}

function renderProfile() {
  selectAll("[data-profile]").forEach((element) => {
    if (element.dataset.profile === "email") renderEmail(element);
    else element.textContent = getProfileField(element.dataset.profile);
  });

  const values = { name: profile.name, year: new Date().getFullYear() };
  document.title = t("meta.title", values);
  select('meta[name="description"]')?.setAttribute("content", t("meta.description", values));

  const credit = select("[data-footer-credit]");
  if (credit) credit.textContent = t("footer.credit", values);
}

export function initProfile() {
  renderProfile();
  onLanguageChange(renderProfile);
}
