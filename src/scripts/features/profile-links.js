/**
 * Outbound links from profile.links, then the CV for the current language
 * (when profile.cv is set). Used by the Contact column and the footer.
 */
import { profile } from "../../content/profile.js";
import { createElement } from "../core/dom.js";
import { localize, t } from "./i18n.js";

/** @returns {HTMLAnchorElement[]} */
export function createProfileLinks() {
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

  return links;
}

/** Replace a list's items with the profile links, one per <li>. */
export function renderProfileLinks(list) {
  list.replaceChildren(...createProfileLinks().map((link) => createElement("li", {}, [link])));
}
