/**
 * Footer: links elsewhere (shared with Contact) and a colophon that mentions
 * the Python API only once it's actually deployed (VITE_API_URL is set).
 */
import { API_URL } from "../core/config.js";
import { select } from "../core/dom.js";
import { onLanguageChange, t } from "./i18n.js";
import { renderProfileLinks } from "./profile-links.js";

/** @param {HTMLElement} footer */
export function initFooter(footer) {
  const links = select("[data-footer-links]", footer);
  const colophon = select("[data-footer-colophon]", footer);

  const render = () => {
    renderProfileLinks(links);
    colophon.textContent = t(API_URL ? "footer.colophonApi" : "footer.colophon");
  };

  render();
  onLanguageChange(render);
}
