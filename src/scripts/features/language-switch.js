/** EN/ID segmented control in the header. */
import { selectAll } from "../core/dom.js";
import { getLanguage, onLanguageChange, setLanguage } from "./i18n.js";

/** @param {HTMLElement} container */
export function initLanguageSwitch(container) {
  const options = selectAll("[data-lang-option]", container);

  const showActive = (language) => {
    container.dataset.active = language;
    options.forEach((option) => {
      option.setAttribute("aria-pressed", String(option.dataset.langOption === language));
    });
  };

  options.forEach((option) => {
    option.addEventListener("click", () => {
      const language = option.dataset.langOption;
      // Move the thumb right away; the copy swaps once the fade-out finishes.
      showActive(language);
      setLanguage(language);
    });
  });

  onLanguageChange(showActive);
  showActive(getLanguage());
}
