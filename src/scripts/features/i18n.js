/**
 * Language state and translation helpers.
 *
 * - t(key) reads interface copy from src/i18n/*.js
 * - localize(value) picks the current language from content fields shaped { en, id }
 * - [data-i18n="key"] sets textContent, [data-i18n-attr="attr:key; attr:key"] sets attributes
 */
import { DEFAULT_LANGUAGE, DICTIONARIES, LOCALES, SUPPORTED_LANGUAGES } from "../../i18n/index.js";
import { selectAll } from "../core/dom.js";
import { prefersReducedMotion, waitForTransition } from "../core/motion.js";
import { STORAGE_KEYS, writeStorage } from "../core/storage.js";

const listeners = new Set();

let currentLanguage = SUPPORTED_LANGUAGES.includes(document.documentElement.lang)
  ? document.documentElement.lang
  : DEFAULT_LANGUAGE;

export const getLanguage = () => currentLanguage;

export const getLocale = () => LOCALES[currentLanguage];

function lookup(dictionary, key) {
  return key.split(".").reduce((node, part) => (node == null ? undefined : node[part]), dictionary);
}

/**
 * @param {string} key  Dot path, e.g. "work.title"
 * @param {Record<string, string | number>} [values]  Fills `{placeholder}` tokens.
 */
export function t(key, values = {}) {
  const template =
    lookup(DICTIONARIES[currentLanguage], key) ?? lookup(DICTIONARIES[DEFAULT_LANGUAGE], key) ?? key;

  return String(template).replace(/\{(\w+)\}/g, (match, name) =>
    name in values ? String(values[name]) : match,
  );
}

/** Return the current-language variant of a { en, id } field; plain values pass through. */
export function localize(value) {
  const isTranslated =
    value !== null && typeof value === "object" && !Array.isArray(value) && DEFAULT_LANGUAGE in value;

  return isTranslated ? (value[currentLanguage] ?? value[DEFAULT_LANGUAGE]) : value;
}

export function applyTranslations(scope = document) {
  selectAll("[data-i18n]", scope).forEach((element) => {
    element.textContent = t(element.dataset.i18n);
  });

  selectAll("[data-i18n-attr]", scope).forEach((element) => {
    element.dataset.i18nAttr.split(";").forEach((pair) => {
      const [attribute, key] = pair.split(":").map((part) => part.trim());
      if (attribute && key) element.setAttribute(attribute, t(key));
    });
  });
}

/** Subscribe to language changes. Returns an unsubscribe function. */
export function onLanguageChange(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

let isSwitching = false;

/**
 * Switch language: fade content out, swap every string, fade back in.
 * The fade uses opacity only, so it stays on the compositor.
 */
export async function setLanguage(language) {
  if (!SUPPORTED_LANGUAGES.includes(language) || language === currentLanguage || isSwitching) return;

  const root = document.documentElement;
  // Any element that fades during the swap (see base.css) can time it.
  const fadeTarget = document.querySelector(".hero__copy");
  const shouldAnimate = fadeTarget && !prefersReducedMotion();

  isSwitching = true;

  if (shouldAnimate) {
    root.classList.add("is-switching-language");
    await waitForTransition(fadeTarget, "opacity", 260);
  }

  currentLanguage = language;
  root.lang = language;
  writeStorage(STORAGE_KEYS.language, language);

  applyTranslations();
  listeners.forEach((listener) => listener(language));

  root.classList.remove("is-switching-language");
  isSwitching = false;
}
