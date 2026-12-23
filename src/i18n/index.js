import { en } from "./en.js";
import { id } from "./id.js";

export const DICTIONARIES = { en, id };

export const SUPPORTED_LANGUAGES = Object.keys(DICTIONARIES);

export const DEFAULT_LANGUAGE = "en";

/** BCP 47 locale used by Intl formatters for each language. */
export const LOCALES = {
  en: "en-GB",
  id: "id-ID",
};
