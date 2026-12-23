/**
 * Log entries: a running record of what you've been doing.
 * Order doesn't matter; entries are sorted by date (newest first).
 *
 *   date   "YYYY-MM-DD"
 *   kind   one of LOG_KINDS below
 *   title  { en, id }
 *   href   optional link
 */

/** Filter order in the UI. Labels live in src/i18n/*.js under `log.kinds`. */
export const LOG_KINDS = ["build", "write", "learn", "share"];

// Leave empty to hide the Log section and its menu link.
// Example:
//   { date: "2026-12-14", kind: "build", title: { en: "Shipped ...", id: "Merilis ..." }, href: "https://..." }
export const logEntries = [];
