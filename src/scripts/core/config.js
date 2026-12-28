/**
 * Build-time settings from .env (see the comments there).
 */

/** Contact API base URL (server/), without a trailing slash. Empty means the API isn't deployed. */
export const API_URL = (import.meta.env.VITE_API_URL ?? "").trim().replace(/\/+$/, "");
