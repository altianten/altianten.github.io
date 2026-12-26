/**
 * Helpers shared by the asset templates (link-preview image, CV).
 * These pages are rendered by a headless browser from file://, so fonts are
 * inlined as data URLs: browsers refuse file:// font requests.
 */
import { readFileSync } from "node:fs";

/** Colours mirror src/styles/tokens.css. */
export const COLORS = {
  inkBlue950: "#111a2b",
  inkBlue900: "#162236",
  inkBlue800: "#24324a",
  inkBlue700: "#34466a",
  inkBlue300: "#9aa8bd",
  inkBlue200: "#d6dee9",
  inkBlue100: "#eef2f6",
  inkTextSoft: "#4e5a6e",
  paper0: "#ffffff",
  paper200: "#e6eaf0",
  paper300: "#d5dbe4",
  paper400: "#a9b3c3",
  mint300: "#8fd3c0",
  teal700: "#1c7362",
};

const fontDataUrl = (file) =>
  `data:font/woff2;base64,${readFileSync(new URL(`../src/assets/fonts/${file}`, import.meta.url)).toString("base64")}`;

export const FONT_FACES = `
  @font-face {
    font-family: "Funnel Display";
    src: url("${fontDataUrl("funnel-display.woff2")}") format("woff2");
    font-weight: 300 800;
  }
  @font-face {
    font-family: "Funnel Sans";
    src: url("${fontDataUrl("funnel-sans.woff2")}") format("woff2");
    font-weight: 300 800;
  }
`;

/** Pick the right language from a { en, id } field; plain values pass through. */
export function localize(value, lang) {
  const isTranslated = value !== null && typeof value === "object" && !Array.isArray(value) && "en" in value;
  return isTranslated ? (value[lang] ?? value.en) : value;
}

/** Escape text for HTML. Everything from the content files goes through this. */
export function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/** "62895640916600" → "+62 895-6409-16600". */
export function formatPhone(digits) {
  const country = digits.slice(0, 2);
  const rest = digits.slice(2);
  return `+${country} ${rest.slice(0, 3)}-${rest.slice(3, 7)}-${rest.slice(7)}`;
}

/** Host without protocol, for printing a URL (https://github.com/x → github.com/x). */
export const displayUrl = (href) => href.replace(/^https?:\/\/(www\.)?/, "").replace(/\/$/, "");
