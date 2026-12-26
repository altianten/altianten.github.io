/**
 * Builds the files the site links to but can't render itself:
 *   public/og-image.png          link preview for WhatsApp, LinkedIn, X…
 *   public/<profile.cv.en>       CV in English   (e.g. public/cv/muhammad-septian-nugroho-cv-en.pdf)
 *   public/<profile.cv.id>       CV in Indonesian
 *
 * Run `npm run assets` after changing profile.js, projects.js or skills.js.
 * Uses the Chrome or Edge already installed (no extra dependency); set
 * BROWSER_PATH to point at another Chromium-based browser.
 */
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { profile } from "../src/content/profile.js";
import { renderCv } from "./cv.mjs";
import { OG_SIZE, renderOgImage } from "./og-image.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const PUBLIC_DIR = join(ROOT, "public");
const CV_LANGUAGES = ["en", "id"];

const BROWSER_CANDIDATES = [
  process.env.BROWSER_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
];

function findBrowser() {
  const browser = BROWSER_CANDIDATES.find((path) => path && existsSync(path));
  if (!browser) throw new Error("No Chrome or Edge found. Set BROWSER_PATH to a Chromium-based browser.");
  return browser;
}

/** VITE_SITE_URL from .env, so the CV can print the site's address once it has one. */
function readSiteUrl() {
  const envFile = join(ROOT, ".env");
  if (!existsSync(envFile)) return "";
  const match = readFileSync(envFile, "utf8").match(/^VITE_SITE_URL=(.*)$/m);
  return (match?.[1] ?? "").trim().replace(/\/$/, "");
}

function runBrowser(browser, workDir, args, pageFile) {
  execFileSync(
    browser,
    [
      "--headless=new",
      "--disable-gpu",
      "--hide-scrollbars",
      "--no-first-run",
      `--user-data-dir=${join(workDir, "profile")}`,
      "--virtual-time-budget=4000",
      ...args,
      pathToFileURL(pageFile).href,
    ],
    { stdio: "ignore" },
  );
}

function main() {
  const browser = findBrowser();
  const workDir = mkdtempSync(join(tmpdir(), "porto-assets-"));
  const siteUrl = readSiteUrl();

  try {
    const ogPage = join(workDir, "og-image.html");
    const ogOut = join(PUBLIC_DIR, "og-image.png");
    writeFileSync(ogPage, renderOgImage());
    runBrowser(
      browser,
      workDir,
      [`--window-size=${OG_SIZE.width},${OG_SIZE.height}`, "--force-device-scale-factor=1", `--screenshot=${ogOut}`],
      ogPage,
    );
    console.log(`✓ ${ogOut}`);

    for (const lang of profile.cv ? CV_LANGUAGES : []) {
      const cvPage = join(workDir, `cv-${lang}.html`);
      const cvOut = join(PUBLIC_DIR, profile.cv[lang]);
      mkdirSync(dirname(cvOut), { recursive: true });
      writeFileSync(cvPage, renderCv(lang, { siteUrl }));
      runBrowser(browser, workDir, ["--no-pdf-header-footer", `--print-to-pdf=${cvOut}`], cvPage);
      console.log(`✓ ${cvOut}`);
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main();
