# web-porto

Altian's personal portfolio, live at **https://altianten.github.io**. It's bilingual (EN/ID), has dark and light modes and a WebGL hero animation, and uses no framework. It's plain HTML, CSS and modular JavaScript, with Vite for the dev server and the build.

## Getting started

Requires Node.js 18 or newer.

```bash
npm install
npm run dev       # dev server at http://localhost:5173
npm run build     # production build in dist/
npm run preview   # serve the production build locally
npm run assets    # regenerate the link preview image and the CV PDFs from src/content/
```

`dist/` is a static site and can go on any static host (GitHub Pages, Netlify, Vercel, Cloudflare Pages, …).

## Editing content

Everything the site says lives in `src/content/`. Adding work doesn't need any HTML or CSS changes.

| File | Contents |
| --- | --- |
| `src/content/profile.js` | Name, role, city, time zone and working hours, email, WhatsApp number, links, CV paths, hero ending, bio, principles, experience |
| `src/content/projects.js` | Projects and their case studies. Copy an entry to add a new one |
| `src/content/skills.js` | Skills shown in the About chart, each with a proficiency level (1–5) |
| `src/content/log.js` | Activity log, sorted newest first |

Fields shaped like `{ en: "...", id: "..." }` are bilingual; plain strings show the same in both languages.

**About charts.** "Tools I know best" reads `skills.js`. The number of filled dots is the `level` you set, and the "N projects" count is worked out from each project's `stack`. Related tools are grouped into one skill through `uses` (Scikit-learn and XGBoost become Machine learning, for example), and their names show in small type under the label. Any tool in a `stack` that no skill covers appears in the "Also used" line. "Kinds of projects" counts each project's `category` plus its optional `secondaryCategories`.

**Contact.** The message is written as a letter with blanks (name, need, story) and opens as a pre-filled WhatsApp (`wa.me`) or email link, with no server involved. The "what do you need" options are `NEEDS` in `src/scripts/features/contact.js`; their text lives under `composer` in `src/i18n/*.js`. The 24-hour strip and the "working hours" status use `timeZone` and `workingHours` from `profile.js`.

**Project images.** Put a screenshot in `public/work/` and set `image: "work/file-name.webp"` on the project (no leading slash). Aim for roughly 16:10 and at least 1600 px wide so it stays sharp on HiDPI screens. Projects without a screenshot get a generated SVG cover that follows the theme.

**Sections that hide themselves.** The Log section and its nav item disappear while `logEntries` in `log.js` is empty, and Experience does the same while `experience` in `profile.js` is empty.

**Interface text.** Button labels, section titles and other small copy are in `src/i18n/en.js` and `src/i18n/id.js`. Both files must have the same keys.

## CV and link previews

`npm run assets` renders three files from `src/content/` (profile, projects, skills) using the Chrome or Edge already installed on the machine:

- `public/cv/altian-cv-en.pdf` and `public/cv/altian-cv-id.pdf`: a one-column A4 CV. Empty sections, such as Experience, are left out. The paths are set by `cv` in `profile.js`, and the "Download CV" link in Contact follows the active language.
- `public/og-image.png`: the 1200 × 630 image shown when the site is shared on WhatsApp, LinkedIn or X.

Run it again whenever the profile, projects or skills change. If the browser isn't found automatically, set `BROWSER_PATH`.

The title, description and preview tags are written statically in `index.html`, because chat apps and social networks don't run JavaScript. `VITE_SITE_URL` in `.env` holds the site's address; it makes the preview image URL absolute and is printed on the CV. If the address changes (a custom domain, say), update it and run `npm run assets` again.

## Deployment

Every push to `main` runs `.github/workflows/deploy.yml`: GitHub Actions runs `npm ci` and `npm run build`, then publishes `dist/` to GitHub Pages. It takes a minute or two; progress shows in the repository's **Actions** tab.

So the routine is: edit, check with `npm run dev`, run `npm run assets` if the profile, projects or skills changed, then commit and push.

One-time setup: **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Hero animation

The hero tells the story of the work: thousands of scattered data points arrange themselves into a table, a dashboard, a model, and finally an ending shape. It's drawn live with WebGL 2, so it stays sharp at any resolution, follows the display's refresh rate (60/90/120 Hz) and reacts to the pointer. Devices without WebGL 2 (rare) get a still image of the ending instead.

**The ending** is set by `heroEnding` in `src/content/profile.js`:

- `web`: a live website whose hero shows a rising trend, the web result and the data result in one picture. This is the current choice.
- `app`: a finished app window (menu, KPI cards, charts).
- `logo`: the nine-dot mark from the header.
- `growth`: a rising curve with an accent-coloured tip.
- `name`: the name, written in particles.

While `npm run dev` is running, add `?ending=web` (or `app`, `logo`, `growth`, `name`) to the URL to try one without editing the file.

**Changing the animation.**

- `hero-field/formations.js`: the shape of each stage (raw data, table, chart, network, and the endings)
- `hero-field/timeline.js`: order and duration of the stages
- `hero-field/shaders.js`: particle motion on the GPU
- Particle colours are in `tokens.css`: `--color-field-ink` and `--color-field-accent`

## Structure

```
index.html                  markup + a tiny anti-flash script (theme & language before first paint)
src/
  content/                  site data (what you'll edit most)
  i18n/                     EN & ID interface text
  styles/
    tokens.css              colours, fonts, spacing, motion durations
    base.css                reset, document defaults, utilities
    components/             one file per part of the page
    main.css                entry that imports everything
  scripts/
    core/                   small helpers: DOM, storage, motion, random
    features/               one module per feature (theme, i18n, showcase, ...)
      hero-field/           the hero animation (WebGL)
    main.js                 entry, wires features to their elements
  assets/                   fonts (Funnel Display & Funnel Sans, OFL) & favicon
public/
  work/                     project screenshots
  cv/, og-image.png         generated by `npm run assets`
tools/                      scripts behind `npm run assets`
```

## Conventions

- **CSS:** BEM class names (`.block__element`, `.block--modifier`) and `is-*` for state (`.is-active`, `.is-scrolled`). Components only use the semantic `--color-*` tokens, never raw hex, so theming lives entirely in `tokens.css`.
- **JS:** `camelCase` for functions and variables, `UPPER_SNAKE_CASE` for constants. Features start with `initX()` or `createX()`, which return a small API.
- **DOM hooks:** scripts find elements through `data-*` attributes, never classes, so classes can change for styling without breaking behaviour.
- Formatting follows Prettier (`.prettierrc.json`) and EditorConfig.

## Colour

The site opens in dark mode; a visitor's choice is remembered in the browser.

| Token | Dark | Light |
| --- | --- | --- |
| Background | `#111a2b` ink blue | `#f2f4f7` paper |
| Band (Work & Contact) | `#162236` | `#e6eaf0` |
| Text | `#eef2f6` | `#111a2b` |
| Secondary text | `#9aa8bd` (7.2:1) | `#4e5a6e` (6.3:1) |
| Accent | `#8fd3c0` mint | `#1c7362` deep teal |

There's a single accent: mint in dark mode, and a deep teal of the same hue in light mode so it keeps its contrast on a light background. It marks primary buttons, category labels, highlights in the animation and details in Contact. Every text pairing passes WCAG AA.

## Motion & performance

- The hero runs on the GPU. Each frame the CPU sends only a few numbers to the shader, so the cost stays low however many points there are. The point count scales with the screen: about 16,000 on desktop, 6,000 on phones.
- The animation pauses when the hero is off screen or the tab is hidden, to save battery.
- Every other animation only changes `transform` and `opacity` (plus `clip-path` for the theme transition). These run on the compositor, so they stay smooth at 60, 90 or 120 Hz.
- Scrolling away from the hero fades it with a CSS scroll-driven animation, no JavaScript.
- In Work, the project image stays pinned on the left and changes with the project you're reading on the right.
- Switching themes uses the View Transitions API: the new theme grows out from the theme button.
- Visitors with *reduce motion* turned on see the hero as a still image of the ending, with no movement.
