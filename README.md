# altianten.github.io

My portfolio site. Plain HTML/CSS/JS (ES modules), Vite for dev and build, no framework. The contact form posts to a small Python API in `server/`.

Live: https://altianten.github.io

## Setup

Node 18+.

```sh
npm install
npm run dev        # localhost:5173
npm run build      # -> dist/
npm run preview    # serve dist/
npm run assets     # regenerate og-image.png and the CV PDFs
```

## Content

All copy and data is in `src/content/`:

- `profile.js`: name, role, location/time zone, working hours, contact, links, CV paths, bio, experience
- `projects.js`: projects + case studies
- `skills.js`: skills for the About chart, `level` 1-5, `uses` = tool names matched against project `stack`
- `log.js`: activity log (section is hidden while empty)

Bilingual fields are `{ en, id }`. UI strings live in `src/i18n/en.js` and `id.js`; keep the keys in sync.

Project screenshots go in `public/work/` (webp, ~16:10, 1600px+), then set `image: "work/<file>.webp"`. Without one, the project gets a generated SVG cover.

## Assets

`npm run assets` renders `public/og-image.png` and `public/cv/muhammad-septian-nugroho-cv-{en,id}.pdf` from the content files with headless Chrome/Edge (see `tools/`). Rerun it after changing the profile, projects or skills. Set `BROWSER_PATH` if it can't find a browser.

`VITE_SITE_URL` in `.env` is used for the absolute `og:url`/`og:image` and is printed on the CV.

## Hero animation

WebGL 2 particles (`src/scripts/features/hero-field/`): raw data -> table -> dashboard -> model -> ending. Motion is computed in the vertex shader; the loop pauses off screen and falls back to a still frame for reduced motion or no WebGL 2.

The ending is `heroEnding` in `profile.js`: `grid`, `scatter`, `web`, `app`, `logo`, `growth` or `name`. In dev, `?ending=<name>` overrides it.

`grid`, `scatter` and `web` are "spread" endings: they use the whole hero instead of the stage box, and most points behind the hero copy, status line, caption and header drop out so the text stays readable. `web` only spreads from 64rem up. `grid` and `scatter` burst out of the model, each point flying off in its own direction; `grid` lands them on an even dot grid, `scatter` at random.

- `formations.js`: point layouts for each stage
- `timeline.js`: order and timing
- `shaders.js`: particle motion
- colors: `--color-field-ink` / `--color-field-accent` in `tokens.css`

## Contact API

`server/` is a FastAPI app with one job: take a message from the letter form, check it, keep a copy in SQLite and pass it on through Telegram and/or email (Resend). It has a honeypot field, a per-address rate limit and CORS locked to the site.

```sh
cd server
python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8787
python -m pytest
```

Settings are environment variables, listed in `server/.env.example`. With no Telegram or Resend keys, messages are only stored, which is fine locally.

The site only uses the API when `VITE_API_URL` is set (`.env`, or `.env.local` for dev, e.g. `http://localhost:8787`). Left empty, the form falls back to prefilled WhatsApp and email links, so the site works without the server.

Hosting is Render's free plan via `render.yaml` (New → Blueprint). It sleeps when idle, so the page pings `/health` when the contact section comes near; the first message after a quiet spell can still take a few seconds. The free plan has no persistent disk, so the SQLite copy is a log, not an inbox; the notification is what counts.

## Structure

```
index.html            markup, inline theme/lang script to avoid a flash
src/content/          site data
src/i18n/             UI strings (en, id)
src/styles/           tokens.css, base.css, components/*.css
src/scripts/core/     small helpers (dom, storage, motion, random)
src/scripts/features/ one module per feature
public/               static files, copied as-is
tools/                scripts for `npm run assets`
server/               contact API (FastAPI)
render.yaml           Render blueprint for server/
```

## Conventions

- CSS: BEM, `is-*` for state, components only use `--color-*` tokens (no hex outside `tokens.css`)
- JS: elements are looked up by `data-*` attributes, not classes
- Formatting: Prettier + EditorConfig

## Deploy

Pushing to `main` runs `.github/workflows/deploy.yml`, which builds and publishes `dist/` to GitHub Pages. Pages source must be set to "GitHub Actions".

Changes under `server/` also run the API tests (`.github/workflows/api.yml`); Render redeploys the API on its own.
