/**
 * A one-column A4 CV, built from the same content as the site (profile,
 * skills, projects), in English or Indonesian. Light paper so it prints well,
 * plain text structure so applicant-tracking systems can read it.
 *
 * Sections with no content (experience, links) are left out rather than
 * filled with placeholders.
 */
import { profile } from "../src/content/profile.js";
import { projects } from "../src/content/projects.js";
import { SKILL_LEVEL_MAX, skills } from "../src/content/skills.js";
import { COLORS, FONT_FACES, displayUrl, escapeHtml, formatPhone, localize } from "./shared.mjs";

const TEXT = {
  en: {
    profile: "Profile",
    skills: "Skills",
    skillsNote: "Rated from my projects, out of 5.",
    projects: "Selected projects",
    experience: "Experience",
    approach: "How I work",
    result: "Result",
    builtWith: "Built with",
    updated: "Updated {date}",
    website: "Portfolio",
  },
  id: {
    profile: "Profil",
    skills: "Skill",
    skillsNote: "Dinilai dari proyek-proyekku, skala 5.",
    projects: "Proyek pilihan",
    experience: "Pengalaman",
    approach: "Cara aku bekerja",
    result: "Hasil",
    builtWith: "Dibangun dengan",
    updated: "Diperbarui {date}",
    website: "Portfolio",
  },
};

const LOCALES = { en: "en-GB", id: "id-ID" };

function section(title, body) {
  return `<section class="section"><h2 class="section__title">${escapeHtml(title)}</h2><div class="section__body">${body}</div></section>`;
}

function renderSkills(lang) {
  const ranked = [...skills].sort((a, b) => b.level - a.level);
  const rows = ranked.map((skill) => {
    const label = localize(skill.label, lang);
    const tools = skill.uses.length === 1 && skill.uses[0] === label ? "" : skill.uses.join(", ");
    const dots = Array.from({ length: SKILL_LEVEL_MAX }, (_, index) =>
      index < skill.level ? '<span class="dot dot--filled"></span>' : '<span class="dot"></span>',
    ).join("");
    return `<li class="skill">
      <span class="skill__name">${escapeHtml(label)}${tools ? `<span class="skill__tools">${escapeHtml(tools)}</span>` : ""}</span>
      <span class="skill__dots" aria-label="${skill.level}/${SKILL_LEVEL_MAX}">${dots}</span>
    </li>`;
  });
  return `<p class="note">${escapeHtml(TEXT[lang].skillsNote)}</p><ul class="skills">${rows.join("")}</ul>`;
}

function renderProject(project, lang) {
  const title = localize(project.title, lang);
  const meta = [localize(project.category, lang), project.year].filter(Boolean).join(" · ");
  const metrics = (project.metrics ?? [])
    .map(({ value, label }) => `<span><strong>${escapeHtml(localize(value, lang))}</strong> ${escapeHtml(localize(label, lang))}</span>`)
    .join("");
  const links = (project.links ?? [])
    .map(({ href }) => `<a href="${escapeHtml(href)}">${escapeHtml(displayUrl(href))}</a>`)
    .join(" · ");

  return `<article class="project">
    <header class="project__head">
      <h3 class="project__title">${escapeHtml(title)}</h3>
      <span class="project__meta">${escapeHtml(meta)}</span>
    </header>
    <p>${escapeHtml(localize(project.summary, lang))}</p>
    <p><span class="label">${escapeHtml(TEXT[lang].result)}:</span> ${escapeHtml(localize(project.result, lang))}</p>
    ${metrics ? `<p class="project__metrics">${metrics}</p>` : ""}
    <p class="project__stack"><span class="label">${escapeHtml(TEXT[lang].builtWith)}:</span> ${escapeHtml(project.stack.join(", "))}</p>
    ${links ? `<p class="project__links">${links}</p>` : ""}
  </article>`;
}

/** One line on what I'm doing in the current role, with its projects. */
function renderNow(now, lang) {
  const names = now.projects.map(({ name }) => escapeHtml(name)).join(", ");
  return `<p class="experience__detail">${escapeHtml(localize(now.short, lang))}: ${names}.</p>`;
}

function renderExperience(lang) {
  return profile.experience
    .map(
      ({ period, role, place, now, short }) => `<div class="experience">
        <span class="experience__period">${escapeHtml(localize(period, lang))}</span>
        <div>
          <p><strong>${escapeHtml(localize(role, lang))}</strong>, ${escapeHtml(localize(place, lang))}</p>
          ${now ? renderNow(now, lang) : ""}
          ${!now && short ? `<p class="experience__detail">${escapeHtml(localize(short, lang))}</p>` : ""}
        </div>
      </div>`,
    )
    .join("");
}

function renderApproach(lang) {
  const items = profile.principles.map(
    ({ lead, text }) => `<li><strong>${escapeHtml(localize(lead, lang))}</strong> ${escapeHtml(localize(text, lang))}</li>`,
  );
  return `<ul class="approach">${items.join("")}</ul>`;
}

/**
 * @param {"en" | "id"} lang
 * @param {{ siteUrl?: string, date?: Date }} [options]
 */
export function renderCv(lang, { siteUrl = "", date = new Date() } = {}) {
  const text = TEXT[lang];
  const contacts = [
    `<a href="mailto:${escapeHtml(profile.email)}">${escapeHtml(profile.email)}</a>`,
    profile.whatsapp && `<a href="https://wa.me/${escapeHtml(profile.whatsapp)}">${escapeHtml(formatPhone(profile.whatsapp))}</a>`,
    siteUrl && `<a href="${escapeHtml(siteUrl)}">${escapeHtml(displayUrl(siteUrl))}</a>`,
    ...profile.links.map(({ href }) => `<a href="${escapeHtml(href)}">${escapeHtml(displayUrl(href))}</a>`),
  ].filter(Boolean);
  const updated = text.updated.replace(
    "{date}",
    new Intl.DateTimeFormat(LOCALES[lang], { month: "long", year: "numeric" }).format(date),
  );

  const body = [
    section(text.profile, localize(profile.bio, lang).map((paragraph) => `<p>${escapeHtml(paragraph)}</p>`).join("")),
    section(text.skills, renderSkills(lang)),
    profile.experience.length ? section(text.experience, renderExperience(lang)) : "",
    section(text.projects, projects.map((project) => renderProject(project, lang)).join("")),
    section(text.approach, renderApproach(lang)),
  ].join("");

  return `<!doctype html>
<html lang="${lang}">
<head>
<meta charset="utf-8" />
<title>${escapeHtml(profile.fullName ?? profile.name)} · CV</title>
<style>
  ${FONT_FACES}
  @page { size: A4; margin: 14mm 15mm 14mm; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Funnel Sans", sans-serif;
    font-size: 9.2pt;
    line-height: 1.42;
    color: ${COLORS.inkBlue950};
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
  a { color: inherit; text-decoration: none; }
  strong { font-weight: 600; }
  p + p { margin-top: 0.3em; }

  .head { display: flex; justify-content: space-between; align-items: end; gap: 8mm; padding-bottom: 5mm; border-bottom: 1px solid ${COLORS.paper300}; }
  .head__name { font-family: "Funnel Display", sans-serif; font-size: 22pt; white-space: nowrap; font-weight: 600; line-height: 1; letter-spacing: -0.035em; }
  .head__role { margin-top: 2.5mm; font-size: 12pt; font-weight: 500; }
  .head__place { margin-top: 1mm; color: ${COLORS.inkTextSoft}; }
  .head__contacts { list-style: none; text-align: right; white-space: nowrap; color: ${COLORS.inkTextSoft}; }
  .head__contacts a { color: ${COLORS.inkBlue950}; }

  .section { display: grid; grid-template-columns: 32mm 1fr; gap: 6mm; padding-top: 4.5mm; }
  .section + .section { margin-top: 1mm; }
  .section__title { font-family: "Funnel Sans", sans-serif; font-size: 9.6pt; font-weight: 600; color: ${COLORS.teal700}; }
  .note { margin-bottom: 2mm; font-size: 8.4pt; color: ${COLORS.inkTextSoft}; }
  .label { font-weight: 600; }

  .skills { list-style: none; display: grid; grid-template-columns: 1fr 1fr; gap: 1.6mm 8mm; }
  .skill { display: flex; justify-content: space-between; align-items: start; gap: 3mm; break-inside: avoid; }
  .skill__name { font-weight: 600; }
  .skill__tools { display: block; font-size: 8.2pt; font-weight: 400; color: ${COLORS.inkTextSoft}; }
  .skill__dots { display: flex; gap: 1.2mm; padding-top: 1.2mm; }
  .dot { width: 2.2mm; height: 2.2mm; border-radius: 50%; border: 0.3mm solid ${COLORS.paper400}; }
  .dot--filled { background: ${COLORS.teal700}; border-color: ${COLORS.teal700}; }

  /* Projects may run onto the next page (no half-empty page 1), but a title
     never sits alone at the bottom and paragraphs don't split into stray lines. */
  .project__head { break-after: avoid; }
  .project p { orphans: 3; widows: 3; }
  .project__metrics, .project__stack, .project__links { break-before: avoid; }
  .project + .project { margin-top: 3mm; padding-top: 3mm; border-top: 1px solid ${COLORS.paper200}; }
  .project__head { display: flex; justify-content: space-between; align-items: baseline; gap: 4mm; margin-bottom: 1mm; }
  .project__title { font-family: "Funnel Display", sans-serif; font-size: 11.5pt; font-weight: 600; letter-spacing: -0.015em; }
  .project__meta { font-size: 8.4pt; color: ${COLORS.teal700}; white-space: nowrap; }
  .project__metrics { display: flex; flex-wrap: wrap; gap: 1mm 5mm; color: ${COLORS.inkTextSoft}; }
  .project__metrics strong { color: ${COLORS.inkBlue950}; }
  .project__stack, .project__links { color: ${COLORS.inkTextSoft}; }

  .experience { display: grid; grid-template-columns: 31mm 1fr; gap: 4mm; }
  .experience + .experience { margin-top: 1.5mm; }
  .experience__period { color: ${COLORS.inkTextSoft}; white-space: nowrap; }
  .experience__detail { margin-top: 0.6mm; color: ${COLORS.inkTextSoft}; }

  .approach { list-style: none; display: grid; gap: 1mm; }

  .foot { margin-top: 5mm; padding-top: 3mm; border-top: 1px solid ${COLORS.paper300}; font-size: 8pt; color: ${COLORS.inkTextSoft}; }
</style>
</head>
<body>
  <header class="head">
    <div>
      <h1 class="head__name">${escapeHtml(profile.fullName ?? profile.name)}</h1>
      <p class="head__role">${escapeHtml(localize(profile.role, lang))}</p>
      <p class="head__place">${escapeHtml(localize(profile.location, lang))}</p>
    </div>
    <ul class="head__contacts">${contacts.map((item) => `<li>${item}</li>`).join("")}</ul>
  </header>
  ${body}
  <p class="foot">${escapeHtml(updated)}</p>
</body>
</html>`;
}
