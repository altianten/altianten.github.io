/**
 * Skills shown in the About section, rated by how well the projects show
 * them off: how often they come up and how much of the work rests on them.
 *
 *   label  name shown in the chart (a plain string, or { en, id })
 *   uses   names from `stack` in projects.js that count towards this skill.
 *          Related tools share one skill (Scikit-learn and XGBoost are
 *          "Machine learning"); they're listed in small type under the label.
 *          Each project counts once per skill.
 *   level  1–5, the dots filled in:
 *            5  my everyday tool, used deeply across many projects
 *            4  confident: it carries whole projects
 *            3  solid: shipped real work with it
 *            2  used in production on a smaller part
 *            1  the basics
 *
 * Order doesn't matter: the chart sorts by level, then by number of projects.
 * Stack tools that no skill here covers are listed under the chart as
 * "also used", so nothing in projects.js goes missing.
 */
export const SKILL_LEVEL_MAX = 5;

export const skills = [
  { label: "Python", uses: ["Python"], level: 5 },
  {
    label: { en: "Data analysis", id: "Analisis data" },
    uses: ["Pandas", "Jupyter Notebook"],
    level: 5,
  },
  { label: "Flask", uses: ["Flask"], level: 4 },
  {
    label: "Web development",
    uses: ["HTML", "CSS", "JavaScript", "TypeScript", "Astro", "Tailwind CSS"],
    level: 4,
  },
  {
    label: { en: "Data visualisation", id: "Visualisasi data" },
    uses: ["Matplotlib", "Seaborn", "Plotly", "Chart.js"],
    level: 4,
  },
  { label: "SQLite", uses: ["SQLite"], level: 4 },
  { label: "Machine learning", uses: ["Scikit-learn", "XGBoost"], level: 4 },
  { label: "LLM & RAG", uses: ["LangChain", "ChromaDB", "Gemini API", "Pydantic"], level: 3 },
  { label: "API & deployment", uses: ["FastAPI", "Docker"], level: 3 },
];
