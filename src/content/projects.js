/**
 * Selected work, shown in the order listed here.
 *
 * Fields shaped like { en, id } are translated. To add a project, copy one
 * object and edit it:
 *   slug       unique id, lowercase-with-dashes
 *   title      project name: a plain string, or { en, id } if it differs per language
 *   category   { en, id } short label shown in the first column
 *   secondaryCategories
 *              optional, [{ en, id }]: other kinds of work this project also
 *              counts as in the About chart (its label above stays the same)
 *   highlight  { en, id } the headline result, shown in the list
 *   summary    { en, id } one or two sentences
 *   metrics    up to 3 key numbers: [{ value, label: { en, id } }]
 *              (value can be a string or { en, id })
 *   challenge  { en, id } the problem
 *   solution   { en, id } what was built
 *   features   { en: [...], id: [...] } what it does, one line each
 *   result     { en, id } what changed afterwards
 *   stack      list of tools
 *   year       optional, shown in the detail panel when set
 *   links      optional, [{ label: { en, id }, href }]
 *   image      optional screenshot. Put the file in public/work/ and write
 *              "work/name.webp" (no leading slash). Use 1600 px wide or more.
 *   cover      generated artwork used when there's no image:
 *              pattern "grid" | "orbits" | "stripes" | "waves", tone "ink" | "accent" | "paper"
 */
export const projects = [
  {
    slug: "edutrack",
    title: "EduTrack Dashboard",
    category: { en: "Web development", id: "Web development" },
    secondaryCategories: [{ en: "Dashboard", id: "Dashboard" }],
    highlight: { en: "40% faster reporting", id: "Pelaporan 40% lebih cepat" },
    summary: {
      en: "A student performance dashboard for a local university that helps lecturers spot struggling students early.",
      id: "Dashboard performa mahasiswa untuk sebuah universitas lokal, supaya dosen bisa melihat mahasiswa yang kesulitan sejak awal.",
    },
    metrics: [
      { value: "40%", label: { en: "Faster reporting", id: "Pelaporan lebih cepat" } },
      { value: "300+", label: { en: "Students tracked", id: "Mahasiswa terpantau" } },
      { value: { en: "2 weeks", id: "2 minggu" }, label: { en: "To deliver", id: "Waktu pengerjaan" } },
    ],
    challenge: {
      en: "Lecturers tracked grades by hand across separate spreadsheets. It was slow, easy to get wrong, and struggling students often weren't noticed until the semester was nearly over.",
      id: "Dosen mencatat nilai secara manual di beberapa spreadsheet terpisah. Prosesnya lambat, rawan salah, dan mahasiswa yang kesulitan sering baru ketahuan menjelang akhir semester.",
    },
    solution: {
      en: "I built a Flask dashboard that reads the university's existing grade exports and shows grade trends, attendance and assignment completion in one place. Students who fall below a threshold are flagged automatically.",
      id: "Aku membangun dashboard Flask yang membaca ekspor nilai yang sudah dipakai kampus, lalu menampilkan tren nilai, kehadiran, dan penyelesaian tugas di satu tempat. Mahasiswa yang nilainya di bawah ambang batas otomatis ditandai.",
    },
    features: {
      en: [
        "Automatic import from existing Excel and CSV grade sheets",
        "Grade trend charts per student with Chart.js",
        "Colour-coded flags for at-risk students",
        "Filters by class, semester and subject",
        "PDF reports for heads of department",
      ],
      id: [
        "Import otomatis dari file nilai Excel dan CSV yang sudah ada",
        "Grafik tren nilai per mahasiswa dengan Chart.js",
        "Penanda berwarna untuk mahasiswa berisiko",
        "Filter berdasarkan kelas, semester, dan mata kuliah",
        "Laporan PDF untuk kepala jurusan",
      ],
    },
    result: {
      en: "Report preparation now takes 40% less time, and at-risk students show up in real time instead of at the end of the semester, so lecturers can step in earlier.",
      id: "Waktu menyusun laporan berkurang 40%, dan mahasiswa berisiko langsung terlihat saat itu juga, bukan di akhir semester. Dosen jadi bisa turun tangan lebih awal.",
    },
    stack: ["Python", "Flask", "Chart.js", "SQLite", "Tailwind CSS", "Pandas"],
    image: "work/edutrack.webp",
    cover: { pattern: "stripes", tone: "paper" },
  },
  {
    slug: "arunika-portfolio",
    title: "Arunika Portfolio",
    category: { en: "Web development", id: "Web development" },
    highlight: { en: "Landed 3 freelance clients", id: "Dapat 3 klien freelance" },
    summary: {
      en: "A one-page portfolio for a fresh computer science graduate: projects, skills and contact details in one fast, clean page.",
      id: "Portfolio satu halaman untuk fresh graduate ilmu komputer: proyek, keahlian, dan kontak dalam satu halaman yang cepat dan rapi.",
    },
    metrics: [
      { value: "3", label: { en: "Freelance clients landed", id: "Klien freelance didapat" } },
      { value: { en: "1 week", id: "1 minggu" }, label: { en: "To deliver", id: "Waktu pengerjaan" } },
      { value: "100%", label: { en: "Mobile responsive", id: "Responsif di semua perangkat" } },
    ],
    challenge: {
      en: "A new graduate needed an online presence quickly. It had to look professional, load fast and stand out enough to win freelance work, on a small budget and starting from nothing.",
      id: "Seorang fresh graduate butuh kehadiran online dengan cepat. Tampilannya harus profesional, cepat dibuka, dan cukup menonjol untuk menarik klien freelance, dengan anggaran terbatas dan tanpa website sebelumnya.",
    },
    solution: {
      en: "I designed and built a single-page site focused on speed, a clean look and clear calls to action, laid out so non-technical clients can find the projects and get in touch without effort.",
      id: "Aku mendesain dan membangun situs satu halaman yang fokus pada kecepatan, tampilan bersih, dan ajakan bertindak yang jelas. Susunannya dibuat supaya klien non-teknis gampang melihat proyek dan langsung menghubungi.",
    },
    features: {
      en: [
        "Single-page layout tuned for fast loading",
        "Project showcase with live demo and GitHub links",
        "Skills section with visual proficiency indicators",
        "Contact form that sends straight to email",
        "SEO-ready structure",
        "Dark mode built in",
      ],
      id: [
        "Tata letak satu halaman yang dioptimalkan untuk loading cepat",
        "Etalase proyek dengan tautan demo dan GitHub",
        "Bagian keahlian dengan indikator visual",
        "Form kontak yang langsung terkirim ke email",
        "Struktur siap SEO",
        "Mode gelap bawaan",
      ],
    },
    result: {
      en: "Within a month of launch, the client won 3 freelance projects through the site's contact form. It became their main tool for pitching clients and applying for jobs.",
      id: "Sebulan setelah rilis, klien mendapat 3 proyek freelance lewat form kontak di situsnya. Portfolio ini jadi alat utama mereka untuk menawarkan jasa dan melamar kerja.",
    },
    stack: ["HTML", "CSS", "JavaScript", "Flask", "Tailwind CSS"],
    image: "work/arunika-portfolio.webp",
    cover: { pattern: "grid", tone: "ink" },
  },
  {
    slug: "tingkir-lor",
    title: { en: "Tingkir Lor Village Tourism", id: "Desa Wisata Tingkir Lor" },
    category: { en: "Web development", id: "Web development" },
    highlight: { en: "169 local businesses in one directory", id: "169 usaha warga di satu direktori" },
    summary: {
      en: "A bilingual tourism website for Tingkir Lor, a village of tailors in Salatiga. The home page illustration follows the village's actual time of day, weather and moon phase.",
      id: "Website wisata dua bahasa untuk Tingkir Lor, kampung penjahit di Salatiga. Ilustrasi di berandanya mengikuti jam, cuaca, dan fase bulan di desa itu.",
    },
    metrics: [
      { value: "169", label: { en: "Local businesses listed", id: "Usaha warga terdaftar" } },
      { value: "142", label: { en: "News stories organised", id: "Kabar desa tertata" } },
      { value: "2", label: { en: "Languages", id: "Bahasa" } },
    ],
    challenge: {
      en: "The village has plenty to offer: tailors, rice fields, gamelan and a pilgrimage site. But the information was spread across a government site made for paperwork, so visitors had a hard time working out what to do there and how to arrange it.",
      id: "Desa ini punya banyak hal menarik: penjahit, sawah, gamelan, dan makam ziarah. Tapi informasinya tersebar di situs kelurahan yang dibuat untuk urusan administrasi, jadi calon pengunjung sulit tahu bisa melakukan apa di sana dan harus menghubungi siapa.",
    },
    solution: {
      en: "I collected the public data from the village office site, cleaned it up and rebuilt it around what visitors look for. The look comes from the village itself: patchwork cloth, rice fields and the twin peaks of Mount Merbabu. It's an independent project, not the official village website.",
      id: "Aku mengumpulkan data publik dari situs kelurahan, merapikannya, lalu menyusunnya ulang sesuai yang dicari pengunjung. Tampilannya diambil dari desanya sendiri: kain perca, petak sawah, dan dua puncak Merbabu. Ini proyek mandiri, bukan situs resmi kelurahan.",
    },
    features: {
      en: [
        "Business directory with search and filters by type and hamlet",
        "Interactive map of the eight hamlets",
        "Illustration that follows the local time, weather and moon phase",
        "Village news archive, filtered by topic",
        "Visit guide and searchable requirements for village services",
        "Light and dark mode, in Indonesian and English",
      ],
      id: [
        "Direktori UMKM dengan pencarian serta filter jenis usaha dan dusun",
        "Peta interaktif delapan dusun",
        "Ilustrasi yang mengikuti jam, cuaca, dan fase bulan setempat",
        "Arsip kabar desa yang bisa disaring per topik",
        "Panduan kunjungan dan pencarian syarat layanan warga",
        "Mode terang dan gelap, dalam bahasa Indonesia dan Inggris",
      ],
    },
    result: {
      en: "The site is live with 299 pages. Every page is built ahead of time, so it needs no server or database to run and costs nothing to host.",
      id: "Situsnya sudah tayang dengan 299 halaman. Semua halaman dibuat di awal, jadi tidak butuh server atau database dan tidak ada biaya hosting.",
    },
    stack: ["Astro", "TypeScript", "HTML", "CSS"],
    links: [
      {
        label: { en: "Visit the website", id: "Buka websitenya" },
        href: "https://altianten.github.io/desa-wisata-tingkir-lor/",
      },
    ],
    image: "work/tingkir-lor.webp",
    cover: { pattern: "waves", tone: "ink" },
  },
  {
    slug: "salesvision",
    title: "SalesVision Dashboard",
    category: { en: "Dashboard", id: "Dashboard" },
    secondaryCategories: [{ en: "Web development", id: "Web development" }],
    highlight: { en: "Decisions 50% faster", id: "Keputusan 50% lebih cepat" },
    summary: {
      en: "A sales and revenue dashboard for an FMCG distributor that turns raw transactions into live reports, with filters, KPI cards and automatic monthly summaries.",
      id: "Dashboard penjualan dan pendapatan untuk distributor FMCG yang mengubah data transaksi mentah jadi laporan real-time, lengkap dengan filter, kartu KPI, dan ringkasan bulanan otomatis.",
    },
    metrics: [
      { value: "50%", label: { en: "Faster decisions", id: "Keputusan lebih cepat" } },
      { value: "12+", label: { en: "KPIs tracked", id: "KPI terpantau" } },
      { value: { en: "2 weeks", id: "2 minggu" }, label: { en: "To deliver", id: "Waktu pengerjaan" } },
    ],
    challenge: {
      en: "With hundreds of transactions a day, the distributor still relied on manual Excel reports. They took days to put together, were often out of date by the time management saw them, and couldn't be broken down by product, region or period.",
      id: "Dengan ratusan transaksi per hari, distributor ini masih mengandalkan laporan Excel manual. Laporannya butuh berhari-hari untuk disusun, sering sudah basi saat sampai ke manajemen, dan tidak bisa dipecah per produk, wilayah, atau periode.",
    },
    solution: {
      en: "I built an interactive dashboard on top of their transaction database. Management can filter by product, region, salesperson and date range, and a PDF report lands in their inbox every month.",
      id: "Aku membangun dashboard interaktif yang terhubung langsung ke database transaksi mereka. Manajemen bisa memfilter per produk, wilayah, salesperson, dan rentang tanggal, dan laporan PDF otomatis masuk ke email setiap bulan.",
    },
    features: {
      en: [
        "Live sales and revenue charts",
        "12+ KPI cards: revenue, margin, growth, top products",
        "Filters by product, region, salesperson and date",
        "Month-over-month trend comparisons",
        "Automatic monthly PDF report by email",
        "Works on mobile",
      ],
      id: [
        "Grafik penjualan dan pendapatan real-time",
        "12+ kartu KPI: pendapatan, margin, pertumbuhan, produk terlaris",
        "Filter per produk, wilayah, salesperson, dan tanggal",
        "Perbandingan tren dari bulan ke bulan",
        "Laporan PDF bulanan otomatis via email",
        "Nyaman dibuka di HP",
      ],
    },
    result: {
      en: "Decisions that used to wait days now take minutes. Report preparation time dropped by 50%, and the insights led to a 15% improvement in how top-selling products are allocated.",
      id: "Keputusan yang dulu menunggu berhari-hari sekarang cukup beberapa menit. Waktu menyiapkan laporan turun 50%, dan insight-nya membuat alokasi produk terlaris membaik 15%.",
    },
    stack: ["Python", "Pandas", "Plotly", "Flask", "SQLite", "WeasyPrint"],
    image: "work/salesvision.webp",
    cover: { pattern: "stripes", tone: "accent" },
  },
  {
    slug: "studentdrop",
    title: "StudentDrop ML Model",
    category: { en: "Machine learning", id: "Machine learning" },
    secondaryCategories: [
      { en: "Web development", id: "Web development" },
      { en: "Dashboard", id: "Dashboard" },
    ],
    highlight: { en: "87% prediction accuracy", id: "Akurasi prediksi 87%" },
    summary: {
      en: "A machine learning model that predicts dropout risk at a vocational school, trained on attendance, grades and socioeconomic data so counsellors can act early.",
      id: "Model machine learning untuk memprediksi risiko putus sekolah di sebuah SMK, dilatih dari data kehadiran, nilai, dan sosial ekonomi supaya konselor bisa bertindak lebih awal.",
    },
    metrics: [
      { value: "87%", label: { en: "Prediction accuracy", id: "Akurasi prediksi" } },
      { value: "200+", label: { en: "Students analysed", id: "Siswa dianalisis" } },
      { value: { en: "3 weeks", id: "3 minggu" }, label: { en: "To deliver", id: "Waktu pengerjaan" } },
    ],
    challenge: {
      en: "The school had a high dropout rate and no way to see who was at risk before it was too late. Counsellors only found out once a student had already stopped coming.",
      id: "Sekolah ini punya angka putus sekolah yang tinggi dan tidak punya cara untuk tahu siapa yang berisiko sebelum terlambat. Konselor baru tahu setelah siswanya berhenti datang.",
    },
    solution: {
      en: "I trained a classification model on three years of historical student data. Every week it scores each student's dropout risk and flags high-risk students for counsellors to follow up, before they leave.",
      id: "Aku melatih model klasifikasi dari data historis siswa selama tiga tahun. Setiap minggu model menilai risiko putus sekolah tiap siswa dan menandai yang berisiko tinggi untuk ditindaklanjuti konselor, sebelum mereka benar-benar keluar.",
    },
    features: {
      en: [
        "Preprocessing of attendance, grade and socioeconomic records",
        "Feature engineering with trend analysis and rolling averages",
        "Classification model with 87% accuracy",
        "Weekly risk-score dashboard for counsellors",
        "Automatic alerts for high-risk students",
        "Model monitoring and a retraining pipeline",
      ],
      id: [
        "Preprocessing data kehadiran, nilai, dan sosial ekonomi",
        "Feature engineering dengan analisis tren dan rolling average",
        "Model klasifikasi dengan akurasi 87%",
        "Dashboard skor risiko mingguan untuk konselor",
        "Peringatan otomatis untuk siswa berisiko tinggi",
        "Monitoring model dan pipeline retraining",
      ],
    },
    result: {
      en: "In the first month the school identified 34 high-risk students, and early intervention kept 28 of them in school. The dropout rate fell by 18% the following semester.",
      id: "Di bulan pertama, sekolah menemukan 34 siswa berisiko tinggi, dan intervensi awal berhasil mempertahankan 28 di antaranya. Angka putus sekolah turun 18% di semester berikutnya.",
    },
    stack: ["Python", "Scikit-learn", "Pandas", "XGBoost", "Flask", "Chart.js"],
    image: "work/studentdrop.webp",
    cover: { pattern: "orbits", tone: "ink" },
  },
  {
    slug: "marketpulse",
    title: "MarketPulse EDA",
    category: { en: "Data analysis", id: "Analisis data" },
    highlight: { en: "3 growth insights found", id: "3 insight pertumbuhan" },
    summary: {
      en: "An exploratory analysis of an online marketplace SME's sales, uncovering buying patterns, peak hours and top categories to sharpen their marketing.",
      id: "Analisis data eksploratif untuk UMKM marketplace online, mengungkap pola belanja, jam sibuk, dan kategori terlaris untuk mempertajam strategi pemasarannya.",
    },
    metrics: [
      { value: "3", label: { en: "Growth insights", id: "Insight pertumbuhan" } },
      { value: "50K+", label: { en: "Transactions analysed", id: "Transaksi dianalisis" } },
      { value: { en: "1 week", id: "1 minggu" }, label: { en: "To deliver", id: "Waktu pengerjaan" } },
    ],
    challenge: {
      en: "The business had two years of transaction data sitting unused in spreadsheets. They had a hunch about which products did best, but nothing to back it up or guide their promotion budget.",
      id: "Bisnis ini punya data transaksi dua tahun yang menganggur di spreadsheet. Mereka punya firasat produk mana yang paling laku, tapi tidak ada data untuk membuktikannya atau mengarahkan anggaran promosi.",
    },
    solution: {
      en: "I ran a full exploratory analysis on more than 50,000 transactions: cleaning the data, finding patterns, and delivering a clear slide deck with concrete recommendations.",
      id: "Aku melakukan analisis eksploratif menyeluruh pada lebih dari 50.000 transaksi: membersihkan data, mencari pola, lalu menyajikannya dalam slide deck yang jelas dengan rekomendasi konkret.",
    },
    features: {
      en: [
        "Cleaning and normalising 50K+ records",
        "Time-series analysis by hour, day and month",
        "Ranking product categories by performance",
        "Customer segments by frequency and value",
        "Correlation between promotions and sales spikes",
        "Final report with 3 prioritised recommendations",
      ],
      id: [
        "Pembersihan dan normalisasi 50K+ data",
        "Analisis time-series per jam, hari, dan bulan",
        "Peringkat performa kategori produk",
        "Segmentasi pelanggan berdasarkan frekuensi dan nilai belanja",
        "Korelasi antara promosi dan lonjakan penjualan",
        "Laporan akhir dengan 3 rekomendasi prioritas",
      ],
    },
    result: {
      en: "Three insights stood out: peak buying hours between 7 and 9 PM, one category draining the ad budget, and a loyal customer segment that wasn't getting retention offers. The client improved ROI by 22% the next quarter.",
      id: "Ada tiga insight utama: jam belanja tersibuk antara pukul 19.00 dan 21.00, satu kategori yang menguras anggaran iklan, dan segmen pelanggan setia yang belum pernah ditawari program retensi. ROI klien naik 22% di kuartal berikutnya.",
    },
    stack: ["Python", "Pandas", "Matplotlib", "Seaborn", "Jupyter Notebook"],
    image: "work/marketpulse.webp",
    cover: { pattern: "orbits", tone: "accent" },
  },
  {
    slug: "competitor-intelligence-agent",
    title: "Competitor Intelligence Agent",
    category: { en: "LLM & RAG", id: "LLM & RAG" },
    highlight: { en: "End-to-end RAG and NL-to-SQL", id: "RAG dan NL-to-SQL end-to-end" },
    summary: {
      en: "An AI agent that reads competitor PDFs, extracts structured insights with an LLM and RAG, stores them in SQL and answers questions in plain language.",
      id: "Agen AI yang membaca PDF kompetitor, mengekstrak insight terstruktur dengan LLM dan RAG, menyimpannya ke SQL, lalu menjawab pertanyaan dalam bahasa sehari-hari.",
    },
    metrics: [
      { value: "3", label: { en: "Core AI components", id: "Komponen AI utama" } },
      { value: "129", label: { en: "Pages processed", id: "Halaman diproses" } },
      { value: "Docker", label: { en: "Production-ready", id: "Siap produksi" } },
    ],
    challenge: {
      en: "Teams with piles of competitor research in PDFs and reports struggle to pull out structured insights at scale. Reading them by hand is slow, inconsistent and impossible to query.",
      id: "Tim yang menumpuk riset kompetitor dalam bentuk PDF dan laporan kesulitan mengambil insight terstruktur dalam skala besar. Membaca manual itu lambat, tidak konsisten, dan hasilnya tidak bisa di-query.",
    },
    solution: {
      en: "I built a three-part system: a RAG ingestion pipeline with LangChain and ChromaDB for semantic retrieval, an extraction agent using the Gemini API and Pydantic for structured data, and a natural-language-to-SQL interface for asking questions.",
      id: "Aku membangun sistem tiga bagian: pipeline ingestion RAG dengan LangChain dan ChromaDB untuk pencarian semantik, agen ekstraksi dengan Gemini API dan Pydantic untuk data terstruktur, dan antarmuka natural language ke SQL untuk bertanya.",
    },
    features: {
      en: [
        "RAG pipeline: PDF ingestion, chunking, embeddings and ChromaDB indexing",
        "Extraction agent: Gemini reads the retrieved context and returns JSON validated by Pydantic",
        "NL-to-SQL: a question becomes SQL, runs on SQLite, and comes back as a plain answer",
        "FastAPI endpoints: /ingest, /query, /rag-query, /competitors",
        "Docker and docker-compose deployment",
        "SQL injection protection, SELECT-only queries and prompts that reduce hallucination",
      ],
      id: [
        "Pipeline RAG: ingestion PDF, chunking, embedding, dan indexing ke ChromaDB",
        "Agen ekstraksi: Gemini membaca konteks dan mengembalikan JSON yang divalidasi Pydantic",
        "NL-to-SQL: pertanyaan diubah jadi SQL, dijalankan di SQLite, lalu dijawab dalam bahasa biasa",
        "Endpoint FastAPI: /ingest, /query, /rag-query, /competitors",
        "Deployment dengan Docker dan docker-compose",
        "Proteksi SQL injection, query khusus SELECT, dan prompt untuk menekan halusinasi",
      ],
    },
    result: {
      en: "A fully containerised agent that processes 129-page competitor reports, extracts structured intelligence and answers questions like “Which games lead downloads in Indonesia?” through a clean REST API.",
      id: "Agen AI yang sepenuhnya terkontainerisasi, mampu memproses laporan kompetitor 129 halaman, mengekstrak intelijen terstruktur, dan menjawab pertanyaan seperti “Game apa yang memimpin jumlah unduhan di Indonesia?” lewat REST API yang rapi.",
    },
    stack: ["Python", "FastAPI", "LangChain", "ChromaDB", "Gemini API", "Pydantic", "SQLite", "Docker"],
    links: [
      {
        label: { en: "View the code", id: "Lihat kodenya" },
        href: "https://github.com/altianten/competitor-intelligence-agent",
      },
    ],
    image: "work/competitor-intelligence-agent.webp",
    cover: { pattern: "grid", tone: "accent" },
  },
];
