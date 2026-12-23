# web-porto

Website portfolio pribadi. Dua bahasa (EN/ID), mode gelap dan terang, animasi beranda berbasis WebGL, tanpa framework. Isinya HTML, CSS, dan JavaScript modular biasa, dengan Vite untuk dev server dan build.

## Menjalankan

Butuh Node.js 18 atau lebih baru.

```bash
npm install
npm run dev       # dev server di http://localhost:5173
npm run build     # hasil siap upload ada di folder dist/
npm run preview   # cek hasil build secara lokal
npm run assets    # buat ulang gambar pratinjau link dan CV PDF dari isi src/content/
```

Folder `dist/` bisa langsung di-deploy ke Netlify, Vercel, Cloudflare Pages, GitHub Pages, atau hosting statis apa pun.

## Mengisi konten

Semua isi situs ada di `src/content/`. Kamu tidak perlu menyentuh HTML atau CSS untuk menambah karya.

| File | Isinya |
| --- | --- |
| `src/content/profile.js` | Nama, peran, kota, zona waktu & jam kerja, email, nomor WhatsApp, tautan, bio, cara kerja, pengalaman |
| `src/content/projects.js` | Daftar karya beserta studi kasusnya. Salin satu objek untuk menambah proyek baru |
| `src/content/skills.js` | Skill di grafik Tentang beserta tingkat penguasaannya (1–5) |
| `src/content/log.js` | Catatan kegiatan. Otomatis diurutkan dari tanggal terbaru |

**Grafik di Tentang.** "Tools yang paling kukuasai" membaca `src/content/skills.js`: jumlah titik adalah `level` (1–5) yang kamu tentukan, sedangkan angka "N proyek" dihitung otomatis dari `stack` di `projects.js`. Tool yang sebidang digabung jadi satu skill lewat `uses` (misalnya Scikit-learn dan XGBoost jadi Machine learning), dan nama tool-nya tampil kecil di bawah label. Tool di `stack` yang belum masuk skill mana pun otomatis tampil di baris "Juga pernah kupakai". "Jenis proyek" dihitung dari `category` ditambah `secondaryCategories` (opsional) tiap proyek.

**Kontak.** Pesan di bagian Kontak ditulis seperti surat dengan isian (nama, kebutuhan, cerita), lalu dibuka sebagai link WhatsApp (`wa.me`) atau email yang sudah berisi pesan, tanpa server. Pilihan "Butuh apa?" ada di `NEEDS` di `src/scripts/features/contact.js`, dan teksnya di `src/i18n/*.js` (bagian `composer`). Strip 24 jam dan status "jam kerja" memakai `timeZone` dan `workingHours` di `profile.js`.

Field yang berbentuk `{ en: "...", id: "..." }` adalah teks dua bahasa. Field berupa string biasa tampil sama di kedua bahasa.

**Gambar proyek.** Kalau proyek punya screenshot, taruh file di `public/work/` lalu isi `image: "work/nama-file.webp"` di proyeknya (tanpa garis miring di depan). Gunakan rasio sekitar 16:10, lebar minimal 1600 px, supaya tetap tajam di layar HiDPI. Proyek tanpa screenshot otomatis dapat cover SVG yang warnanya ikut tema.

**Bagian yang bisa disembunyikan.** Kalau `logEntries` di `log.js` kosong, bagian Catatan beserta menunya otomatis disembunyikan. Begitu juga Pengalaman kalau `experience` di `profile.js` kosong.

**Teks antarmuka.** Label tombol, judul section, dan teks kecil lainnya ada di `src/i18n/en.js` dan `src/i18n/id.js`. Struktur key di kedua file harus sama.

## CV dan pratinjau link

`npm run assets` membuat tiga file dari isi `src/content/` (profil, proyek, skill), memakai Chrome atau Edge yang sudah terpasang:

- `public/cv/altian-cv-en.pdf` dan `public/cv/altian-cv-id.pdf`: CV satu kolom ukuran A4. Bagian yang kosong (misalnya Pengalaman) tidak ditampilkan. Path-nya diatur di `cv` pada `profile.js`, dan link "Unduh CV" di bagian Kontak mengikuti bahasa yang aktif.
- `public/og-image.png`: gambar 1200 × 630 yang muncul saat link situs dibagikan di WhatsApp, LinkedIn, atau X.

Jalankan lagi setiap kali profil, proyek, atau skill berubah. Kalau browser tidak ditemukan otomatis, set `BROWSER_PATH`.

Judul, deskripsi, dan tag pratinjau ditulis statis di `index.html`, karena aplikasi chat dan media sosial tidak menjalankan JavaScript. Setelah situs online, isi `VITE_SITE_URL` di `.env` (misalnya `https://altian.dev`), lalu jalankan `npm run assets` dan `npm run build` lagi, supaya gambar pratinjau memakai alamat lengkap dan alamat situs ikut tercetak di CV.

## Deploy

Situs tayang di **https://altianten.github.io**. Setiap push ke branch `main` menjalankan `.github/workflows/deploy.yml`: GitHub Actions menjalankan `npm ci` dan `npm run build`, lalu mempublikasikan folder `dist/` ke GitHub Pages. Prosesnya sekitar satu sampai dua menit, dan statusnya bisa dilihat di tab **Actions** repo.

Jadi alurnya cukup: ubah isi, cek dengan `npm run dev`, jalankan `npm run assets` kalau profil, proyek, atau skill berubah, lalu commit dan push.

Pengaturan sekali saja (sudah dilakukan): **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Animasi beranda

Animasi di beranda menceritakan cara kerjamu: ribuan titik data yang awalnya berserakan menyusun diri jadi tabel, dashboard, model, lalu bentuk penutup. Semuanya digambar langsung oleh browser dengan WebGL 2, jadi tetap tajam di resolusi berapa pun, mengikuti refresh rate layar (60/90/120 Hz), dan bereaksi ke kursor. Di perangkat yang tidak mendukung WebGL 2 (jarang), pengunjung melihat gambar diam dari bentuk penutup itu.

**Bentuk penutup** diatur lewat `heroEnding` di `src/content/profile.js`:

- `web`: situs yang sudah online, dengan kurva naik di bagian hero-nya: hasil web dan hasil data dalam satu gambar. Ini yang dipakai sekarang.
- `app`: jendela aplikasi yang sudah jadi (menu, kartu angka, grafik).
- `logo`: tanda sembilan titik dari header.
- `growth`: kurva yang naik, dengan ujung berwarna aksen.
- `name`: namamu, ditulis dengan partikel.

Saat `npm run dev`, tambahkan `?ending=web` (atau `app`, `logo`, `growth`, `name`) di URL untuk mencoba tanpa mengubah file.

**Mengubah animasinya.**

- `hero-field/formations.js`: bentuk tiap tahap (data acak, tabel, grafik, jaringan, dan keempat bentuk penutup)
- `hero-field/timeline.js`: urutan dan durasi tiap tahap
- `hero-field/shaders.js`: gerakan partikel di GPU
- Warna partikel ada di `tokens.css`: `--color-field-ink` dan `--color-field-accent`

## Struktur

```
index.html                  markup + skrip kecil anti-kedip (tema & bahasa sebelum render)
src/
  content/                  data situs (yang paling sering kamu ubah)
  i18n/                     teks antarmuka EN & ID
  styles/
    tokens.css              warna, font, spasi, durasi animasi
    base.css                reset, default dokumen, utilitas
    components/             satu file per bagian halaman
    main.css                entry yang meng-import semuanya
  scripts/
    core/                   helper kecil: DOM, storage, motion, random
    features/               satu modul per fitur (theme, i18n, showcase, ...)
      hero-field/           animasi beranda (WebGL)
    main.js                 entry, menyambungkan fitur ke elemennya
  assets/                   font (Funnel Display & Funnel Sans, lisensi OFL) & favicon
public/
  work/                     screenshot proyek
```

## Konvensi

- **CSS:** nama class pakai BEM (`.block__element`, `.block--modifier`), state pakai `is-*` (`.is-active`, `.is-scrolled`). Komponen hanya memakai token semantik `--color-*`, tidak pernah hex langsung, jadi tema cukup diatur di `tokens.css`.
- **JS:** `camelCase` untuk fungsi dan variabel, `UPPER_SNAKE_CASE` untuk konstanta. Fitur diinisialisasi dengan `initX()` atau `createX()` yang mengembalikan API kecil.
- **Penanda DOM:** JS mencari elemen lewat atribut `data-*`, bukan class. Jadi class boleh diganti untuk styling tanpa merusak perilaku.
- Format dengan Prettier (`.prettierrc.json`) dan EditorConfig.

## Warna

Situs terbuka di mode gelap secara bawaan. Pilihan pengunjung disimpan di browser.

| Token | Gelap | Terang |
| --- | --- | --- |
| Latar | `#111a2b` biru tinta | `#f2f4f7` kertas |
| Blok bagian Karya & Kontak | `#162236` | `#e6eaf0` |
| Teks | `#eef2f6` | `#111a2b` |
| Teks sekunder | `#9aa8bd` (7.2:1) | `#4e5a6e` (6.3:1) |
| Aksen | `#8fd3c0` mint | `#1c7362` toska tua |

Aksennya satu warna: mint di mode gelap, toska tua dengan rona yang sama di mode terang supaya tetap kontras di atas latar terang. Aksen dipakai untuk tombol utama, label kategori, sorotan di animasi, nama di puncak animasi, dan detail di bagian Kontak. Semua kombinasi teks lolos standar WCAG AA.

## Animasi & performa

- Animasi beranda berjalan di GPU. Setiap frame, CPU hanya mengirim beberapa angka ke shader, jadi bebannya tetap ringan berapa pun jumlah titiknya. Jumlah titik menyesuaikan ukuran layar: sekitar 16.000 di desktop, 6.000 di HP.
- Animasi berhenti sendiri saat beranda tidak terlihat atau tab tidak aktif, supaya tidak boros baterai.
- Semua animasi lain hanya mengubah `transform` dan `opacity`, plus `clip-path` saat transisi tema. Properti ini dijalankan compositor, jadi tetap mulus di 60, 90, atau 120 Hz.
- Saat scroll keluar dari beranda, animasinya memudar lewat CSS scroll-driven animation, tanpa JavaScript.
- Di bagian Karya, gambar proyek tetap diam di kiri dan berganti mengikuti proyek yang sedang kamu baca di kanan.
- Ganti tema memakai View Transitions API: tema baru melebar dari tombol tema.
- Pengunjung yang mengaktifkan *reduce motion* di sistemnya akan melihat animasi beranda sebagai gambar diam (nama), tanpa gerakan.
