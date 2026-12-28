# Prompt Claude Code: Phase 1

## Persiapan oleh Philip

1. Buat folder repo baru, lalu salin `PRD.md`, `PHASES.md`, dan `CLAUDE.md` ke dalamnya.
2. Taruh BUSI di `data/raw/busi/`.
3. Unduh daftar masalah BUSI (CSV) dari https://doi.org/10.17632/k8t3gnx9h6.1 ke `data/raw/busi_issues/`.
4. Taruh BrEaST di `data/external/breast/` dan BUS-BRA (https://zenodo.org/records/8231412) di `data/external/busbra/`. Keduanya hanya sementara.
5. Buka Claude Code di folder repo itu, lalu tempel semua teks di bawah garis.

---

Baca `CLAUDE.md`, `PRD.md`, dan `PHASES.md` sampai habis. Kerjakan **Phase 1 saja**: struktur repo, manifest data, verifikasi jumlah gambar, dan pembuatan split. Jangan melatih model apa pun.

Phase ini punya dua bagian. **Berhenti di akhir Bagian A** dan tunggu saya memeriksa pasangan gambar.

## Bagian A

### A1. Struktur repo

```
configs/data.yaml
src/data/
tests/
data/raw/            tidak masuk git
data/external/       tidak masuk git
data/manifests/      masuk git
results/phase_1/     tabel masuk git, gambar tidak
DECISIONS.md
requirements.txt
.gitignore
```

Jalankan `git init` jika belum ada. Pastikan `.gitignore` sudah aktif sebelum commit pertama. Jangan push.

### A2. Kenali daftar masalah BUSI

Tampilkan nama kolom, jumlah baris, dan 10 baris pertama CSV. Jelaskan arti tiap kolom yang kamu pakai. Tanda `&` kemungkinan menandai salinan. Jika ada arti yang tidak pasti, tanyakan dan jangan menebak.

### A3. Manifest BUSI

Buat `data/manifests/manifest_busi.csv`, satu baris per gambar untuk 780 gambar:

| Kolom | Isi |
|---|---|
| `image_id` | Contoh: `benign_0001` |
| `path`, `sha256` | Path relatif dan checksum |
| `label` | benign, malignant, atau normal, dari folder asli |
| `file_number` | Nomor di nama file |
| `width`, `height`, `mode` | Ukuran dan format |
| `mask_paths`, `n_masks` | Satu gambar bisa punya beberapa mask |
| `is_duplicate`, `is_axilla`, `is_needle`, `is_label_conflict` | Dari daftar masalah |
| `removal_reason` | Satu alasan utama jika gambar dibuang: duplicate, axilla, needle, atau label_conflict |
| `has_annotation` | Ada teks atau garis ukur, dari daftar masalah |
| `is_raw` | Benar untuk semua gambar jinak dan ganas |
| `is_clean` | Benar untuk gambar jinak dan ganas yang tersisa setelah pembersihan |

### A4. Verifikasi jumlah

Bandingkan dengan tabel ini dan tampilkan nilai harapan, nilai aktual, dan selisihnya. Kolom Dobel sampai Label bertentangan adalah jumlah gambar yang **dibuang**, satu alasan per gambar, jadi cocokkan dengan `removal_reason`:

| Kelas | Asli | Dobel | Ketiak | Jarum | Label bertentangan | `is_clean` | Bersih tanpa teks |
|---|---|---|---|---|---|---|---|
| Jinak | 437 | 103 | 28 | 0 | 10 | 296 | 205 |
| Ganas | 210 | 22 | 15 | 5 | 7 | 161 | 127 |
| Normal | 133 | | | | | tidak dipakai | |

Total `is_raw` harus 647 dan total `is_clean` harus 457. Jika ada yang berbeda, tulis daftar `image_id` yang menjadi penyebab, lalu berhenti. Jangan mengubah aturan supaya cocok.

Periksa juga apakah tiap kumpulan salinan masih menyisakan satu gambar di `is_clean`. Laporkan jumlah kumpulan yang tidak menyisakan satu pun.

Lalu periksa: gambar tanpa mask, ukuran mask yang berbeda dari gambarnya, dan file rusak.

### A5. Cari kembaran tambahan

Cari di 647 gambar mentah **tanpa memakai label**:

1. Pasangan salinan dari daftar masalah.
2. Checksum yang sama.
3. Perceptual hash yang mirip.
4. Cosine similarity dari embedding ResNet-18 ImageNet yang dibekukan. Ini hanya ekstraksi fitur, bukan training.

Simpan `data/manifests/pair_candidates.csv` dengan kolom `pair_id`, `image_id_a`, `image_id_b`, `source`, `hash_distance`, `cosine`, dan `decision`.

- Pasangan dari sumber 1 dan 2 langsung diisi `decision = same`.
- Untuk sumber 3 dan 4, ambil 200 pasangan paling mirip yang belum tercatat. Kosongkan `decision`.
- Buat lembar gambar berdampingan di `results/phase_1/pair_sheets/` untuk 200 pasangan itu. Tulis hanya `pair_id`, jangan `image_id`, supaya saya tidak melihat labelnya.
- Buat `data/manifests/pair_review.csv` yang hanya berisi `pair_id`, `decision` (kosong), dan `note`. Ini file yang saya isi.

### A6. Catat data luar

Untuk BrEaST dan BUS-BRA, buat `data/manifests/external_<nama>.json` berisi:

- jumlah gambar, pasien, dan kelas
- checksum tiap file dan checksum gabungan
- rentang ukuran gambar, format, dan ada tidaknya kanal transparan
- nama kolom ID pasien, jika ada

Harapan: BrEaST 256 gambar (154 jinak, 98 ganas, 4 normal). BUS-BRA 1.875 gambar dari 1.064 pasien (722 jinak, 342 ganas, dihitung per pasien). Periksa juga apakah ada pasien BUS-BRA dengan dua label.

Jangan menampilkan gambarnya, menghitung fitur, atau membandingkan apa pun dengan label. Jika salah satu dataset belum ada, tulis "belum tersedia" dan lanjutkan.

**Khusus BUS-BRA:** buat satu lembar berisi 50 gambar acak tanpa label di `results/phase_1/busbra_overlay_check.png`. Saya sendiri yang akan memeriksa apakah ada teks atau garis ukur. Jangan membuka lembar itu.

### Berhenti

Commit, lalu tulis laporan sesuai format di `CLAUDE.md`. Tunggu saya melakukan tiga hal:

1. Mengisi `decision` di `pair_review.csv` dengan `same` atau `different`.
2. Memeriksa 50 gambar BUS-BRA.
3. Memindahkan `data/external/` ke luar jangkauanmu.

## Bagian B

Mulai hanya setelah saya menulis **"lanjut Bagian B"**.

### B1. Kelompok

Pastikan semua `decision` di `pair_review.csv` terisi dan `data/external/` sudah kosong. Salin keputusannya ke `pair_candidates.csv`. Gabungkan semua pasangan `same`, termasuk yang terhubung lewat gambar lain. Simpan `data/manifests/groups.csv` dengan kolom `image_id` dan `group_id`. Gambar tanpa kembaran menjadi kelompok sendiri.

Laporkan:

- sebaran ukuran kelompok
- jumlah gambar bersih yang masih satu kelompok dengan gambar bersih lain
- **jumlah gambar bersih yang punya kembaran di data mentah**. Jika kurang dari 20, berhenti, karena H1 perlu dibahas ulang
- kelompok yang berisi dua label
- kelompok yang lebih besar dari 10% gambar. Jika ada, berhenti

### B2. Split

Buat `data/manifests/splits.csv` untuk 647 gambar mentah dengan kolom `image_id`, `group_id`, `label`, `is_clean`, `has_annotation`, `fold_primary`, dan `fold_block`.

- **`fold_primary`:** 5 fold per kelompok, distratifikasi menurut kelas, `is_clean`, dan `has_annotation`.
- **`fold_block`:** sama, tetapi 10 nomor file berurutan di kelas yang sama juga selalu bersama. Gabungkan blok dan kelompok yang bersentuhan. Jika satu gabungan melebihi 10% gambar, laporkan dan jangan memaksakan split ini.

Coba seed split 0, 1, 2, dan seterusnya sampai 99. Pakai seed pertama yang memenuhi syarat ini pada 457 gambar bersih:

- 82–101 gambar per fold
- proporsi ganas per fold 32–38%
- proporsi gambar dengan teks per fold 22–33%

Untuk `fold_block`, syarat ini boleh meleset. Pakai seed dengan selisih terkecil dan laporkan. Jika `fold_primary` tidak memenuhi syarat sampai seed 99, berhenti dan laporkan yang terdekat.

### B3. Tes

Tulis tes `pytest` yang memastikan:

1. Jumlah gambar sesuai tabel A4.
2. `image_id` unik dan semua file ada dengan checksum yang cocok.
3. Tidak ada `group_id` di dua fold, untuk kedua jenis split.
4. Setiap gambar mentah punya tepat satu `fold_primary`.
5. Tidak ada gambar normal di `splits.csv`.
6. Menjalankan ulang pembuatan split menghasilkan file yang identik.
7. Fungsi pembaca data luar gagal jika `FREEZE.json` tidak ada.

### B4. Laporan akhir

Tulis `results/phase_1/REPORT.md` sesuai format di `CLAUDE.md`. Sertakan tabel per fold: jumlah gambar mentah, gambar bersih, jinak, ganas, dan gambar dengan teks. Tempel output `pytest` apa adanya.

Commit, tampilkan hash-nya, lalu **berhenti**. Jangan memulai Phase 2.
