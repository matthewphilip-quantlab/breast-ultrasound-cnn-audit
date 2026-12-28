# Phase 1/7: Data dan split (Bagian A)

**Untuk apa:** memastikan data yang dipakai benar, dan menyiapkan daftar gambar kembar untuk diperiksa Philip sebelum split dibuat.

**Status:** Bagian A selesai, kecuali BUS-BRA yang belum tersedia. Berhenti di sini. Belum ada model yang dilatih, belum ada split, dan tidak ada yang di-push.

## Kriteria lulus

| Kriteria Phase 1 | Hasil | Bukti |
|---|---|---|
| Jumlah gambar cocok dengan PRD | Lulus | 17 hitungan, semua selisih 0 (`count_check.csv`) |
| Tidak ada kelompok di dua fold | Belum bisa dinilai | Dikerjakan di Bagian B |
| Data luar sudah dipindahkan | Belum | Tugas Philip. BrEaST masih ada di `data/external/breast/` |

## Output mentah

### Pemindahan data

Checksum keempat file sama sebelum dan sesudah dipindahkan. `Data Download` sudah kosong.

| File | SHA-256 |
|---|---|
| `Dataset_BUSI.zip` | `b2ce09f6063a31a73f628b6a6ee1245187cbaec225e93e563735691d68654de7` |
| `dataset_comment_list.csv` | `e3c2abc0ce027401dc717bf8a7ec76442e30c3cda2df32a0bc8aa197ff1c74a4` |
| `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` | `c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355` |
| `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` | `89a8874496a6f1f93960390b963f7369b90f7e72ee08a738f2d17e37f5eff8bf` |

### A2. Daftar masalah BUSI

587 baris, pemisah `;`, 4 kolom. Ke-780 gambar muncul tepat satu kali.

| Kolom | Arti | Dasar |
|---|---|---|
| `ID` | Nomor urut 1–780 (jinak 1–437, ganas 438–647, normal 648–780) | Ditulis di makalah |
| `Filename` | Nama file asli. `&` memisahkan kemunculan lain dari gambar yang sama | Ditulis di makalah |
| `Objection` | `axilla`, `needle`, atau `multiclass` (gambar sama di dua kelas) | Cocok dengan Tabel 3 makalah |
| `Annotation` | `text`, `overlay`, `measurement`, `doppler`, `pictogram`. Berlaku untuk semua salinan di baris itu | Cocok persis dengan Tabel 2 makalah |

10 baris pertama:

```
ID;Filename;Objection;Annotation
{1&318};{benign (1)&benign (318)};;text
{2&319};{benign (2)&benign (319)};;overlay
{3&320};{benign (3)&benign (320)};;text
{4&321};{benign (4)&benign (321)};;text
{5&322};{benign (5)&benign (322)};;measurement
{6&323};{benign (6)&benign (323)};;measurement&doppler
{7&324};{benign (7)&benign (324)};;
{8&325};{benign (8)&benign (325)};;
{9&326};{benign (9)&benign (326)};;measurement
{10&327};{benign (10)&benign (327)};;
```

Sumber: Pawłowska dkk. (2023), https://doi.org/10.1016/j.dib.2023.109247, dibaca lewat PubMed.

### A4. Jumlah gambar

```
    label            quantity  expected  actual  difference
   benign            original       437     437           0
   benign           duplicate       103     103           0
   benign              axilla        28      28           0
   benign              needle         0       0           0
   benign      label_conflict        10      10           0
   benign               clean       296     296           0
   benign clean_no_annotation       205     205           0
malignant            original       210     210           0
malignant           duplicate        22      22           0
malignant              axilla        15      15           0
malignant              needle         5       5           0
malignant      label_conflict         7       7           0
malignant               clean       161     161           0
malignant clean_no_annotation       127     127           0
   normal            original       133     133           0
    total              is_raw       647     647           0
    total            is_clean       457     457           0
```

- Kumpulan salinan yang memuat gambar jinak atau ganas: 126. Yang tidak menyisakan satu pun gambar bersih: **24**, yaitu 16 ketiak dan 8 label bertentangan. Semuanya memang dibuang karena keberatan itu.
- Gambar tanpa mask: 0. Ukuran mask berbeda: 0. File rusak: 0.
- 17 gambar punya lebih dari satu mask. Semua gambar berformat RGB.

### A5. Pasangan kembar

| Sumber | Pasangan | `decision` |
|---|---|---|
| Daftar masalah | 195 | `same` |
| Checksum sama (sudah termasuk di atas) | 1 | `same` |
| Perceptual hash lebih kuat | 106 | kosong |
| Embedding lebih kuat | 94 | kosong |

- Pencarian dijalankan dua kali dan menghasilkan 43 file yang identik.
- Uji kepekaan: 188 dari 195 pasangan yang sudah diketahui berada di dalam batas kemiripan 200 pasangan itu. Tujuh sisanya lebih rendah, jadi cara ini bisa melewatkan sebagian kecil kembaran.

### A6. Data luar

| | BrEaST | BUS-BRA |
|---|---|---|
| Status | Tercatat, cocok dengan harapan | **Belum tersedia** |
| Gambar | 256 (154 jinak, 98 ganas, 4 normal), 266 mask | |
| ID | `CaseID`, 256 nilai unik | |
| Ukuran | Lebar 363–1024, tinggi 289–618 | |
| Format | PNG, semuanya RGBA (punya kanal transparan) | |
| Checksum gabungan | `00e91e8e0e1a5ca088c30cab8bf43e69bc950f5c600900c1a869d73ed8747ada` | |

Yang dibaca dari gambar BrEaST hanya header dan checksum. Tidak ada gambar yang ditampilkan.
Pemeriksaan pasien BUS-BRA dengan dua label dan lembar `busbra_overlay_check.png` tertunda.

### pytest

```
..................                                                       [100%]
18 passed in 1.11s
```

## Yang tidak sesuai harapan

1. `benign_0433` dan `malignant_0145` adalah file yang identik sampai ke byte, tetapi labelnya berbeda. Keduanya sudah dibuang sebagai label bertentangan.
2. Makalah tidak menyebutkan salinan mana yang harus disimpan.
3. Sebagian pasangan kandidat tampak seperti benjolan yang sama dari sudut atau waktu berbeda, bukan salinan gambar. Contohnya P0196 dan P0200. PRD mendefinisikan kembaran sebagai "salinan atau gambar yang hampir identik", jadi kasus seperti ini belum jelas aturannya.

Hitungan awal dari daftar masalah saja: 102 gambar bersih punya kembaran di data mentah, di atas batas 20 untuk H1. Angka resminya dihitung di Bagian B.

## Butuh keputusan Philip

1. **Arti `same`:** apakah gambar berbeda dari benjolan yang tampak sama diisi `same`? Saran: ya, karena memisahkannya ke dua fold tetap bisa membocorkan informasi. Ini memperluas definisi di PRD, jadi perlu dicatat di `DECISIONS.md`.
2. **Salinan yang disimpan:** sementara dipakai file dengan nomor terkecil. Jumlah gambar tidak terpengaruh.
3. **Pemilihan 200 pasangan:** sementara dipakai peringkat terbaik dari dua ukuran kemiripan.

Tugas sebelum Bagian B:

1. Isi `decision` di `data/manifests/pair_review.csv` dengan `same` atau `different`. Gambarnya ada di `results/phase_1/pair_sheets/` (40 lembar, 5 pasangan per lembar). Jangan membuka `pair_candidates.csv` dulu, karena `image_id` di sana memperlihatkan label.
2. Taruh BUS-BRA di `data/external/busbra/` supaya A6 bisa diselesaikan, lalu periksa lembar 50 gambarnya.
3. Setelah itu, pindahkan isi `data/external/` ke luar jangkauan Claude Code.

## Commit

| Hash | Isi |
|---|---|
| `896537f` | Struktur repo dan aturan proyek |
| `400afcc` | Manifest BUSI dan verifikasi jumlah |
| `da72223` | Pasangan kembar dan formulir pemeriksaan |
| `5b03e8e` | Catatan BrEaST dan status BUS-BRA |

Laporan ini masuk di commit sesudahnya.
