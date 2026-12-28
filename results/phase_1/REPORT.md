# Phase 1/7: Data dan split (Bagian A)

**Untuk apa:** memastikan data yang dipakai benar, dan menyiapkan daftar gambar kembar untuk diperiksa Philip sebelum split dibuat.

**Status:** Bagian A selesai, termasuk BUS-BRA dan kandidat gelombang 2. Berhenti di sini dan menunggu Philip memeriksa 137 pasangan. Belum ada model yang dilatih, belum ada split, dan tidak ada yang di-push.

## Kriteria lulus

| Kriteria Phase 1 | Hasil | Bukti |
|---|---|---|
| Jumlah gambar cocok dengan PRD | Lulus | 17 hitungan, semua selisih 0 (`count_check.csv`) |
| Tidak ada kelompok di dua fold | Belum bisa dinilai | Dikerjakan di Bagian B |
| Data luar sudah dipindahkan | Lulus | Dipindahkan oleh Philip. `data/external/` kosong |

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

### A5b. Penilaian 200 pasangan gelombang 1 oleh Claude

Philip memutuskan memakai jalan tengah: Claude menilai dulu, lalu Philip memeriksa sebagian. Jawaban Claude ada di `data/manifests/pair_review_ai.csv` dan belum digabungkan ke mana pun.

| Jawaban akhir Claude | Pasangan |
|---|---|
| same / copy | 0 |
| same / lesion | 34 |
| same / unsure | 22 |
| different | 144 |

- Penilaian ulang 40 pasangan acak: 37 konsisten. Tiga yang berubah semuanya dari `unsure` menjadi `different`, dan tetap dicatat `unsure`.
- Dari gelombang ini Philip memeriksa 86 pasangan, yaitu 56 `same` dan 30 `different` acak.
- Jawaban mentah tiap putaran ada di `results/phase_1/ai_review/`.

**Keterbatasan penilaian ini**

1. Penilai pertama adalah model AI, bukan ahli radiologi.
2. Penilaian ulang dilakukan di sesi yang sama, jadi Claude masih bisa mengingat gambar dan jawaban pertamanya. Angka 37 dari 40 kemungkinan terlalu bagus.
3. Penilaian tidak sepenuhnya buta. Sebelum penilaian, Claude sudah melihat dua lembar pasangan (10 pasangan) dan beberapa pasangan saat menguji alat bantu.
4. Banyak gambar muncul di beberapa pasangan, jadi jawabannya tidak saling bebas.
5. 114 pasangan `different` tidak diperiksa Philip. Kesalahan di sana bisa membuat kembaran menyeberang fold.
6. Philip memeriksa tanpa melihat jawaban Claude, tetapi tahu bahwa sebagian besar pasangan di daftar itu dijawab `same`.
7. Versi laporan sebelumnya menyebut dua `pair_id` sebagai contoh. Sebutan itu sudah dihapus, tetapi masih ada di riwayat git.

### A5c. Kandidat gelombang 2

Audit menemukan pasangan benjolan sama yang tidak masuk daftar 200, jadi Philip meminta 150 kandidat baru. Ukurannya korelasi piksel grayscale 32x32 tanpa padding, dikurangi rata-ratanya.

| Sumber | Pasangan | Rentang korelasi | Dijawab `same` oleh Claude |
|---|---|---|---|
| Korelasi tertinggi (`pixel_correlation`) | 100 | 0,897–0,965 | 14 |
| Sekelas, selisih nomor file 1–2 (`adjacent_file`) | 50 | 0,814–0,894 | 17 |

| Jawaban akhir Claude | Pasangan |
|---|---|
| same / copy | 0 |
| same / lesion | 14 |
| same / unsure | 17 |
| different | 119 |

- `pair_id` baru adalah P0396–P0545, dibagikan acak. P0001–P0395 tidak berubah, dan ini dijaga oleh tes.
- Penilaian ulang 30 pasangan acak: 29 konsisten. Satu berubah dari `different` menjadi `unsure`, dan dicatat `unsure`.
- `find_pairs.py` sekarang menolak berjalan jika gelombang 2 sudah ada, supaya kandidat dan formulir tidak tertimpa.
- **Daftar periksa Philip: 137 pasangan**, yaitu 86 dari gelombang 1, 31 `same` gelombang 2, dan 20 `different` acak gelombang 2. Urutannya diacak menjadi satu (`data/manifests/pair_audit.csv`).

**Keterbatasan gelombang 2**

1. Keterbatasan 1, 2, 4, dan 6 di atas juga berlaku. Sebagian gambar muncul berulang kali: 150 pasangan itu hanya memuat 123 gambar, dan satu gambar muncul di 20 pasangan. Gambar yang berulang bisa dikenali, jadi penilaiannya tidak saling bebas.
2. Lima puluh pasangan `adjacent_file` dipilih memakai kelas. Label tidak ditampilkan saat penilaian.
3. Kandidat bernomor file berdekatan lebih sering dijawab `same` (17 dari 50) daripada kandidat dengan korelasi tertinggi (14 dari 100). Pada `adjacent_file`, `same` juga tidak berkurang di korelasi yang lebih rendah: 8 dari 25 teratas dan 9 dari 25 terbawah. Jadi kembaran di bawah batas korelasi masih mungkin ada. Sesuai keputusan Philip tidak ada gelombang 3, dan sisa risiko ini diuji dengan split blok.
4. 99 pasangan `different` gelombang 2 tidak diperiksa Philip, kecuali aturan 2 dari 20 terpenuhi.

### A6. Data luar

| | BrEaST | BUS-BRA |
|---|---|---|
| Status | Cocok dengan harapan | Cocok dengan harapan |
| Gambar | 256, dengan 266 mask | 1.875, dengan 1.875 mask |
| Pasien | 256 nilai `CaseID` unik | 1.064 nilai `Case` unik |
| Kelas | 154 jinak, 98 ganas, 4 normal | Per pasien: 722 jinak, 342 ganas. Per gambar: 1.268 jinak, 607 ganas |
| Pasien dengan dua label | Tidak berlaku | 0 |
| Gambar per pasien | 1 | 253 pasien punya 1, 811 pasien punya 2 |
| Ukuran | Lebar 363–1024, tinggi 289–618 | Lebar 240–579, tinggi 268–478 |
| Format | PNG, semuanya RGBA (punya kanal transparan) | PNG, semuanya grayscale, tanpa kanal transparan |
| Checksum gabungan | `00e91e8e0e1a5ca088c30cab8bf43e69bc950f5c600900c1a869d73ed8747ada` | `f9ce8d714c8a3c7ca923d26f82a7f93ab7612cf6b32c652c1d851eeef748ae49` |

- Checksum `BUSBRA.zip`: `ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff`.
- Nama gambar BUS-BRA cocok dengan tabelnya, dan tiap gambar punya satu mask.
- **Teks atau garis ukur di BUS-BRA:** Philip memeriksa lembar 50 gambar acak. Hasilnya 49 dari 50 memuat teks atau garis ukur. Lembar itu sudah dipindahkan oleh Philip.
- Yang dibaca dari gambar hanya header dan checksum. Pengecualiannya 50 gambar acak BUS-BRA (seed 0) untuk `busbra_overlay_check.png`. Lembar itu tidak dibuka oleh Claude dan tidak masuk git. Skripnya diuji dengan gambar buatan.

### pytest

```
........................................                                 [100%]
40 passed in 6.32s
```

## Yang tidak sesuai harapan

1. `benign_0433` dan `malignant_0145` adalah file yang identik sampai ke byte, tetapi labelnya berbeda. Keduanya sudah dibuang sebagai label bertentangan.
2. Makalah tidak menyebutkan salinan mana yang harus disimpan.
3. Sebagian pasangan kandidat tampak seperti benjolan yang sama dari sudut atau waktu berbeda, bukan salinan gambar. Philip memutuskan kasus seperti ini dihitung `same`, dan definisi di PRD sudah diperluas.
4. Pencarian gelombang 1 melewatkan pasangan benjolan yang sama. Gelombang 2 menambah 150 kandidat (bagian A5c).
5. 49 dari 50 sampel BUS-BRA memuat teks atau garis ukur. Ini termasuk syarat berhenti dan bertanya di `PHASES.md`. Sebagai pembanding, di BUSI bersih ada 125 dari 457 gambar.

Hitungan awal dari daftar masalah saja: 102 gambar bersih punya kembaran di data mentah, di atas batas 20 untuk H1. Angka resminya dihitung di Bagian B.

## Butuh keputusan Philip

Dampak teks dan garis ukur di BUS-BRA terhadap H2. Philip sedang memutuskannya, jadi PRD belum diubah.

Tugas sebelum Bagian B:

1. Periksa 137 pasangan dengan alat bantu (`python3 -m src.data.review_pairs`). Sebelum selesai, jangan membuka `pair_review_ai.csv`, `pair_review_ai_wave2.csv`, atau `results/phase_1/ai_review/`.
2. Setelah itu dua aturan di `DECISIONS.md` diterapkan: 2 dari 30 (gelombang 1) dan 2 dari 20 (gelombang 2).

## Commit

| Hash | Isi |
|---|---|
| `896537f` | Struktur repo dan aturan proyek |
| `400afcc` | Manifest BUSI dan verifikasi jumlah |
| `da72223` | Pasangan kembar dan formulir pemeriksaan |
| `5b03e8e` | Catatan BrEaST dan status BUS-BRA |
| `29d6d16` | Definisi kembaran diperluas dan kolom `pair_type` |
| `910d81b` | Persetujuan aturan `is_duplicate` |
| `f1d079f` | Catatan BUS-BRA dan lembar 50 gambar |
| `970a884` | Alat bantu pemeriksaan pasangan |
| `e43fbba` | Penilaian 200 pasangan dan daftar periksa |
| `0e3b696` | Aturan jika jawaban berbeda dan aturan 2 dari 30 |

Gelombang 2 dan pembaruan laporan ini masuk di commit sesudahnya.
