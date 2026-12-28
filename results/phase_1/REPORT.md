# Phase 1/7: Data dan split

**Untuk apa:** memastikan data yang dipakai benar, lalu membagi BUSI menjadi 5 fold tanpa kembaran yang diketahui menyeberang dari gambar uji ke data latih.

**Status:** selesai (Bagian A dan B). Belum ada model yang dilatih dan tidak ada yang di-push. Phase 2 belum dimulai.

## Kriteria lulus

| Kriteria Phase 1 | Hasil | Bukti |
|---|---|---|
| Jumlah gambar cocok dengan PRD | Lulus | 17 hitungan, semua selisih 0 (`count_check.csv`) |
| Tidak ada kelompok di dua fold | Lulus | `test_no_group_is_in_two_folds` |
| Data luar sudah dipindahkan | Lulus | Dipindahkan oleh Philip. `data/external/` kosong |

| Syarat tambahan Bagian B | Hasil | Bukti |
|---|---|---|
| Fold seimbang, seed 0–99 | Lulus | Seed 1. Seed 0 tidak memenuhi syarat |
| Minimal 250 gambar bersih untuk melatih | Lulus | Terkecil 283, di fold 2 |
| Tidak ada pasangan pasti, ragu, atau nomor berdekatan antara gambar uji dan data latih | Lulus | 3 tes di `test_splits.py` |
| Hasil identik saat dijalankan ulang | Lulus | `test_rebuild_is_identical` dan `test_merging_again_changes_nothing` |
| Pembaca data luar gagal tanpa `FREEZE.json` | Lulus | `src/data/external.py`. Skrip pencatat Phase 1 juga dikunci |

## Output mentah

### Bagian B

#### B1. Jawaban Claude dan Philip

Baris = jawaban Claude, kolom = jawaban Philip. Semua 137 pasangan dihitung (`review_agreement.csv`).

| Gelombang | Claude | copy | lesion | unsure | different |
|---|---|---|---|---|---|
| 1 | copy | 0 | 0 | 0 | 0 |
| 1 | lesion | 7 | 20 | 7 | 0 |
| 1 | unsure | 2 | 10 | 8 | 2 |
| 1 | different | 0 | 1 | 16 | 13 |
| 2 | copy | 0 | 0 | 0 | 0 |
| 2 | lesion | 0 | 8 | 6 | 0 |
| 2 | unsure | 0 | 4 | 11 | 2 |
| 2 | different | 1 | 2 | 9 | 8 |

Persentase kesamaan tanpa P0196, P0200, dan P0278:

| Gelombang | Pasangan | Sama pada `same`/`different` | Sama persis di 4 pilihan |
|---|---|---|---|
| 1 | 83 | 64 (77,1%) | 38 (45,8%) |
| 2 | 51 | 37 (72,5%) | 27 (52,9%) |
| Total | 134 | 101 (75,4%) | 65 (48,5%) |

- Aturan "2 atau lebih" terpenuhi: 17 dari 30 di gelombang 1 dan 12 dari 20 di gelombang 2. Dari 29 pasangan itu, 25 dijawab `unsure` dan 4 dijawab `copy` atau `lesion`.
- Status pasangan: 250 pasti, 270 ragu (57 `unsure` dan 213 belum diperiksa), 25 beda.
- Persentase ini bukan akurasi Claude pada semua pasangan, karena hampir semua pasangan `same` diperiksa tetapi `different` hanya sampel.

#### B2. Kelompok

- 61 kelompok. Yang terbesar `benign_block_20` dengan 23 gambar (3,6% dari 647), di bawah batas 10%.
- **141 gambar bersih punya kembaran pasti**, jauh di atas batas 20 untuk H1. Dari daftar masalah 102 gambar, dari jawaban Philip 47. Sebagian gambar masuk keduanya.

#### B3. Tabel per fold

Gambar uji adalah gambar bersih di fold itu.

| Fold | Gambar uji | Jinak | Ganas | Bertulisan |
|---|---|---|---|---|
| 0 | 86 | 55 | 31 (36,0%) | 28 (32,6%) |
| 1 | 96 | 65 | 31 (32,3%) | 24 (25,0%) |
| 2 | 97 | 62 | 35 (36,1%) | 25 (25,8%) |
| 3 | 85 | 56 | 29 (34,1%) | 24 (28,2%) |
| 4 | 93 | 58 | 35 (37,6%) | 24 (25,8%) |

Data latih sebelum dan sesudah pengecualian:

| Fold | Mentah sebelum | Mentah sesudah | Bersih sebelum | Bersih sesudah | Ganas bersih sesudah |
|---|---|---|---|---|---|
| 0 | 522 | 431 | 371 | 313 | 102 |
| 1 | 513 | 404 | 361 | 291 | 105 |
| 2 | 515 | 416 | 360 | 283 | 87 |
| 3 | 518 | 435 | 372 | 316 | 105 |
| 4 | 520 | 420 | 364 | 300 | 95 |

Semua fold berada di dalam perkiraan Philip (280–320 bersih, 400–435 mentah).

`purge.csv` berisi 482 baris. Sebanyak 233 baris dikeluarkan hanya karena pasangan ragu, dan baris inilah yang dikembalikan di tes sensitivitas yang baru.

#### B4. Pasangan pasti yang labelnya berbeda

Ada 13 pasangan:

| Sumber | Pasangan |
|---|---|
| Daftar masalah (9) | P0028, P0048, P0071, P0073, P0148, P0149, P0152, P0155, P0156 |
| Jawaban Philip (4) | P0214, P0230, P0277, P0476 |

Hanya dua yang memuat gambar bersih: P0214 (`benign_0435` dan `malignant_0145`) dan P0476 (`benign_0179` dan `malignant_0009`). Gambar `malignant` di kedua pasangan itu sudah dibuang saat pembersihan.

#### pytest

```
..........................................................               [100%]
58 passed in 7.01s
```

### Bagian A

#### Pemindahan data

Checksum keempat file sama sebelum dan sesudah dipindahkan. `Data Download` sudah kosong.

| File | SHA-256 |
|---|---|
| `Dataset_BUSI.zip` | `b2ce09f6063a31a73f628b6a6ee1245187cbaec225e93e563735691d68654de7` |
| `dataset_comment_list.csv` | `e3c2abc0ce027401dc717bf8a7ec76442e30c3cda2df32a0bc8aa197ff1c74a4` |
| `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` | `c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355` |
| `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` | `89a8874496a6f1f93960390b963f7369b90f7e72ee08a738f2d17e37f5eff8bf` |

#### A2. Daftar masalah BUSI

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

#### A4. Jumlah gambar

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

#### A5. Pasangan kembar

| Sumber | Pasangan | `decision` |
|---|---|---|
| Daftar masalah | 195 | `same` |
| Checksum sama (sudah termasuk di atas) | 1 | `same` |
| Perceptual hash lebih kuat | 106 | kosong |
| Embedding lebih kuat | 94 | kosong |

- Pencarian dijalankan dua kali dan menghasilkan 43 file yang identik.
- Uji kepekaan: 188 dari 195 pasangan yang sudah diketahui berada di dalam batas kemiripan 200 pasangan itu. Tujuh sisanya lebih rendah, jadi cara ini bisa melewatkan sebagian kecil kembaran.

#### A5b. Penilaian 200 pasangan gelombang 1 oleh Claude

Philip memutuskan memakai jalan tengah: Claude menilai dulu, lalu Philip memeriksa sebagian. Jawaban Claude ada di `data/manifests/pair_review_ai.csv` dan tidak dipakai untuk menentukan status pasangan.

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
5. 114 pasangan `different` tidak diperiksa Philip. Semuanya sekarang diperlakukan sebagai ragu dan dikeluarkan dari data latih.
6. Philip memeriksa tanpa melihat jawaban Claude, tetapi tahu bahwa sebagian besar pasangan di daftar itu dijawab `same`.
7. Versi laporan sebelumnya menyebut dua `pair_id` sebagai contoh. Sebutan itu sudah dihapus, tetapi masih ada di riwayat git.

#### A5c. Kandidat gelombang 2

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
3. Kandidat bernomor file berdekatan lebih sering dijawab `same` (17 dari 50) daripada kandidat dengan korelasi tertinggi (14 dari 100). Pada `adjacent_file`, `same` juga tidak berkurang di korelasi yang lebih rendah: 8 dari 25 teratas dan 9 dari 25 terbawah. Jadi kembaran di bawah batas korelasi masih mungkin ada. Sesuai keputusan Philip tidak ada gelombang 3, dan sisa risiko ini dikurangi dengan kelompok blok dan aturan nomor berdekatan di Bagian B.
4. 99 pasangan `different` gelombang 2 tidak diperiksa Philip. Semuanya juga diperlakukan sebagai ragu.

#### A6. Data luar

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

## Yang tidak sesuai harapan

1. **Skenario A bisa memasukkan gambar uji ke data latih.** Ada 30 gambar uji yang kembaran pastinya juga gambar uji di fold yang sama. Dengan definisi A yang sekarang, kembaran itu ikut dilatih dan juga ikut dinilai. Untuk 15 dari 30 gambar itu, semua kembarannya seperti ini.
2. **Kembaran berantai tidak dikeluarkan.** Jika A kembar dengan B dan B kembar dengan C, tetapi A–C tidak tercatat, C bisa tetap di data latih saat A diuji. Ini terjadi pada 29 baris (gabungan fold dan gambar). Desainnya memang hanya mengeluarkan pasangan langsung.
3. Philip lebih sering ragu daripada Claude: 25 dari 50 sampel yang dijawab `different` oleh Claude dijawab `unsure` oleh Philip.
4. Proporsi gambar bertulisan di fold 0 adalah 32,6%, dekat dengan batas atas 33%.
5. `benign_0433` dan `malignant_0145` adalah file yang identik sampai ke byte, tetapi labelnya berbeda. Keduanya sudah dibuang sebagai label bertentangan.
6. Makalah tidak menyebutkan salinan mana yang harus disimpan.
7. 49 dari 50 sampel BUS-BRA memuat teks atau garis ukur. Di BUSI bersih, 125 dari 457 gambar.

**Pilihan Claude yang tidak disebut di instruksi** (tercatat di `DECISIONS.md`):

- Pasangan milik salinan gambar uji juga dihitung. Akibatnya 17 baris lebih banyak dikeluarkan daripada jika hanya pasangan langsung yang dihitung.
- Algoritma pembagian fold ditulis sendiri, karena scikit-learn belum ada di `requirements.txt`.

## Butuh keputusan Philip

1. **Skenario A:** apakah kembaran yang juga gambar uji di fold yang sama ikut ditambahkan? Saran Claude: tidak, supaya A mengukur kebocoran dari kembaran dan bukan dari gambar uji itu sendiri. Akibatnya, 15 gambar uji tidak lagi punya kembaran di A. Perlu diputuskan sebelum PRD dikunci.
2. **`PHASES.md`, Phase 4** masih menyebut "split blok", padahal tes itu sudah diganti. File ini tidak diubah karena tidak diminta.
3. **Teks di BUS-BRA:** dampaknya terhadap H2 masih menunggu keputusan dari Bagian A.

## Commit

| Hash | Isi |
|---|---|
| `f2af691` | Jawaban digabung, lalu kelompok, split, daftar pengecualian, dan tes |
| `e4a9472` | Pembaruan `PRD.md` dan `CLAUDE.md` |
| `976d683` | Hitungan kasus yang belum tertutup aturan pasangan |

Commit Bagian A: `896537f` sampai `3239d34`. Laporan ini masuk di commit sesudahnya.
