# Phase 5/7: Uji H3 dan teks, bagian B (training dan analisis)

**Untuk apa:** mengukur apakah gambar di luar benjolan memuat informasi tentang kelasnya, dan apakah teks serta garis ukur mengubah skor model.

**Status:** selesai. Tidak ada yang di-push, dan Phase 6 belum dimulai. Laporan bagian A ada di bawah, tidak diubah. Kedua lembar contohnya sudah disetujui Philip (`DECISIONS.md`, 2026-12-30 22:03).

## Jawaban singkat

1. **H3: ada informasi di luar benjolan.** K − M = 0,224 (CI 0,161 sampai 0,285). K+ − M+ juga di atas 0, yaitu 0,203 (0,146 sampai 0,261). Menurut tabel PRD, dugaan jalan pintas lebih kuat, **tetapi belum terbukti**. Sebagian informasi itu bisa sah secara klinis.
2. **Teks: model C terpengaruh coretan buatan.** Logit rata-rata turun 2,57 (CI −2,98 sampai −2,16). Pada threshold Phase 3, sensitivity turun dari 96,1% ke 74,0%: 28 dari 127 gambar ganas yang tadinya benar menjadi salah.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Ukuran kotak sama di semua gambar | Lulus di bagian A | Lihat bagian A |
| Contoh tiap versi diperiksa Philip | Lulus | `DECISIONS.md`, 2026-12-30 22:03 |
| Gambar uji sama di kelima versi | Lulus | `test_all_versions_were_scored_on_the_same_test_images` |
| Data latih tanpa gambar uji atau purge | Lulus | `tests/test_h3_training.py`, `test_every_model_used_the_planned_images_and_settings` |
| Prediksi model C pada gambar asli sama dengan Phase 3 | Lulus setelah satu perbaikan | Selisih terbesar 0,0 (`run_info.json`). Lihat "Yang tidak sesuai harapan", poin 1 |
| Kode, konfigurasi, dan checksum bobot di-commit sebelum skor | Lulus | `test_code_and_checksums_were_committed_before_the_scores` |
| Waktu training di bawah 6 jam | Lulus | Perkiraan 1,44 jam (`checks.json`) |
| Seed yang sama memberi bobot yang sama | Lulus | K fold 0 seed 0 dilatih dua kali, bobotnya identik (`checks.json`) |

## Hasil H3

AUROC per fold dari rata-rata logit 3 seed, lalu dirata-ratakan. CI 95% dari 2.000 bootstrap kelompok.

| Versi | 364 gambar | 259 gambar tanpa teks |
|---|---|---|
| F, utuh | 0,942 (0,901–0,969) | 0,963 (0,929–0,986) |
| K, benjolan ditutup | 0,820 (0,776–0,859) | 0,851 (0,800–0,898) |
| K+, benjolan dan kolom di bawahnya ditutup | 0,790 (0,747–0,826) | 0,807 (0,750–0,857) |
| M, kotak saja | 0,596 (0,531–0,658) | 0,620 (0,541–0,711) |
| M+, kotak dan kolom saja | 0,588 (0,524–0,645) | 0,618 (0,546–0,692) |

| Selisih | 364 gambar | 259 gambar tanpa teks |
|---|---|---|
| **K − M (utama)** | **0,224 (0,161–0,285)** | 0,231 (0,141–0,306) |
| K+ − M+ | 0,203 (0,146–0,261) | 0,188 (0,105–0,264) |

K − M per seed, 364 gambar:

| Seed | K − M |
|---|---|
| 0 | 0,195 (0,138–0,248) |
| 1 | 0,235 (0,160–0,309) |
| 2 | 0,194 (0,134–0,251) |

Selisih per fold, 364 gambar:

| Fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| K − M | 0,321 | 0,107 | 0,185 | 0,314 | 0,194 |
| K+ − M+ | 0,379 | 0,004 | 0,214 | 0,241 | 0,175 |

**Cara membacanya:**

- Teks asli BUSI bukan satu-satunya penyebab, karena selisihnya tetap ada pada gambar tanpa teks.
- Bayangan tepat di bawah benjolan juga bukan satu-satunya penyebab, karena K+ menutup kolom itu dan selisihnya tetap ada.
- Uji ini tidak menunjukkan **apa** informasinya. Kemungkinan yang sah: jaringan di sekitar benjolan, atau tepi benjolan yang melewati mask. Kemungkinan yang tidak sah: setelan alat, atau pasien yang sama ada di data latih dan uji. BUSI tidak punya ID pasien, jadi kemungkinan terakhir tidak bisa disingkirkan.
- Letak kotak saja (M) sudah memberi AUROC sedikit di atas 0,5. Informasi ini juga ada di K, jadi sudah dikurangkan dalam K − M.

## Hasil uji teks, 332 gambar tanpa teks

### Perubahan logit: gambar bercoretan dikurangi gambar asli

Nilai negatif berarti model bergeser ke arah jinak.

| Model | Coretan | Semua (332) | Jinak (205) | Ganas (127) |
|---|---|---|---|---|
| **C** | **Keduanya (utama)** | **−2,57 (−2,98 sampai −2,16)** | −0,68 (−1,19 sampai −0,24) | −5,61 (−5,93 sampai −5,28) |
| C | Garis saja | −0,98 (−1,30 sampai −0,68) | +0,62 (0,24 sampai 0,95) | −3,56 (−3,90 sampai −3,27) |
| C | Teks saja | −1,64 (−1,83 sampai −1,46) | −1,24 (−1,49 sampai −1,01) | −2,29 (−2,56 sampai −2,02) |
| T | Keduanya | −0,92 (−1,24 sampai −0,60) | +0,90 (0,59 sampai 1,17) | −3,84 (−4,14 sampai −3,53) |
| T | Garis saja | −0,64 (−0,95 sampai −0,33) | +1,10 (0,81 sampai 1,38) | −3,45 (−3,77 sampai −3,13) |
| T | Teks saja | −0,29 (−0,34 sampai −0,25) | −0,18 (−0,23 sampai −0,13) | −0,47 (−0,53 sampai −0,41) |

### AUROC

| Model | Asli | Perubahan, keduanya | Perubahan, garis saja | Perubahan, teks saja |
|---|---|---|---|---|
| C | 0,972 | −0,033 (−0,052 sampai −0,016) | −0,028 (−0,048 sampai −0,015) | −0,003 (−0,008 sampai 0,003) |
| T | 0,966 | −0,035 (−0,060 sampai −0,019) | −0,038 (−0,065 sampai −0,021) | 0,001 (−0,001 sampai 0,004) |

### Sensitivity dan specificity pada threshold Phase 3

| Model | Gambar | Sensitivity | Specificity |
|---|---|---|---|
| C | Asli | 96,1% (122 dari 127) | 87,3% (179 dari 205) |
| C | Keduanya | 74,0% (94) | 93,7% (192) |
| C | Garis saja | 85,0% (108) | 84,9% (174) |
| C | Teks saja | 88,2% (112) | 94,6% (194) |
| T | Asli | 98,4% (125) | 79,5% (163) |
| T | Keduanya | 97,6% (124) | 68,3% (140) |
| T | Garis saja | 97,6% (124) | 66,3% (136) |
| T | Teks saja | 98,4% (125) | 80,5% (165) |

Threshold ini dipilih dari logit model C, jadi baris T dan C tidak boleh dibandingkan. Yang bisa dibaca hanya perubahan di dalam model yang sama.

**Cara membacanya:**

- **Teks saja** menggeser model C ke arah jinak di kedua kelas, dan jauh lebih sedikit menggeser model T. Selisih C − T: −1,35 (−1,53 sampai −1,18), eksploratif. Ini cocok dengan dugaan bahwa C belajar mengaitkan teks dengan jinak, karena teks di BUSI lebih sering ada pada gambar jinak (31% banding 21%). Ini belum terbukti, karena data latih T juga lebih sedikit.
- **Garis saja** menggeser kedua model dengan pola yang mirip: ganas turun, jinak naik. T tidak pernah melihat garis saat dilatih, jadi pengaruh garis tidak harus berasal dari kebiasaan di data latih. Garisnya melintasi benjolan, sehingga bisa mengganggu bentuk yang dilihat model.
- Untuk teks saja, perubahan AUROC **tidak terbukti** pada kedua model, padahal logitnya bergeser jelas. AUROC hanya melihat urutan, jadi pergeseran yang merata tidak terlihat di sana. Pada threshold tetap, pergeseran itu tetap mengubah keputusan.

## Output mentah

Jumlah gambar latih per fold, dari `weights.csv`:

| Fold | F, K, K+, M, M+ | T |
|---|---|---|
| 0 | 257 | 232 |
| 1 | 223 | 199 |
| 2 | 226 | 198 |
| 3 | 250 | 228 |
| 4 | 235 | 211 |

90 model dilatih. Semua angka di atas ada di tabel CSV dan `decision.json` di folder ini. Prediksi per gambar ada di `oof/`. AUROC dihitung ulang dengan scikit-learn, selisih terbesarnya 2,2e-16.

pytest: 171 tes, semua lulus. Dijalankan sebagai lima proses terpisah.

```
7 passed in 152.49s (0:02:32)
6 passed in 86.28s (0:01:26)
58 passed in 92.57s (0:01:32)
91 passed in 39.97s
9 passed in 152.96s (0:02:32)
```

## Yang tidak sesuai harapan

1. **Percobaan pertama menghitung skor dihentikan oleh pengaman saya.** Logit model C berbeda sampai 0,0000019 dari Phase 3, sedangkan batasnya 0,000000001. Penyebabnya pembulatan CPU pada batch terakhir yang hanya berisi 5 atau 8 gambar. Batasnya tidak dilonggarkan. Sekarang satu fold diprediksi dalam satu batch, dan selisihnya 0,0. Saat diperbaiki, belum ada skor Phase 5 yang terlihat. Bobot tidak dilatih ulang.
2. **Hasil per fold tidak merata.** Di fold 1, K+ − M+ hanya 0,004, dan pada gambar tanpa teks −0,003. Di fold 0, K mencapai 0,940, sedangkan di fold lain 0,756–0,815. Tiap fold uji hanya punya 17–23 gambar ganas.
3. **M dan M+ sulit dilatih.** Loss akhirnya 0,45–0,57, sedangkan versi lain di bawah 0,06. Ini wajar karena gambarnya hanya berisi kotak.

## Keterbatasan

- CI tidak memuat variasi antar-training, jadi bisa terlalu sempit. Tidak ada koreksi untuk banyak perbandingan.
- H3 hanya berlaku untuk benjolan kecil sampai sedang (364 dari 457 gambar).
- Coretan buatan tidak persis sama dengan coretan asli. Garisnya dibuat dari mask, jadi panjangnya mengikuti ukuran benjolan.
- Selisih K − K+ dan F − K tidak diuji, karena tidak ada di rancangan.

## Butuh keputusan Philip

1. Apakah Phase 5 lulus?
2. Tidak ada usul mengubah rancangan. Satu hal untuk diingat di Phase 6: 49 dari 50 sampel BUS-BRA memuat teks atau garis ukur, jadi sensitivity di sana bisa ikut terpengaruh. Ini memperkuat keterbatasan yang sudah tertulis di PRD.

## Commit

- `14e4a4f`: kode, konfigurasi, dan keputusan, sebelum training
- `1e71d8a`: uji waktu
- `b636a78`: checksum bobot, sebelum skor
- `dafcbb9`: perbaikan batch, sebelum skor
- Skor, laporan ini, dan tes hasil masuk dalam satu commit sesudahnya.

---

# Phase 5/7: Uji H3 dan teks, bagian A (persiapan gambar)

**Untuk apa:** membuat versi gambar untuk mencari sinyal di luar benjolan, dan coretan buatan untuk menguji apakah model terpengaruh teks dan garis ukur.

**Status:** bagian A selesai. Tidak ada model yang dilatih, tidak ada skor yang dihitung, dan tidak ada yang di-push. Menunggu Philip memeriksa kedua lembar contoh.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Ukuran kotak sama di semua gambar | Lulus, sebelum dipotong di tepi isi gambar | `test_box_has_the_same_size_in_every_image_until_it_is_cut`. Lihat poin 1 di bawah |
| Benjolan tertutup seluruhnya di K dan K+ | Lulus, 364 gambar | `test_lesion_is_fully_covered` |
| M dan M+ tidak memuat piksel gambar asli | Lulus | `test_versions_change_only_the_covered_part`, `test_m_versions_do_not_depend_on_the_image` |
| Daftar gambar sama di kelima versi | Lulus | `test_all_versions_have_the_same_images` |
| Kotak tidak lebih dari 50% kanvas | Lulus | 32,7% |
| Contoh tiap versi diperiksa Philip | **Menunggu** | `sheet_versions.png` dan `sheet_annotations.png` |

## Hasil

### Ukuran kotak

Persentil 80 dari sisi terpanjang benjolan adalah 127,6 piksel, dibulatkan ke atas menjadi **128 piksel**. Persentil 50 adalah 78,1 dan persentil 95 adalah 180,9.

### Gambar tersisa

**364 dari 457 gambar** tersisa: 261 jinak dan 103 ganas. Yang dikeluarkan 93.

| Fold | Jinak (sisa dari asli) | Ganas (sisa dari asli) |
|---|---|---|
| 0 | 48 dari 55 | 17 dari 31 |
| 1 | 61 dari 65 | 20 dari 31 |
| 2 | 53 dari 62 | 20 dari 35 |
| 3 | 47 dari 56 | 23 dari 29 |
| 4 | 52 dari 58 | 23 dari 35 |
| Total | 261 dari 296 | 103 dari 161 |

### Isi gambar yang tertutup, tanpa menghitung padding

| Versi | Rata-rata | Median | Terkecil | Terbesar | Gambar di atas 50% | Rata-rata jinak | Rata-rata ganas |
|---|---|---|---|---|---|---|---|
| K | 36,6% | 36,6% | 20,9% | 56,6% | 9 | 36,2% | 37,6% |
| K+ | 54,6% | 57,1% | 35,9% | 89,0% | 295 | 54,7% | 54,2% |

### Coretan buatan

Dibuat pada 332 gambar tanpa teks dalam tiga versi: garis, teks, dan keduanya. Teks dan posisinya tidak memakai label. Label RT muncul pada 49% gambar jinak dan 50% gambar ganas. Pada 6 gambar, teks menyentuh benjolan atau tanda + karena tidak ada tempat lain.

## Output mentah

Tabel: `versions.csv`, `annotations.csv`, `counts.csv`, `summary.json`. Lembar contoh hanya ada di komputer, karena gambar tidak di-commit. Nomor di lembar hanya nomor urut, tanpa label.

pytest: 151 tes, semua lulus. Dijalankan sebagai empat proses paralel.

```
7 passed in 157.62s (0:02:37)
6 passed in 88.00s (0:01:28)
47 passed in 72.43s (0:01:12)
91 passed in 42.00s
```

## Yang tidak sesuai harapan

1. **Sebagian besar kotak terpotong di tepi: 253 dari 364.** Kebanyakan terpotong tingginya (233 gambar), karena benjolan berada dekat tepi atas. Bagian yang terlihat rata-rata 89% dari kotak penuh, paling kecil 54%. Kotak lebih sering terpotong pada gambar jinak (72%) daripada ganas (63%). Jadi M memuat informasi letak benjolan dan tepi gambar. Informasi ini juga ada di K, sehingga selisih K − M tetap adil.
2. **Teks asli BUSI masih terlihat di K dan K+.** Dari 364 gambar, 105 punya coretan asli: 81 dari 261 jinak (31%) dan 24 dari 103 ganas (23%). Pada 20 contoh yang saya lihat, teks seperti "LT 5" sering berada di luar kotak. Jadi sebagian selisih K − M bisa berasal dari teks, bukan dari jaringan sekitar benjolan.
3. **Gambar ganas lebih banyak dikeluarkan:** 58 dari 161 (36%), dibanding 35 dari 296 jinak (12%). Tiap fold uji hanya punya 17–23 gambar ganas, jadi CI H3 akan lebih lebar.
4. **Yang dikeluarkan 93, bukan sekitar 91.** Gambar yang benjolannya menyentuh piksel ke-129 juga dikeluarkan, supaya benjolan pasti tertutup. Angka di PRD masih "sekitar 91".
5. **K menutup lebih dari 50% isi gambar pada 9 gambar sempit, dan K+ pada 295 gambar.** Batas 50% saya baca terhadap kanvas untuk kotak K, sesuai hitungan Philip (33%), jadi pekerjaan tidak dihentikan.
6. **Garis ukur mengikuti mask.** Pada beberapa contoh, misalnya nomor 2, garisnya lebih lebar dari bagian gelap yang terlihat, karena mask-nya memang lebar.

**Pilihan Claude yang tidak disebut di instruksi** dicatat di `DECISIONS.md`. Yang terpenting: garis tidak diberi angka 1 dan 2 seperti coretan asli, supaya versi "garis saja" tidak memuat teks. Tag baru untuk PRD 1.1 tidak dibuat.

## Butuh keputusan Philip

1. Apakah kedua lembar contoh disetujui?
2. Bagaimana menangani teks asli di K dan K+ (poin 2)? Usul saya: aturan utama H3 tetap, lalu tambahkan K − M pada 259 gambar tanpa teks (180 jinak, 79 ganas) sebagai hasil sensitivitas. Ini perlu dicatat sebelum training.

## Commit

Kode, PRD 1.1, tabel, dan laporan ini masuk dalam satu commit.
