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
