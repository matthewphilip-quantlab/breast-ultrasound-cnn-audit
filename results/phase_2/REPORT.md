# Phase 2/7: Baseline

**Untuk apa:** menetapkan skor yang harus dikalahkan CNN, dan memastikan kode evaluasi benar sebelum dipakai di phase berikutnya.

**Status:** selesai. Tidak ada CNN yang dilatih. ResNet-18 beku hanya dipakai untuk mengekstrak fitur. Phase 3 belum dimulai dan tidak ada yang di-push.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Label latih diacak memberi AUROC 0,45–0,55 | Lulus | Rata-rata 0,502 dari 100 kali (`label_shuffle.csv`) |
| AUROC, AUPRC, dan Brier sama dengan scikit-learn | Lulus | Selisih terbesar 2,2e-16 (`sklearn_check.csv`) |
| Tidak ada gambar uji atau gambar purge di data latih | Lulus | `test_no_test_or_purged_image_is_in_the_training_data` |
| Scaler dan C tidak melihat fold uji | Lulus | `test_scaler_c_and_weights_ignore_test_and_purged_images` |
| Hasil identik saat dijalankan ulang | Lulus | Dua kali jalan di commit `c6403f7`: semua file identik. Prediksi juga dihitung ulang dari gambar oleh `test_phase_2_results.py` |

## Hasil

AUROC dan AUPRC adalah rata-rata 5 fold. Brier dihitung dari gabungan prediksi out-of-fold. CI 95% dari 2.000 bootstrap per kelompok. Semua angka adalah **performa pengembangan**, bukan performa pada pasien baru.

| Baseline | AUROC (CI 95%), 457 gambar | Rentang antar-fold | AUPRC | Brier | AUROC tanpa teks (CI 95%), 332 gambar |
|---|---|---|---|---|---|
| a. Prevalence | 0,500 | 0,500–0,500 | 0,352 | 0,230 | 0,500 |
| b. Ukuran gambar saja | 0,505 (0,417–0,586) | 0,458–0,581 | 0,410 | 0,229 | 0,509 (0,420–0,593) |
| c. Tekstur | 0,830 (0,766–0,880) | 0,777–0,887 | 0,758 | 0,159 | 0,853 (0,798–0,893) |
| d. ResNet-18 beku | **0,886 (0,845–0,922)** | 0,848–0,925 | 0,818 | 0,145 | **0,918 (0,884–0,950)** |
| Konteks: ada tidaknya teks | 0,548 (0,486–0,611) | 0,502–0,569 | 0,376 | 0,230 | 0,500 |

Pembanding AUPRC adalah prevalence: 0,352 pada 457 gambar dan 0,382 pada 332 gambar (rata-rata per fold).

- **Skor yang harus dikalahkan CNN: AUROC 0,886** (ResNet-18 beku).
- ResNet-18 beku lebih tinggi dari tekstur sebesar 0,056 (CI 0,018–0,107), dihitung berpasangan pada gambar yang sama.
- **Ukuran gambar saja memberi AUROC 0,505**, di bawah batas 0,65. Tidak ada tanda jalan pintas dari ukuran gambar.
- AUROC teks saja 0,548, sesuai perkiraan sekitar 0,55 di PRD.

### Tanpa teks, metrik lain

| Baseline | AUPRC | Brier |
|---|---|---|
| Prevalence | 0,382 | 0,242 |
| Ukuran gambar saja | 0,433 | 0,238 |
| Tekstur | 0,806 | 0,155 |
| ResNet-18 beku | 0,869 | 0,139 |
| Ada tidaknya teks | 0,382 | 0,242 |

### AUROC per fold, 457 gambar

| Baseline | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Ukuran gambar saja | 0,488 | 0,515 | 0,458 | 0,481 | 0,581 |
| Tekstur | 0,777 | 0,881 | 0,887 | 0,794 | 0,811 |
| ResNet-18 beku | 0,877 | 0,925 | 0,915 | 0,865 | 0,848 |
| Ada tidaknya teks | 0,502 | 0,566 | 0,545 | 0,557 | 0,569 |

### Calibration, 457 gambar

Slope ideal 1, intercept ideal 0.

| Baseline | Slope (CI 95%) | Intercept (CI 95%) |
|---|---|---|
| Prevalence | Tidak terdefinisi, prediksinya tetap | 0,168 (0,030–0,309) |
| Ukuran gambar saja | 0,482 (-0,852–1,387) | 0,160 (0,012–0,302) |
| Tekstur | 0,780 (0,602–1,001) | 0,237 (-0,013–0,478) |
| ResNet-18 beku | 1,567 (1,189–2,111) | 0,105 (-0,072–0,273) |
| Ada tidaknya teks | -0,501 (-2,589–1,567) | 0,169 (0,030–0,308) |

Grafiknya di `results/phase_2/calibration.png`. File ini hanya ada di komputer karena gambar tidak di-commit. Titik-titiknya ada di `calibration_curves.csv`.

### C yang terpilih

| Baseline | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Ukuran gambar saja | 0,001 | 1 | 1 | 0,001 | 1 |
| Tekstur | 0,1 | 1 | 1 | 1 | 1 |
| ResNet-18 beku | 0,01 | 0,001 | 0,01 | 0,001 | 0,001 |
| Ada tidaknya teks | 0,001 | 0,001 | 0,001 | 0,001 | 0,001 |

## Kontrol

| Kontrol | Hasil |
|---|---|
| Label latih diacak 100 kali, ResNet-18 beku | Rata-rata 0,502, SD 0,045, rentang 0,401–0,629 |
| Selisih terbesar dari scikit-learn | 2,2e-16 |
| Jumlah gambar uji | 457, dan 332 tanpa teks |
| Data latih per fold | 311, 282, 276, 311, 294. Sama dengan laporan Phase 1 |

Checksum yang tercatat di `run_info.json`:

| File | SHA-256 |
|---|---|
| `splits.csv` | `3c57af4666b8ddf9b79f3c0379fc2de85ddcce23a219f3ccf9a1bf4b810503d5` |
| `purge.csv` | `a829425a89ad8f408fe01c4ecd2c14785f9b8c16b136377c651a772dc166d18f` |

### pytest

Dijalankan sebagai tiga proses paralel supaya lebih cepat. Totalnya 91 tes, semua lulus.

```
.........................                                                [100%]
25 passed in 5.52s
..............................................................           [100%]
62 passed in 9.88s
....                                                                     [100%]
4 passed in 15.96s
```

## Yang tidak sesuai harapan

1. **Ada satu perbaikan setelah skor terlihat.** Grafik calibration memecah gambar berpeluang sama menurut nama file, padahal nama file memuat kelas. Setelah diperbaiki (`acdeb82`), semuanya dijalankan ulang. Yang berubah hanya `calibration_curves.csv`, `calibration.png`, dan hash commit di `run_info.json`. Prediksi dan semua skor identik.
2. **CI mungkin terlalu sempit.** Tiap fold hanya punya 4–5 kelompok ganas (3–5 pada gambar tanpa teks), jadi bootstrap mengambil ulang dari sedikit unit. Ini juga berlaku untuk CI di Phase 3–5.
3. **C sering berada di ujung pilihan.** ResNet-18 beku memilih 0,001 di 3 fold, dan tekstur memilih 1 di 4 fold. Pilihan C tidak diperluas, karena skor uji sudah terlihat.
4. **Peluang ResNet-18 beku kurang tegas** (slope 1,57), sedangkan tekstur cenderung terlalu yakin (slope 0,78). Ini tidak memengaruhi AUROC per fold.
5. **Data latih punya proporsi ganas lebih rendah daripada data uji:** 29–34% dibanding 35,2%. Sebabnya, daftar pengecualian membuang lebih banyak gambar ganas. Akibatnya peluang rata-rata sedikit terlalu rendah.
6. ResNet-18 beku lebih tinggi pada gambar tanpa teks (0,918 dibanding 0,886). Selisih ini tidak diuji dan penyebabnya belum diketahui. Angka tanpa teks inilah yang menjadi sisi BUSI untuk H2.

**Pilihan Claude yang tidak disebut di instruksi** dicatat di `DECISIONS.md` sebelum skor dihitung: rincian fitur tekstur, padding hitam, cara memilih C, Brier dan calibration dari prediksi gabungan, bootstrap terpisah untuk 332 gambar, dan cara mengacak label.

scikit-learn 1.10 mengganti nama `C` menjadi `alpha = 1/C`. Kode memakai `alpha`, dan pada data buatan hasilnya sama dengan `C` (selisih koefisien di bawah 1e-12).

## Butuh keputusan Philip

Tidak ada yang menghalangi. Mohon audit laporan ini sebelum Phase 3 dibuka.

## Commit

| Hash | Isi |
|---|---|
| `aff59a2` | PRD versi 1.0, tag `prd-v1` |
| `c6403f7` | Kode, fitur, dan konfigurasi, sebelum ada skor |
| `acdeb82` | Perbaikan grafik calibration. Hasil di laporan ini berasal dari commit ini |

Hasil dan laporan ini masuk di commit sesudahnya.
