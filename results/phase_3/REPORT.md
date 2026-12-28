# Phase 3/7: Model utama

**Untuk apa:** melatih ResNet-18 dan EfficientNet-B0 pada data bersih, lalu melihat apakah CNN mengalahkan baseline terbaik (AUROC 0,886). ResNet-18 dari phase ini dipakai di phase berikutnya.

**Status:** selesai. Phase 4 belum dimulai dan tidak ada yang di-push.

**Hasil utama:** ResNet-18 mendapat AUROC **0,949** (CI 0,913–0,975). Itu 0,063 lebih tinggi dari ResNet-18 beku (CI 0,036–0,092). Semua angka BUSI adalah **performa pengembangan**, bukan performa pada pasien baru.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Fold uji tidak dipakai untuk memilih konfigurasi | Lulus | `test_selection_never_reads_a_test_or_purged_image` mencatat setiap gambar yang dibuka |
| Data latih tidak memuat gambar uji atau purge | Lulus | `test_training_images_contain_no_test_purged_or_unclean_image`. Hash daftar gambar latih tiap model ada di `weights.csv` |
| Augmentasi tidak dipakai saat menilai | Lulus | `test_prediction_uses_no_augmentation_and_eval_mode` |
| Model bisa menghafal 16 gambar | Lulus | Loss 0,00004–0,0008 (`checks.json`) |
| Hasil bisa diulang dengan seed yang sama | Lulus | Selisih logit terbesar 0,0 pada kedua arsitektur, walaupun memakai GPU Mac |
| Perkiraan waktu di bawah 10 jam | Lulus | Perkiraan 2,7 jam, kenyataannya 1,9 jam |
| Kode dan konfigurasi di-commit sebelum skor uji | Lulus | Kode `afe7360`, checksum bobot `4527bb5`, lalu skor dihitung |
| Label latih diacak memberi AUROC 0,40–0,60 | Lulus | Rata-rata 0,554 (`label_shuffle.csv`) |

## Hasil

Dari rata-rata logit 3 seed. AUROC dan AUPRC adalah rata-rata 5 fold. Brier dan calibration dihitung dari gabungan prediksi out-of-fold. CI 95% dari 2.000 bootstrap per kelompok.

| Model | Gambar uji | AUROC (CI) | AUPRC (CI) | Brier (CI) |
|---|---|---|---|---|
| **ResNet-18** | 457, semua | **0,949 (0,913–0,975)** | 0,920 (0,870–0,966) | 0,085 (0,056–0,117) |
| | 332, tanpa teks | 0,972 (0,950–0,991) | 0,952 (0,915–0,989) | 0,066 (0,045–0,089) |
| | 125, bertulisan (eksploratif) | 0,852 (0,689–0,954) | 0,790 (0,627–0,931) | 0,138 (0,064–0,223) |
| EfficientNet-B0 | 457, semua | 0,944 (0,913–0,966) | 0,920 (0,884–0,953) | 0,116 (0,084–0,151) |
| | 332, tanpa teks | 0,967 (0,944–0,984) | 0,957 (0,928–0,979) | 0,086 (0,061–0,117) |
| | 125, bertulisan (eksploratif) | 0,845 (0,729–0,920) | 0,765 (0,630–0,878) | 0,194 (0,124–0,267) |

Pembanding AUPRC adalah prevalence (rata-rata per fold): 0,352 pada 457 gambar, 0,382 pada 332, dan 0,269 pada 125.

### Selisih berpasangan

| Perbandingan | Gambar uji | Selisih AUROC (CI) | Selisih Brier (CI) |
|---|---|---|---|
| **ResNet-18 − ResNet-18 beku** | 457 | **0,063 (0,036 sampai 0,092)** | -0,060 (-0,083 sampai -0,035) |
| | 332 | 0,054 (0,028 sampai 0,083) | -0,074 (-0,097 sampai -0,049) |
| | 125 (eksploratif) | 0,068 (-0,005 sampai 0,145) | -0,023 (-0,074 sampai 0,030) |
| **EfficientNet-B0 − ResNet-18** | 457 | **-0,006 (-0,022 sampai 0,011)** | 0,030 (0,007 sampai 0,055) |
| | 332 | -0,005 (-0,024 sampai 0,011) | 0,021 (-0,002 sampai 0,050) |
| | 125 (eksploratif) | -0,007 (-0,086 sampai 0,078) | 0,056 (-0,014 sampai 0,133) |

- ResNet-18 lebih baik dari ResNet-18 beku. Brier yang lebih rendah berarti lebih baik.
- Tidak ada bukti bahwa AUROC EfficientNet-B0 berbeda dari ResNet-18.

### Sebaran antar-fold, 457 gambar

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | SD |
|---|---|---|---|---|---|---|
| ResNet-18 | 0,926 | 0,957 | 0,989 | 0,959 | 0,914 | 0,030 |
| EfficientNet-B0 | 0,931 | 0,937 | 0,994 | 0,961 | 0,894 | 0,037 |
| ResNet-18 beku (Phase 2) | 0,877 | 0,925 | 0,915 | 0,865 | 0,848 | |

### Sebaran antar-seed, rata-rata 5 fold

| Model | Gambar uji | Seed 0 | Seed 1 | Seed 2 | SD |
|---|---|---|---|---|---|
| ResNet-18 | 457 | 0,940 | 0,941 | 0,946 | 0,003 |
| | 332 | 0,966 | 0,961 | 0,972 | 0,006 |
| EfficientNet-B0 | 457 | 0,936 | 0,936 | 0,937 | 0,001 |
| | 332 | 0,966 | 0,959 | 0,960 | 0,004 |

Setiap seed sendirian juga lebih tinggi dari 0,886. Jadi keunggulan ResNet-18 bukan hanya karena logit 3 seed dirata-ratakan.

### Calibration, 457 gambar

| Model | Slope (CI), ideal 1 | Intercept (CI), ideal 0 |
|---|---|---|
| ResNet-18 | 0,478 (0,387–0,641) | 0,966 (0,032 sampai 1,858) |
| EfficientNet-B0 | 0,541 (0,460–0,664) | -0,947 (-1,547 sampai -0,252) |

Kedua model **terlalu yakin**. ResNet-18 rata-rata memberi peluang ganas terlalu rendah, sedangkan EfficientNet-B0 terlalu tinggi. Titik grafiknya ada di `calibration_curves.csv`. Gambarnya, `calibration.png`, hanya ada di komputer.

### Threshold dan kalibrasi ResNet-18

Disimpan di `threshold.json`. Gambar disebut ganas jika logit ≥ **-2,757** (peluang 0,060).

| Gambar uji | Sensitivity (CI) | Specificity (CI) |
|---|---|---|
| 457, semua | 90,1% (82,9–95,2%), 145 dari 161 | 86,1% (81,0–90,8%), 255 dari 296 |
| 332, tanpa teks | 96,1% (93,8–98,4%), 122 dari 127 | 87,3% (82,2–91,8%), 179 dari 205 |
| 125, bertulisan (eksploratif) | 67,6% (50,0–89,7%), 23 dari 34 | 83,5% (75,8–90,7%), 76 dari 91 |

Threshold dipilih dan dinilai pada gambar yang sama, jadi angka ini cenderung terlalu bagus. CI-nya menganggap threshold tetap.

Kalibrasi yang disimpan: peluang = expit(0,102 + 0,478 × logit).

### Konfigurasi terpilih

AUROC dalam hanya dipakai untuk memilih.

| Fold | ResNet-18 | AUROC dalam | EfficientNet-B0 | AUROC dalam |
|---|---|---|---|---|
| 0 | 3e-4, seluruh jaringan | 0,923 | 3e-4, seluruh jaringan | 0,929 |
| 1 | 3e-4, seluruh jaringan | 0,908 | 1e-4, seluruh jaringan | 0,911 |
| 2 | 3e-4, seluruh jaringan | 0,911 | 3e-4, seluruh jaringan | 0,904 |
| 3 | 3e-4, seluruh jaringan | 0,941 | 3e-4, seluruh jaringan | 0,921 |
| 4 | 3e-4, blok terakhir | 0,920 | 3e-4, blok terakhir | 0,929 |

Skor keempat konfigurasi ada di `inner_auroc.csv`. Tidak ada yang seri.

## Output mentah

| Hal | Jumlah |
|---|---|
| Gambar uji | 457: 332 tanpa teks, 125 bertulisan |
| Data latih per fold | 311, 282, 276, 311, 294. Sama dengan Phase 1 dan 2 |
| Training | 155: 120 untuk memilih, 30 model akhir, 5 kontrol |
| AUROC kontrol label acak per fold | 0,630, 0,668, 0,516, 0,376, 0,582 |
| Selisih terbesar dari scikit-learn | 2,2e-16 |

Dua model akhir juga dilatih ulang di proses baru, hanya untuk membandingkan bobot. Tidak ada skor yang dihitung:

```
resnet18_fold2_seed0 all largest weight difference 0.0
efficientnet_b0_fold2_seed0 all largest weight difference 0.0
```

### pytest

Dijalankan sebagai empat proses paralel. Totalnya 118 tes, semua lulus.

```
5 passed, 16 deselected in 14.35s
16 passed, 5 deselected in 31.92s
19 passed in 79.09s (0:01:19)
78 passed in 14.29s
```

Tes yang tidak dijalankan di satu proses ("deselected") dijalankan di proses lainnya.

## Yang tidak sesuai harapan

1. **Gambar bertulisan jauh lebih sulit untuk ResNet-18.** AUROC-nya 0,852, dibanding 0,972 pada gambar tanpa teks. Pada threshold yang sama, sensitivity-nya 67,6% dibanding 96,1%. Ini eksploratif, CI-nya lebar, dan penyebabnya belum diketahui. Hal ini perlu diingat di Phase 6, karena hampir semua sampel BUS-BRA memuat teks atau garis ukur.
2. **Threshold-nya sangat rendah** (peluang 0,060), karena sebagian gambar ganas diberi peluang mendekati 0. Threshold ini mungkin tidak stabil di data luar.
3. **AUROC uji (0,949) lebih tinggi dari AUROC dalam** (rata-rata 0,921). Model akhir memakai data latih lebih banyak dan rata-rata 3 seed, tetapi penyebab pastinya tidak diuji. Tes tidak menemukan gambar uji atau purge di data latih. Pasien yang sama masih mungkin ada di dua fold, karena BUSI tidak punya ID pasien.
4. **Kontrol label acak lulus, tetapi 0,554 berada di atas 0,5.** Ini hanya satu pengacakan dengan 5 model, dan hasil per fold tersebar dari 0,376 sampai 0,668. Di Phase 2, SD antar-pengacakan pada ResNet-18 beku adalah 0,045.
5. **Learning rate terpilih hampir selalu yang tertinggi** (3e-4 di 9 dari 10 pilihan). Pilihannya tidak diperluas, karena skor uji sudah terlihat.
6. **Pemilihan konfigurasi tidak memakai daftar pengecualian di fold dalam.** Kembaran yang berbeda kelompok bisa menyeberang fold dalam. Ini bisa memengaruhi pilihan konfigurasi, tetapi tidak membocorkan fold uji.
7. **CI mungkin terlalu sempit**, seperti di Phase 2. Tiap fold hanya punya sedikit kelompok ganas, dan bootstrap tidak mencakup variasi training.

**Pilihan Claude yang tidak disebut di instruksi** dicatat di `DECISIONS.md` sebelum skor dihitung. Yang terpenting: arti "blok terakhir" di EfficientNet-B0, batch terakhir yang tidak penuh dilewati, padding tetap hitam saat augmentasi, dan kontrol label acak hanya untuk ResNet-18.

Bobot ImageNet EfficientNet-B0 diunduh dari server resmi PyTorch. Bobot hasil training ada di `models/phase_3/` dan tidak di-commit.

## Butuh keputusan Philip

Tidak ada yang menghalangi. Mohon audit laporan ini sebelum Phase 4 dibuka.

## Commit

| Hash | Isi |
|---|---|
| `afe7360` | Kode, konfigurasi, dan keputusan, sebelum ada skor uji |
| `4527bb5` | Hasil pemeriksaan, konfigurasi terpilih, dan checksum bobot, sebelum ada skor uji |

Hasil dan laporan ini masuk di commit sesudahnya.
