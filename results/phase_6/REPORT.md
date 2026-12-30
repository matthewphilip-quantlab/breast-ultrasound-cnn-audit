# Phase 6/7: Tes akhir, bagian A (pembekuan)

**Untuk apa:** mengunci model, threshold, dan skrip evaluasi sebelum data luar dibuka, supaya hasilnya tidak bisa disesuaikan setelah terlihat.

**Status:** bagian A selesai. Bagian B belum dimulai. BrEaST dan BUS-BRA tidak dicari, dibuka, disalin, atau dinilai. Tidak ada model yang dilatih. PRD dan hasil lama tidak berubah.

**Belum ada hasil H2.** Semua skor dari uji data palsu tidak bermakna dan sudah dihapus.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Tag dibuat sebelum data luar dibuka | Lulus | Tag `freeze-v1`. Daftar percobaan (`attempts.csv`) belum ada, artinya skrip belum pernah dijalankan pada data asli |
| Logit BUSI lewat jalur baru sama dengan Phase 3, batas 0,00001 | Lulus | Selisih terbesar 0,0000019 pada 457 gambar (`busi_check.json`) |
| Seluruh skrip berjalan sampai tabel akhir dengan data palsu | Lulus | Jumlah file sama dengan data asli. Lihat "Output mentah" |
| Skrip berhenti jika ada yang tidak cocok | Lulus | 11 keadaan di `test_the_script_stops_before_any_prediction` |
| Tiap dataset hanya bisa dinilai sekali | Lulus | `test_a_dataset_is_scored_once` |
| Prediksi disimpan sebelum metrik | Lulus | `test_predictions_are_saved_before_the_metrics_and_block_a_second_run` |
| AUROC dan bootstrap sama dengan hitungan terpisah | Lulus | `test_the_whole_analysis_equals_a_separate_calculation` |
| Tiap dataset dinilai satu kali | Belum, bagian B | |

Ke-11 keadaan itu: `FREEZE.json` tidak ada, tag tidak ada, kode berubah, kode berubah lalu di-commit, file kode baru, bobot berubah, threshold berubah, versi library berbeda, dan file data luar berubah, hilang, atau bertambah.

## Yang dibekukan

`FREEZE.json` memuat:

- checksum 15 bobot ResNet-18 dari Phase 3
- threshold logit −2,757 dan kalibrasi: peluang = expit(0,102 + 0,478 × logit)
- preprocessing dan pengaturan bootstrap
- checksum 77 file: kode, konfigurasi, manifest, dan hasil Phase 3
- versi Python dan 42 library
- checksum data luar dari manifest: 524 file BrEaST dan 3.755 file BUS-BRA

## Cara kerja `src/evaluate_external.py`

1. Mencatat percobaan di `attempts.csv`, termasuk yang gagal.
2. Menolak jika dataset itu sudah pernah dinilai.
3. Mencocokkan tag, kode, bobot, threshold, dan library. Setelah itu baru membuka folder data luar dan mencocokkan semua filenya.
4. Memprediksi dengan 15 model, lalu menyimpan prediksi per gambar.
5. Menghitung H2, metrik, sensitivity dan specificity, serta sebaran antar-fold dan antar-seed.

Untuk BrEaST, skrip menulis kesimpulan H2 menurut tabel PRD. Untuk BUS-BRA hanya estimasi dan CI, karena perannya sekunder.

## Output mentah

Uji dengan data palsu, jumlah file sama dengan data asli:

| Dataset palsu | Gambar dinilai | Pasien | Tabel prediksi | Selisih terbesar dari scikit-learn | Percobaan kedua |
|---|---|---|---|---|---|
| BrEaST | 252 (4 normal dikeluarkan) | 252 | 252 baris, 15 logit | 5,6e-17 | Ditolak |
| BUS-BRA | 1.875 | 1.064 | 1.875 baris, 15 logit | 6,1e-16 | Ditolak |

```
The temporary folder was deleted: True
The temporary folder was deleted: True
```

Selisih logit BUSI per seed: 0,0000019, 0,00000095, dan 0,0000019.

pytest: 201 tes, semua lulus. Dijalankan sebagai tujuh proses terpisah.

```
9 passed in 379.75s (0:06:19)
13 passed in 391.06s (0:06:31)
15 passed in 273.92s (0:04:33)
15 passed, 1 warning in 253.63s (0:04:13)
21 passed in 30.86s
37 passed in 34.40s
91 passed in 28.88s
```

## Yang tidak sesuai harapan

1. **Satu tes lama harus diubah.** Tes kunci skrip Phase 1 otomatis dilewati begitu `FREEZE.json` ada. Sekarang tes itu memakai nama file pembekuan yang tidak ada, jadi tetap berjalan. Kode yang diuji tidak berubah.
2. **`FREEZE.json` juga membuka kunci di kode.** Mulai sekarang yang mencegah data luar dibaca adalah folder datanya, yang masih di tangan Philip, dan aturan di `CLAUDE.md`.
3. **Isi tabel data luar yang asli belum pernah diuji dengan skrip ini.** Nama kolom dan jumlahnya diketahui dari Phase 1, tetapi cara penulisan nama file di kolom `Image_filename` tidak tercatat. Skrip menerima nama dengan atau tanpa `.png`. Jika tidak cocok, skrip berhenti sebelum ada prediksi, jadi kesempatan satu kali tidak terpakai. Memperbaikinya tetap berarti mengubah kode yang dibekukan, dan itu perlu keputusan Philip.

## Rincian yang tidak ada di PRD

Dicatat di `DECISIONS.md`, 2026-12-31 00:20. Yang terpenting:

- Di data luar, Brier dan kalibrasi dihitung per model fold lalu dirata-ratakan. Di BUSI, prediksinya digabung antar-fold.
- Di BUS-BRA, 200 ulangan satu gambar per pasien dipakai untuk semua metrik, bukan hanya AUROC.
- Kalibrasi BUSI dilatih dari model per fold, tetapi dipakai juga untuk ensemble. Hasilnya bisa sedikit kurang pas.
- Jika metrik gagal dihitung setelah prediksi tersimpan, skrip tetap menolak dijalankan ulang. Perbaikannya perlu keputusan Philip.

## Butuh keputusan Philip

1. Apakah bagian A lulus, dan apakah bagian B boleh dimulai?
2. Jika boleh, kembalikan data luar ke `data/external/breast` dan `data/external/busbra`, **lengkap seperti di Phase 1**, termasuk mask dan kedua file zip. Skrip berhenti jika ada file yang kurang atau lebih.

## Commit

- `e5567f6`: skrip evaluasi, konfigurasi, tes, dan keputusan
- Tag `freeze-v1`: commit sesudahnya, berisi `FREEZE.json`, README, dan laporan ini

---

# Phase 6/7: Tes akhir, bagian B (penilaian data luar)

**Untuk apa:** mengukur seberapa besar skor turun saat model diuji pada pasien dari negara lain, memakai model dan aturan yang sudah dikunci.

**Status:** selesai. BrEaST dan BUS-BRA masing-masing dinilai satu kali, tanpa error. Kode, konfigurasi, model, threshold, PRD, dan `FREEZE.json` tidak berubah sejak tag `freeze-v1`. Tidak ada analisis tambahan setelah skor terlihat.

**Hasil utama:** H2 didukung. AUROC turun dari 0,972 di BUSI (gambar tanpa teks) menjadi 0,822 di BrEaST. Selisihnya **0,151** (CI 0,101–0,204).

Skor BUSI di bagian ini adalah **performa pengembangan**, bukan performa pada pasien baru. Semua CI adalah CI 95% dari 2.000 bootstrap. Tidak ada koreksi untuk uji berganda.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Tag dibuat sebelum data luar dibuka | Lulus | Tag `freeze-v1` di GitHub sama dengan yang lokal (objek `66cd061`, commit `c6b9a25`). Percobaan pertama tercatat sesudahnya di `attempts.csv` |
| Tiap dataset dinilai satu kali | Lulus | Satu `started`, satu `predictions_saved`, dan satu `finished` per dataset, tanpa `stopped` |

## H2 utama: BrEaST

Model per fold (rata-rata logit 3 seed), AUROC dihitung per fold, lalu dirata-ratakan. Aturannya sama di kedua sisi.

| | Gambar | AUROC (CI) |
|---|---|---|
| BUSI tanpa teks | 332 | 0,972 (0,950–0,991) |
| BrEaST | 252 (154 jinak, 98 ganas) | 0,822 (0,771–0,867) |
| **Selisih** | | **0,151 (0,101–0,204)** |

**Keputusan menurut tabel PRD:** batas bawah CI > 0, jadi **H2 didukung**.

Selisih ini mengukur **gabungan** perbedaan negara, alat, jenis pasien, dan cara pelabelan. Penyebabnya tidak dipisahkan.

## Sekunder: BUS-BRA

Hanya estimasi dan CI, tanpa keputusan. Selisih ini adalah **gabungan pergeseran, termasuk teks dan garis ukur**.

| | Gambar | AUROC (CI) |
|---|---|---|
| BUSI, semua gambar bersih | 457 | 0,949 (0,913–0,975) |
| BUS-BRA, satu gambar acak per pasien, 200 ulangan | 1.875 gambar dari 1.064 pasien | 0,756 (0,727–0,785) |
| **Selisih** | | **0,193 (0,146–0,234)** |

## Performa utama di data luar: ensemble 15 model

Angka ini **terpisah dari H2** dan tidak boleh dikurangkan dari skor BUSI, karena ensemble hanya dipakai di data luar. Kalibrasinya dilatih di BUSI dan dipakai apa adanya.

**BrEaST** (252 pasien, prevalence 38,9%)

| Metrik | Sebelum kalibrasi (CI) | Sesudah kalibrasi (CI) |
|---|---|---|
| AUROC | 0,841 (0,787–0,889) | sama |
| AUPRC | 0,749 (0,676–0,823) | sama |
| Brier | 0,195 (0,158–0,236) | 0,166 (0,138–0,196) |
| Calibration slope | 0,367 (0,278–0,488) | 0,768 (0,581–1,021) |
| Calibration intercept | 1,360 (0,805–1,909) | 0,367 (0,128–0,597) |

**BUS-BRA** (1.064 pasien, satu gambar per pasien, prevalence 32,1%)

| Metrik | Sebelum kalibrasi (CI) | Sesudah kalibrasi (CI) |
|---|---|---|
| AUROC | 0,781 (0,748–0,813) | sama |
| AUPRC | 0,627 (0,575–0,683) | sama |
| Brier | 0,209 (0,192–0,227) | 0,178 (0,165–0,192) |
| Calibration slope | 0,354 (0,296–0,420) | 0,740 (0,619–0,878) |
| Calibration intercept | 1,862 (1,625–2,095) | 0,498 (0,391–0,600) |

- AUROC dan AUPRC tidak berubah karena kalibrasi tidak mengubah urutan skor.
- Nilai ideal slope adalah 1 dan intercept 0. Slope di bawah 1 berarti peluang model terlalu ekstrem. Intercept di atas 0 berarti peluang ganas secara rata-rata terlalu rendah.
- Setelah kalibrasi, estimasi Brier, slope, dan intercept lebih baik di kedua dataset, tetapi kalibrasinya belum pas. Intercept masih di atas 0 di keduanya.
- AUPRC tidak dibandingkan antar-dataset karena prevalence-nya berbeda.

## Sensitivity dan specificity

Threshold logit −2,757 dari BUSI, dipakai apa adanya pada model per fold, lalu dirata-ratakan. Karena dirata-ratakan dari 5 model (dan 200 ulangan di BUS-BRA), jumlah pasien yang benar bisa pecahan.

| Dataset | Metrik | Hasil (CI) | Rata-rata pasien benar |
|---|---|---|---|
| BrEaST | Sensitivity | 78,0% (71,4–84,3%) | 76,4 dari 98 ganas |
| BrEaST | Specificity | 72,1% (65,8–77,5%) | 111,0 dari 154 jinak |
| BUS-BRA | Sensitivity | 66,9% (62,8–70,9%) | 228,8 dari 342 ganas |
| BUS-BRA | Specificity | 71,7% (68,8–74,6%) | 517,9 dari 722 jinak |

Threshold itu dipilih supaya sensitivity di BUSI minimal 90%. Di kedua data luar, seluruh CI sensitivity berada di bawah 90%.

## Sebaran antar-fold dan antar-seed

CI bootstrap tidak mencakup variasi training, jadi sebaran ini perlu dibaca bersama CI. SD = simpangan baku.

- Baris fold: model fold itu, rata-rata logit 3 seed.
- Baris seed: satu model per fold, metriknya dirata-ratakan dari 5 fold. AUROC-nya lebih rendah dari hasil di atas karena logit 3 seed tidak dirata-ratakan.

**BrEaST**

| | AUROC BUSI | AUROC BrEaST | Selisih | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Fold 0 | 0,987 | 0,824 | 0,163 | 74,5% | 76,6% |
| Fold 1 | 0,981 | 0,831 | 0,150 | 84,7% | 64,3% |
| Fold 2 | 0,996 | 0,817 | 0,179 | 77,6% | 74,0% |
| Fold 3 | 0,969 | 0,837 | 0,133 | 87,8% | 64,9% |
| Fold 4 | 0,928 | 0,800 | 0,128 | 65,3% | 80,5% |
| **SD antar-fold** | 0,026 | 0,014 | 0,021 | 8,9 poin | 7,2 poin |
| Seed 0 | 0,966 | 0,805 | 0,162 | 77,1% | 66,9% |
| Seed 1 | 0,961 | 0,799 | 0,162 | 72,9% | 73,6% |
| Seed 2 | 0,972 | 0,807 | 0,165 | 73,9% | 72,2% |
| **SD antar-seed** | 0,006 | 0,004 | 0,002 | 2,2 poin | 3,6 poin |

**BUS-BRA**

| | AUROC BUSI | AUROC BUS-BRA | Selisih | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Fold 0 | 0,926 | 0,796 | 0,130 | 74,5% | 72,3% |
| Fold 1 | 0,957 | 0,769 | 0,189 | 72,8% | 69,0% |
| Fold 2 | 0,989 | 0,781 | 0,208 | 70,7% | 72,4% |
| Fold 3 | 0,959 | 0,760 | 0,199 | 70,3% | 68,9% |
| Fold 4 | 0,914 | 0,675 | 0,239 | 46,2% | 76,1% |
| **SD antar-fold** | 0,030 | 0,047 | 0,040 | 11,7 poin | 3,0 poin |
| Seed 0 | 0,940 | 0,732 | 0,208 | 65,2% | 68,4% |
| Seed 1 | 0,941 | 0,735 | 0,206 | 59,3% | 74,7% |
| Seed 2 | 0,946 | 0,744 | 0,202 | 69,8% | 65,8% |
| **SD antar-seed** | 0,003 | 0,006 | 0,003 | 5,3 poin | 4,6 poin |

AUPRC, Brier, dan kalibrasi per fold dan per seed ada di `breast/spread.csv` dan `busbra/spread.csv`.

## Hasil tambahan BUS-BRA: rata-rata semua gambar pasien

Logit semua gambar seorang pasien dirata-ratakan. Hasil ini tidak dibandingkan dengan BUSI, karena BUSI dinilai per gambar.

| Metrik | Ensemble, sebelum kalibrasi (CI) | Ensemble, sesudah kalibrasi (CI) | Model per fold, sebelum (CI) | Model per fold, sesudah (CI) |
|---|---|---|---|---|
| AUROC | 0,801 (0,770–0,829) | sama | 0,780 (0,752–0,807) | sama |
| AUPRC | 0,672 (0,624–0,721) | sama | 0,646 (0,604–0,691) | sama |
| Brier | 0,198 (0,182–0,212) | 0,168 (0,157–0,180) | 0,203 (0,189–0,216) | 0,176 (0,165–0,186) |
| Calibration slope | 0,437 (0,376–0,509) | 0,913 (0,785–1,064) | 0,371 (0,322–0,429) | 0,775 (0,673–0,897) |
| Calibration intercept | 1,900 (1,712–2,080) | 0,512 (0,425–0,592) | 1,784 (1,606–1,955) | 0,467 (0,380–0,548) |

Pada threshold yang sama, model per fold:

- Sensitivity 68,6% (64,9–72,3%), rata-rata 234,6 dari 342 pasien ganas.
- Specificity 73,8% (71,1–76,2%), rata-rata 532,6 dari 722 pasien jinak.

## Output mentah

Isi `attempts.csv` apa adanya (waktu UTC, 11 jam di belakang AEDT):

```
time_utc,dataset,commit,event,detail
2026-12-30T13:33:19+00:00,breast,af3abc1de70be140253ae254ce0dc044e6ac504f,started,
2026-12-30T13:33:20+00:00,breast,af3abc1de70be140253ae254ce0dc044e6ac504f,checks_passed,252 images
2026-12-30T13:33:51+00:00,breast,af3abc1de70be140253ae254ce0dc044e6ac504f,predictions_saved,
2026-12-30T13:33:52+00:00,breast,af3abc1de70be140253ae254ce0dc044e6ac504f,finished,
2026-12-30T13:34:10+00:00,busbra,88693f0018c3ce15f16ea6d6f093717692c4a785,started,
2026-12-30T13:34:10+00:00,busbra,88693f0018c3ce15f16ea6d6f093717692c4a785,checks_passed,1875 images
2026-12-30T13:38:10+00:00,busbra,88693f0018c3ce15f16ea6d6f093717692c4a785,predictions_saved,
2026-12-30T13:38:20+00:00,busbra,88693f0018c3ce15f16ea6d6f093717692c4a785,finished,
```

**Keterbatasan `attempts.csv`:**

- Hanya mencatat percobaan lewat `src/evaluate_external.py`. Jika data dibuka dengan cara lain, file ini tidak akan menunjukkannya.
- File teks biasa di komputer lokal, jadi bisa diedit atau dihapus. Yang membantu hanya riwayat commit, dan commit ini belum di-push.
- Jika proses dimatikan paksa, baris `stopped` tidak sempat tertulis, tetapi baris `started` tetap ada.

Di sesi ini, sebelum percobaan pertama, Claude juga melihat isi `data/external/` (hanya nama dua foldernya) dan menjalankan pemeriksaan pembekuan, yang tidak membaca data luar. Tidak ada gambar atau tabel data luar yang dibuka di luar skrip.

Pemeriksaan lain:

- Jumlah pasien di `predictions.csv` cocok dengan PRD: BrEaST 154 jinak dan 98 ganas, BUS-BRA 722 jinak dan 342 ganas. Tidak ada nilai kosong.
- Selisih terbesar dari scikit-learn: 1,1e-16 di BrEaST dan 1,1e-15 di BUS-BRA.
- Tidak ada ulangan bootstrap yang gagal dihitung (`n_undefined_samples` = 0 di semua baris).

pytest: 201 tes, semua lulus. Dijalankan setelah kedua dataset dinilai, sebagai tujuh proses paralel. Satu peringatan hanya tentang kecepatan pandas.

```
21 passed in 81.75s (0:01:21)
15 passed in 286.34s (0:04:46)
11 passed in 52.34s
6 passed in 170.95s (0:02:50)
7 passed in 358.91s (0:05:58)
9 passed in 406.08s (0:06:46)
132 passed, 1 warning in 344.92s (0:05:44)
```

## Yang tidak sesuai harapan

1. **Threshold BUSI tidak bertahan di data luar.** Sensitivity turun ke 78,0% di BrEaST dan 66,9% di BUS-BRA, padahal dipilih untuk minimal 90% di BUSI.
2. **Model fold 4 jauh lebih lemah di BUS-BRA.** AUROC-nya 0,675 dan sensitivity-nya 46,2%, sedangkan empat fold lain 0,760–0,796 dan 70,3–74,5%. Penyebabnya tidak diselidiki, karena analisis baru setelah skor terlihat tidak diizinkan.

## Keterbatasan

- Penyebab penurunan tidak bisa dipisahkan. Di BUS-BRA, 49 dari 50 gambar sampel memuat teks atau garis ukur, jadi selisihnya tidak bisa dibaca sebagai efek pasien atau alat saja.
- BUSI tidak punya ID pasien. Pasien yang sama mungkin ada di dua fold, sehingga skor BUSI bisa terlalu tinggi dan selisihnya terlalu besar.
- CI tidak mencakup variasi training.
- BrEaST kecil (252 pasien), dan 55 labelnya berasal dari pemantauan lanjutan, bukan biopsi.
- Kalibrasi BUSI dilatih dari model per fold, bukan dari ensemble.

## Butuh keputusan Philip

1. Apakah bagian B lulus, dan apakah commit-nya boleh di-push?
2. **Sebelum push:** apakah `breast/predictions.csv` dan `busbra/predictions.csv` boleh dipublikasikan? Keduanya memuat nama gambar, ID pasien dari dataset, label jinak atau ganas, dan 15 logit. Tidak ada kolom klinis lain dan tidak ada gambar. File ini di-commit supaya setiap angka bisa dilacak, seperti `oof/` di phase sebelumnya.

## Commit

- `af3abc1`: izin membuka data luar
- `88693f0`: hasil BrEaST
- `b68e69a`: hasil BUS-BRA
- Commit sesudahnya: laporan ini
