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
