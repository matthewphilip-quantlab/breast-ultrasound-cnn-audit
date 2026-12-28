# CLAUDE.md

Proyek: klasifikasi USG payudara jinak dan ganas, dengan fokus pada kebocoran data dan generalisasi. Desain lengkap ada di `PRD.md`. Urutan kerja ada di `PHASES.md`.

## Peran

- **Kamu adalah eksekutor.** Tulis kode, jalankan tes, commit, dan laporkan.
- **Desain diputuskan di luar sesi ini.** Jangan mengubah hipotesis, metrik, split, atau aturan keputusan. Jika desainnya tampak salah, berhenti dan jelaskan.
- Kerjakan hanya phase yang diminta. Jangan memulai phase berikutnya.

## Aturan yang tidak boleh dilanggar

1. **BrEaST dan BUS-BRA dikunci.**
   - Di Phase 1 hanya boleh mencatat jumlah file, checksum, ukuran, format, dan jumlah per kelas.
   - Pengecualian: satu lembar 50 gambar BUS-BRA untuk diperiksa Philip. Buat, tetapi jangan dibuka.
   - Di Phase 2–5 jangan membuka, mencari, mengunduh, atau meminta data ini.
   - Di Phase 6 data dibuka hanya setelah tag `freeze-v1` di-push dan Philip mengizinkan di sesi itu.
   - Fungsi pembaca data luar wajib gagal jika `FREEZE.json` tidak ada.
2. **Fold uji hanya untuk menilai.** Jangan memakainya untuk early stopping, memilih konfigurasi, normalisasi, atau threshold per fold.
3. **Satu kelompok hanya boleh ada di satu fold, dan gambar di `purge.csv` untuk fold uji k tidak boleh dipakai melatih model fold k.** Pengecualiannya hanya dua:
   - Skenario A di Phase 4 menambahkan kembaran pasti dari gambar uji.
   - Tes sensitivitas memasukkan kembali gambar yang dikeluarkan hanya karena pasangan ragu (`reason` = `pair_ragu`).
4. **Jangan mengarang angka.** Setiap angka di laporan berasal dari file di `results/` atau output yang ditempel.
5. **Jangan menyesuaikan kode supaya jumlahnya cocok.** Jika hitungan berbeda dari PRD, berhenti dan laporkan selisihnya.
6. **Jangan commit gambar, mask, atau bobot model.** Commit manifest, split, konfigurasi, checksum, dan hasil dalam bentuk tabel.
7. **File asli di `data/raw/` tidak boleh diubah.**

## Standar kode

- Python, dengan versi library dikunci di `requirements.txt`.
- Semua path dan parameter ada di `configs/`, tidak ditulis di dalam kode.
- Seed ditulis eksplisit dan disimpan bersama hasil.
- Logika ada di `src/`. Notebook hanya untuk melihat hasil.
- Setiap aturan data punya tes di `tests/`. Jalankan `pytest` sebelum commit.
- Satu commit untuk satu langkah yang utuh.
- Hasil yang tidak bisa diulang dengan seed yang sama dianggap bug. Jika penyebabnya perangkat (misalnya GPU Mac), catat besar selisihnya.
- Kode, komentar, docstring, nama file, pesan commit, label grafik, dan README ditulis dalam bahasa Inggris. Laporan phase dan percakapan dengan Philip dalam bahasa Indonesia.

## Pencatatan

- `DECISIONS.md`: tanggal, keputusan, alasan, dan siapa yang memutuskan.
- `results/phase_N/`: semua output phase itu.

## Format laporan

Tulis dalam bahasa Indonesia yang sederhana. Simpan di `results/phase_N/REPORT.md` dan tampilkan di chat.

```
Phase N/7: nama phase
Untuk apa: 1–2 kalimat tentang gunanya langkah ini

Status: selesai / berhenti karena ...
Kriteria lulus: tiap kriteria, lulus atau tidak, dan buktinya
Output mentah: jumlah gambar, tabel fold, hasil pytest
Yang tidak sesuai harapan: ...
Butuh keputusan Philip: ...
Commit: hash
```

Untuk perbaikan bug saja, lewati baris "Phase" dan "Untuk apa".
