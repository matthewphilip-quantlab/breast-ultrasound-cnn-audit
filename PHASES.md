# Rencana Phase

Setiap phase berhenti di akhir. Phase berikutnya dibuka setelah laporan diaudit dan Philip menyetujuinya.

| Phase | Tujuan | Output | Kriteria lulus |
|---|---|---|---|
| **1. Data dan split** | Memastikan data yang dipakai benar dan tidak ada kembaran yang menyeberang fold | Repo, `manifest_busi.csv`, `groups.csv`, `splits.csv`, catatan data luar | Jumlah gambar cocok dengan PRD. Tidak ada kelompok di dua fold. Data luar sudah dipindahkan |
| **Gerbang: kunci PRD** | Memasukkan masukan ahli | `PRD.md` versi 1.0 dengan tag `prd-v1` | Philip menyetujui |
| **2. Baseline** | Menetapkan skor yang harus dikalahkan CNN dan menguji kode evaluasi | Skor 4 baseline, modul metrik dan bootstrap | Label yang diacak memberi AUROC sekitar 0,5. AUROC sama dengan scikit-learn |
| **3. Model utama** | Melatih ResNet-18 dan EfficientNet-B0 pada data bersih | 15 model per arsitektur, prediksi out-of-fold, threshold | Fold uji tidak pernah dipakai untuk memilih konfigurasi. Hasil bisa diulang dengan seed yang sama |
| **4. Uji H1** | Memisahkan efek split dari efek pembersihan | Skor skenario A, B, C, dan skenario C tanpa mengeluarkan pasangan ragu | Jumlah data latih A sama dengan B. Gambar ujinya identik di ketiga skenario |
| **5. Uji H3 dan teks** | Mencari sinyal di luar benjolan | Skor F, K, K+, M, M+, dan uji coretan | Ukuran kotak sama di semua gambar. Contoh tiap versi sudah diperiksa Philip |
| **6. Tes akhir** | Menguji H2 di data luar | Tag `freeze-v1`, lalu hasil BUS-BRA dan BrEaST | Tag dibuat sebelum data luar dibuka. Tiap dataset dinilai satu kali |
| **7. Laporan** | Menyajikan hasil apa adanya | README, laporan, model card | Setiap angka bisa dilacak ke file hasil. Semua hipotesis dilaporkan, termasuk yang tidak terbukti |

## Kapan harus berhenti dan bertanya

- Jumlah gambar tidak cocok dengan PRD.
- Kurang dari 20 gambar bersih punya kembaran di data mentah. H1 perlu dibahas ulang.
- Ada satu kelompok berisi lebih dari 10% gambar.
- Baseline "ukuran gambar saja" memberi AUROC di atas 0,65. Ukuran gambar mungkin menjadi jalan pintas.
- Kotak H3 menutup lebih dari 50% luas gambar.
- BUS-BRA ternyata memuat teks atau garis ukur di banyak gambar.
