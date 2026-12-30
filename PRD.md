# PRD: Klasifikasi USG Payudara, Audit Kebocoran dan Generalisasi

**Versi:** 1.1 (30 Desember 2026)
**Status:** terkunci. Versi 1.0 (28 Desember 2026, tag `prd-v1`) dikunci sebelum ada model yang dilatih, jadi belum ada hasil.
**Perubahan di versi 1.1:** hanya rincian H3, yaitu ukuran kotak, warna penutup dan latar, dan satu keterbatasan baru. Diubah setelah Phase 4 dan sebelum ada training Phase 5, berdasarkan ukuran mask. Perbandingan utama dan aturan keputusan H3 tidak berubah.
**Perubahan setelah dikunci:** rincian H3 masih boleh diubah karena masukan ahli sampai Phase 5 dimulai. Setiap perubahan dicatat di `DECISIONS.md` beserta alasannya.

## 1. Tujuan

Mengukur dua hal pada CNN yang membedakan benjolan payudara jinak dan ganas dari gambar USG:

1. Seberapa besar skor naik semu karena gambar dobel.
2. Seberapa besar skor turun saat model diuji pada pasien dari negara lain.

Skor tinggi bukan tujuan. Hasil yang jelek tetap dilaporkan. Ini proyek portofolio dan riset, bukan alat diagnosis.

## 2. Data

| | BUSI (Mesir) | BUS-BRA (Brasil) | BrEaST (Polandia) |
|---|---|---|---|
| Peran | Latih dan validasi | Tes luar 2, sekunder untuk H2, dikunci | Tes luar 1, penentu H2, dikunci |
| Asal | 600 pasien, 780 gambar | 1.064 pasien, 1.875 gambar | 256 pasien, 256 gambar |
| Dipakai | 457 gambar: 296 jinak, 161 ganas | 1.064 pasien: 722 jinak, 342 ganas | 252 gambar: 154 jinak, 98 ganas |
| ID pasien | Tidak ada | Ada (diverifikasi di Phase 1) | Ada, satu gambar per pasien |
| Asal label | Tidak dijelaskan di makalahnya | Biopsi | 197 biopsi, 55 pemantauan lanjutan |
| Teks atau garis ukur | 125 dari 457 gambar | Ada di 49 dari 50 gambar sampel acak, dihitung oleh Claude (chat) dari lembar yang dikirim Philip | Sudah disaring, tidak ada |

### Pembersihan BUSI

Memakai daftar masalah dari Pawłowska dkk. (2023):

| Kelas | Asli | Dobel | Ketiak | Jarum | Label bertentangan | Sisa | Sisa tanpa teks |
|---|---|---|---|---|---|---|---|
| Jinak | 437 | 103 | 28 | 0 | 10 | 296 | 205 |
| Ganas | 210 | 22 | 15 | 5 | 7 | 161 | 127 |

Istilah yang dipakai di seluruh dokumen:

- **Data mentah:** 647 gambar jinak dan ganas sebelum dibersihkan.
- **Data bersih:** 457 gambar setelah dibersihkan.
- **Salinan:** gambar yang sama menurut daftar masalah atau checksum. Wakil tiap kumpulan salinan adalah gambar bersihnya. Jika tidak ada, wakilnya gambar dengan nomor file terkecil.
- **Kembaran pasti:** pasangan salinan, atau pasangan yang dinilai Philip sebagai salinan atau benjolan yang tampak sama.
- **Kembaran berantai:** gambar yang terhubung lewat rantai kembaran pasti, misalnya A–B dan B–C, walaupun A–C tidak tercatat sebagai pasangan.
- **Pasangan ragu:** pasangan kandidat yang dijawab "tidak yakin" oleh Philip, atau belum ia periksa.
- **Kelompok:** gambar yang wakilnya sekelas dan berada di blok 10 nomor file yang sama (1–10, 11–20, dan seterusnya). Salinan selalu ikut kelompok wakilnya. Kembaran pasti lain dan pasangan ragu tidak menggabungkan kelompok. Kelompok bukan jaminan "satu benjolan" atau "satu pasien".
- **Daftar pengecualian** (`purge.csv`): gambar di luar fold uji yang tidak boleh dipakai melatih model untuk fold itu. Isinya setiap gambar yang:
  - berpasangan pasti atau ragu dengan gambar uji bersih, termasuk semua salinan dari kedua gambar itu,
  - menjadi kembaran berantai dari gambar uji bersih, atau
  - wakilnya sekelas dan nomor filenya berselisih 1 atau 2 dari wakil gambar uji.

Kelas normal tidak dipakai karena BrEaST hanya punya 4 gambar normal.

## 3. Hipotesis dan aturan keputusan

Setiap hipotesis punya satu perbandingan utama. CI berarti interval kepercayaan 95%. Tidak ada koreksi untuk uji berganda, dan hal ini ditulis di laporan.

### H1. Kebocoran menaikkan skor

Tiga skenario dinilai pada **457 gambar bersih yang sama dengan fold yang sama**. Hanya data latihnya yang berubah.

| Skenario | Data latih untuk fold uji k |
|---|---|
| B | Semua gambar mentah di luar fold k dan di luar daftar pengecualian untuk fold k |
| A | B ditambah kembaran pasti dari gambar uji, termasuk yang berantai dan semua salinannya. Gambar bersih yang juga ada di fold k **tidak** ditambahkan. Lalu dikurangi gambar acak sekelas yang bukan kembaran sebanyak tambahannya, supaya jumlahnya sama dengan B |
| C | Hanya gambar bersih dari B |

- **Utama:** AUROC(A) − AUROC(B), yaitu efek split.
- **Sekunder:** AUROC(B) − AUROC(C), yaitu efek pembersihan, termasuk efek data yang berkurang. Lalu A − B khusus pada gambar uji yang punya kembaran.
- **Ilustrasi saja:** split acak di data mentah, dinilai pada data mentah, seperti di banyak makalah.

| Hasil | Kesimpulan |
|---|---|
| Batas bawah CI > 0 | H1 didukung |
| CI memuat 0 | Tidak terbukti. Selisih di bawah sekitar 0,02–0,05 memang sulit terdeteksi |
| Batas atas CI < 0 | Berlawanan dengan H1 |
| Kurang dari 20 gambar uji punya kembaran | H1 hanya dilaporkan deskriptif |

### H2. Skor turun di data luar

- **Utama, penentu H2:** AUROC(BUSI, 332 gambar uji tanpa teks) − AUROC(BrEaST). Keduanya memakai model per fold, lalu dirata-ratakan.
- **Sekunder:** AUROC(BUSI, 457 gambar) − AUROC(BUS-BRA), dilaporkan sebagai estimasi dan CI. Selisih ini disebut **gabungan pergeseran, termasuk teks dan garis ukur**.
- **Alasan:** 49 dari 50 sampel BUS-BRA memuat teks atau garis ukur, sedangkan BrEaST tidak. Diputuskan sebelum ada training.
- **Aturan setara:** model yang dinilai sama jenisnya di kedua sisi. Rata-ratakan logit 3 seed per fold, hitung AUROC tiap fold, lalu rata-ratakan kelima fold. Ensemble 15 model tidak dipakai untuk H2, karena ensemble menaikkan skor data luar saja.
- **Satu gambar per pasien di BUS-BRA:** ambil satu gambar acak per pasien, ulangi 200 kali, lalu rata-ratakan AUROC-nya. Merata-ratakan beberapa gambar per pasien hanya dilaporkan sebagai hasil tambahan, karena BUSI dinilai per gambar.

| Hasil | Kesimpulan |
|---|---|
| Batas bawah CI > 0 | H2 didukung |
| CI memuat 0 | Tidak terbukti. Ini bukan bukti bahwa skornya sama |
| Batas atas CI < 0 | Berlawanan dengan H2 |

Perbandingan utama mengukur **gabungan** perbedaan negara, alat, jenis pasien, dan cara pelabelan pada gambar uji tanpa teks. Perbandingan sekunder juga memuat perbedaan teks dan garis ukur. Penyebabnya tidak dipisahkan.

Power dari simulasi (skor buatan berdistribusi normal, dua sisi 5%, AUROC BUSI 0,90 dan 0,85):

| Data luar | Selisih untuk power 80% | Power jika selisih asli 0,07 |
|---|---|---|
| BrEaST, 252 (utama, BUSI 332 gambar tanpa teks) | 0,09–0,105 | 48–64% |
| BUS-BRA, 1.064 pasien (sekunder, BUSI 457 gambar) | 0,055–0,07 | 83–93% |

Simulasi ini belum memasukkan variasi antar-training dan pasien berulang di BUSI, jadi power sebenarnya lebih rendah.

### H3. Ada informasi di luar benjolan

Model dilatih ulang untuk tiap versi gambar:

| Kode | Isi gambar |
|---|---|
| F | Utuh |
| K | Benjolan ditutup kotak abu-abu |
| K+ | Kotak ditambah kolom selebar kotak sampai tepi bawah isi gambar |
| M | Kotak abu-abu saja di latar hitam polos |
| M+ | Kotak dan kolom abu-abu saja di latar hitam polos |

- Kotak berbentuk persegi, berukuran sama di semua gambar, dan berpusat di tengah kotak pembatas mask. Jika mask lebih dari satu, semuanya digabung. Sisinya adalah persentil 80 dari sisi terpanjang benjolan, dihitung setelah gambar diubah ke ukuran input: 128 piksel, atau 33% kanvas. Persentil 95 (181 piksel) tidak dipakai karena menutup 65% kanvas, melewati batas 50%.
- Kotak dipotong di tepi isi gambar, jadi tidak pernah menutupi padding.
- Warna penutup abu-abu 114, bukan hitam, karena hitam mirip bayangan USG. Penutup dipasang sebelum augmentasi.
- Benjolan yang lebih besar dari kotak dikeluarkan dari **semua** versi, termasuk F.
- Jika kotak menutup lebih dari 50% luas gambar, berhenti dan bahas ulang.

**Utama:** AUROC(K) − AUROC(M).

| Hasil | Kesimpulan |
|---|---|
| Batas bawah CI (K − M) > 0 | Ada informasi di luar benjolan. Sebagian bisa sah secara klinis, misalnya bayangan |
| Batas bawah CI (K+ − M+) > 0 juga | Dugaan jalan pintas lebih kuat, tetapi belum terbukti |
| CI (K − M) memuat 0 | Tidak terbukti |

### Uji tambahan: teks dan garis ukur

- **Utama:** tempel teks dan garis ukur buatan pada gambar uji yang bersih dari teks, lalu ukur perubahan logit pada gambar yang sama. Jika CI rata-rata perubahan tidak memuat 0, model terpengaruh coretan.
- **Pembanding:** model yang dilatih hanya pada 332 gambar tanpa teks.
- **Konteks:** ada tidaknya teks saja memberi AUROC sekitar 0,55 (31% jinak, 21% ganas).

## 4. Metode

1. **Input:** grayscale 224 × 224 disalin ke 3 kanal. Rasio gambar dipertahankan dan sisanya diberi padding, karena rasio tinggi-lebar benjolan adalah tanda klinis. Kanal transparan digabung ke latar hitam.
2. **Split:** stratified 5-fold per kelompok pada 647 gambar mentah, dengan satu susunan fold tetap. Stratifikasi memakai kelas, status bersih, dan ada tidaknya teks. Untuk tiap fold uji, gambar di daftar pengecualian dikeluarkan dari data latih.
3. **Seed:** 3 seed training per fold. Ada 5 × 3 = 15 model per konfigurasi.
4. **Baseline:** prevalence; ukuran gambar saja; fitur tekstur; fitur ResNet-18 beku + logistic regression.
5. **Model utama:** fine-tune ResNet-18 pada data bersih (skenario C). Pembanding: EfficientNet-B0.
6. **Pemilihan konfigurasi:** paling banyak 4 konfigurasi, dipilih terpisah untuk tiap fold luar memakai validasi yang diambil dari dalam data latihnya. Fold uji tidak pernah dipakai untuk early stopping atau memilih konfigurasi. Skenario A dan B memakai konfigurasi yang sama dengan C.
7. **Threshold:** titik dengan sensitivity minimal 90% pada logit out-of-fold BUSI (rata-rata 3 seed). Dipakai apa adanya di data luar pada model per fold, lalu dirata-ratakan.
8. **Model akhir:** rata-rata logit dari 15 model ResNet-18. Angka ini dilaporkan sebagai performa utama di data luar, terpisah dari H2.

### Tes sensitivitas untuk BUSI tanpa ID pasien

1. Cari gambar mirip dengan perceptual hash, embedding, dan korelasi piksel. Label hanya dipakai untuk memilih 50 dari 350 pasangan kandidat, yaitu yang sekelas dan bernomor file berdekatan. Philip memeriksa 137 pasangan. Sisanya, 213 pasangan, diperlakukan sebagai ragu.
2. Ulangi skenario C tanpa mengeluarkan pasangan ragu. Gambar yang dikeluarkan karena kembaran pasti, kembaran berantai, atau nomor file berdekatan tetap dikeluarkan.
3. Laporkan batas risiko. Dengan asumsi 1,3 gambar per pasien (780/600), sekitar 34% gambar uji punya saudara di data latih. Dalam kasus terburuk, AUROC asli 0,85 bisa terlihat sekitar 0,93.

Skor BUSI selalu disebut **performa pengembangan**, bukan performa pada pasien baru.

## 5. Metrik

| Metrik | Aturan |
|---|---|
| AUROC | Utama. Rata-rata per fold |
| AUPRC | Selalu bersama prevalence. Tidak dibandingkan langsung antar-dataset |
| Brier score dan calibration | Slope, intercept, dan grafik calibration. Kalibrasi hanya dilatih di BUSI |
| Sensitivity dan specificity | Pada threshold tetap, dengan CI. Tidak ada status lulus atau gagal |

CI memakai bootstrap 2.000 kali. Unitnya kelompok di BUSI dan pasien di data luar. Selisih pada gambar yang sama dihitung berpasangan. Sebaran antar-fold dan antar-seed selalu dilaporkan, karena bootstrap ini tidak mencakup variasi training.

## 6. Penguncian data luar

1. BUS-BRA dan BrEaST hanya boleh dicatat jumlah, checksum, ukuran, dan format filenya di Phase 1. Pengecualiannya satu lembar 50 gambar acak BUS-BRA tanpa label untuk mencari teks atau garis ukur. Lembar itu dikirim Philip dan dihitung oleh Claude (chat).
2. Setelah itu Philip memindahkannya ke tempat yang tidak bisa diakses Claude Code.
3. Sebelum dibuka, yang dibekukan dan di-push ke GitHub: bobot model (checksum), threshold, preprocessing, kalibrasi, dan skrip evaluasi. Commit diberi tag `freeze-v1`.
4. Tiap data luar dinilai **satu kali**. Jika ada bug teknis, perbaikannya dicatat, dan hasil sebelum dan sesudahnya sama-sama dilaporkan.

## 7. Keterbatasan

- BUSI tidak punya ID pasien, jadi pasien yang sama mungkin ada di dua fold.
- Rantai kembaran terpanjang berisi 17 gambar dan mungkin tidak semuanya benjolan yang sama. Akibatnya, efek H1 bisa terlihat lebih kecil dari yang sebenarnya.
- Data latihnya kecil.
- H3 hanya berlaku untuk benjolan kecil sampai sedang. Sekitar 91 dari 457 gambar, yang benjolannya lebih besar dari kotak, dikeluarkan dari semua versi.
- Asal label BUSI tidak dijelaskan.
- Penyebab penurunan di data luar tidak bisa dipisahkan.
- Penentu H2 memakai BrEaST yang kecil. Jika selisih aslinya 0,07, power-nya hanya 48–64%, jadi hasil "tidak terbukti" cukup mungkin walaupun skornya memang turun.
- Hampir semua sampel BUS-BRA (49 dari 50) memuat teks atau garis ukur, jadi selisih ke BUS-BRA tidak bisa dibaca sebagai efek perbedaan pasien atau alat saja.
- Tidak ada data Australia.

## 8. Di luar cakupan

- Segmentasi dengan U-Net (versi 2)
- Kelas normal dan kategori BI-RADS
- Menggabungkan dataset untuk training
- Penggunaan klinis atau aplikasi untuk pasien

## 9. Sumber

- BUSI: Al-Dhabyani dkk., https://doi.org/10.1016/j.dib.2019.104863
- Masalah di BUSI: Pawłowska dkk., https://doi.org/10.1016/j.dib.2023.109247. Daftar file: https://doi.org/10.17632/k8t3gnx9h6.1
- BrEaST: Pawłowska dkk., https://doi.org/10.1038/s41597-024-02984-z
- BUS-BRA: Gómez-Flores dkk., https://doi.org/10.1002/mp.16812. Data: https://zenodo.org/records/8231412
- Benchmark serupa tanpa penyaringan gambar dobel: Wang, https://doi.org/10.3390/diagnostics16101537
