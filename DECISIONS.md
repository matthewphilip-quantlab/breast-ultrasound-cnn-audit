# Catatan Keputusan

| Tanggal | Keputusan | Alasan | Diputuskan oleh |
|---|---|---|---|
| 2026-12-28 | Kode, komentar, nama file, commit, label grafik, dan README berbahasa Inggris. Laporan dan percakapan berbahasa Indonesia | Permintaan Philip | Philip |
| 2026-12-28 | Tanda `&` di daftar masalah BUSI berarti kemunculan lain dari gambar yang sama | Dinyatakan di Pawłowska dkk. (2023), https://doi.org/10.1016/j.dib.2023.109247 | Sumber data |
| 2026-12-28 | `Annotation` dan `Objection` berlaku untuk semua salinan dalam satu baris | Tidak ditulis di makalah, tetapi dengan aturan ini hitungannya persis sama dengan Tabel 2 dan 3 makalah | Claude, terverifikasi dari angka |
| 2026-12-28 | Gambar yang punya keberatan (axilla, needle, multiclass) dibuang semua salinannya, dengan alasan itu, bukan `duplicate` | Satu-satunya pembacaan yang diuji dan cocok dengan tabel A4 | Claude, terverifikasi dari angka |
| 2026-12-28 | Dari tiap kumpulan salinan tanpa keberatan, yang disimpan adalah file pertama yang tertulis (nomor terkecil) | Sumber tidak menyebutkan salinan mana yang disimpan. Jumlah gambar tidak terpengaruh | Diusulkan Claude, disetujui Philip 2026-12-28 |
| 2026-12-28 | `is_duplicate` benar untuk semua salinan selain yang pertama, termasuk di baris yang punya keberatan | Supaya kolom ini tetap mencatat salinan walaupun alasan utamanya lain | Diusulkan Claude, disetujui Philip 2026-12-28 |
| 2026-12-28 | 200 pasangan untuk diperiksa dipilih dari dua peringkat (perceptual hash dan cosine). Skor pasangan adalah peringkat terbaiknya di antara keduanya | PROMPT_PHASE_1 tidak menyebutkan cara menggabungkan dua ukuran | Diusulkan Claude, disetujui Philip 2026-12-28 |
| 2026-12-28 | Definisi "Kembaran" di PRD bagian 2 diperluas: gambar berbeda dari benjolan yang tampak sama juga dihitung `same`. Diputuskan sebelum ada training | Memisahkan gambar seperti itu ke dua fold tetap bisa membocorkan informasi | Philip |
| 2026-12-28 | Jenis pasangan dicatat: `copy`, `lesion`, atau `unsure`. Philip mengisinya di kolom `note`, lalu disimpan di kolom `pair_type` di `pair_candidates.csv`. Pasangan dari daftar masalah atau checksum diberi `copy` | Supaya salinan dan benjolan yang sama bisa dibedakan | Philip |
| 2026-12-28 | Setelah `pair_review.csv` terisi, hitung `same` pada 50 pasangan dengan kemiripan terendah. Jika lebih dari 5, siapkan 100 pasangan berikutnya untuk diperiksa Philip, lalu berhenti | Memastikan batas 200 pasangan tidak memotong kembaran yang masih banyak | Philip |
| 2026-12-28 | 200 pasangan kandidat diperiksa dengan jalan tengah: Claude menilai semuanya dulu secara buta, lalu Philip memeriksa semua yang dijawab `same` ditambah 30 pasangan acak yang dijawab `different`, tanpa melihat jawaban Claude | Mengurangi jumlah yang harus diperiksa Philip | Philip |
| 2026-12-28 | 40 pasangan acak dinilai ulang. Yang tidak konsisten diubah menjadi `same`/`unsure` | Mengukur konsistensi dan memilih sisi yang aman terhadap kebocoran | Philip |
| 2026-12-28 | Selama penilaian, pasangan diberi kode acak, bukan `pair_id`. Seed: urutan 101, penilaian ulang 202, pemeriksaan Philip 303 | `pair_id` mengikuti peringkat kemiripan, jadi bisa memberi petunjuk | Claude |
| 2026-12-28 21:33 AEDT | Jika jawaban Philip dan Claude untuk satu pasangan berbeda, jawaban Philip yang dipakai. Dicatat sebelum Philip mulai memeriksa | Aturan ditetapkan sebelum ada jawaban Philip, supaya tidak dipengaruhi hasilnya | Philip |
| 2026-12-28 21:33 AEDT | Jika 2 atau lebih dari 30 sampel `different` dijawab `same` oleh Philip, Philip juga memeriksa 114 pasangan `different` sisanya. Dicatat sebelum Philip mulai memeriksa | Kembaran yang terlewat di 114 pasangan itu bisa menyeberang fold | Philip |
