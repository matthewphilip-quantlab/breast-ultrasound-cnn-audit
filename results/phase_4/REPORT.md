# Phase 4/7: Uji H1

**Untuk apa:** mengukur seberapa besar skor naik jika kembaran gambar uji ikut dilatih, terpisah dari efek membuang gambar bermasalah.

**Status:** selesai. Phase 5 belum dimulai dan tidak ada yang di-push.

**Hasil utama: H1 didukung.** Kebocoran kembaran menaikkan AUROC sebesar **0,031** (CI 0,013–0,058), dari 0,945 menjadi 0,976. Jumlah data latih dan gambar ujinya sama. Semua angka BUSI adalah **performa pengembangan**, bukan performa pada pasien baru.

## Kriteria lulus

| Kriteria | Hasil | Bukti |
|---|---|---|
| Jumlah data latih A = B per fold, seed, dan kelas | Lulus | `test_a_and_b_have_equal_counts_per_fold_seed_and_class`, `weights.csv` |
| Gambar uji A, B, C, dan C2 identik | Lulus | `test_all_scenarios_were_scored_on_the_same_test_images` |
| A tidak memuat gambar bersih dari fold ujinya. B tidak memuat gambar purge | Lulus | `test_a_has_no_clean_test_image_and_b_no_purged_image` |
| Kembaran A cocok dengan Phase 1 | Lulus | `test_twins_of_a_match_the_phase_1_report` |
| Gambar yang dibuang dari A acak, sekelas, dan bukan kembaran | Lulus | `test_images_removed_from_a_are_random_and_not_twins`. Daftarnya di `scenario_a_changes.csv` |
| Perkiraan waktu di bawah 6 jam | Lulus | Perkiraan 1,35 jam, kenyataannya 1,55 jam |
| Hasil bisa diulang dengan seed yang sama | Lulus | Tiga training B fold 0 seed 0, di dua proses, memberi bobot identik |
| C sama dengan Phase 3 | Lulus | Diprediksi ulang dari bobot Phase 3. Selisih logit terbesar 0,0 (`run_info.json`) |
| Kode dan checksum di-commit sebelum skor | Lulus | `11cc4ca`, lalu `ac68aae`, lalu skor dihitung |

## Hasil

Dari rata-rata logit 3 seed. AUROC dan AUPRC adalah rata-rata 5 fold pada 457 gambar. CI 95% dari 2.000 bootstrap per kelompok. Pembanding AUPRC adalah prevalence, 0,352.

| Skenario | Data latih | AUROC (CI) | AUPRC (CI) | Brier (CI) |
|---|---|---|---|---|
| A | B + kembaran gambar uji, jumlah tetap | **0,976** (0,960–0,990) | 0,958 (0,928–0,986) | 0,052 (0,037–0,068) |
| B | Mentah, tanpa kembaran | **0,945** (0,913–0,969) | 0,912 (0,869–0,956) | 0,088 (0,063–0,113) |
| C | Bersih, tanpa kembaran (Phase 3) | **0,949** (0,913–0,975) | 0,920 (0,870–0,966) | 0,085 (0,056–0,117) |
| C2 | C + gambar yang dikeluarkan hanya karena ragu | **0,957** (0,932–0,977) | 0,924 (0,883–0,968) | 0,079 (0,055–0,104) |

### Selisih berpasangan

| Perbandingan | Peran | Selisih AUROC (CI) | Selisih AUPRC (CI) | Selisih Brier (CI) |
|---|---|---|---|---|
| **A − B** | **Utama, efek kebocoran** | **0,031 (0,013 sampai 0,058)** | 0,046 (0,021 sampai 0,081) | -0,035 (-0,054 sampai -0,019) |
| B − C | Sekunder, efek pembersihan | -0,004 (-0,013 sampai 0,006) | -0,008 (-0,020 sampai 0,006) | 0,002 (-0,011 sampai 0,015) |
| C2 − C | Sensitivitas, pasangan ragu | 0,008 (-0,003 sampai 0,025) | 0,005 (-0,012 sampai 0,028) | -0,007 (-0,022 sampai 0,007) |

- **A − B:** batas bawah CI di atas 0 dan 135 gambar uji punya kembaran (minimal 20). Menurut tabel PRD, H1 didukung.
- **B − C:** tidak terbukti ada efek pembersihan. Ini gabungan dua hal: gambar bermasalah dibuang dan data latih berkurang.
- **C2 − C:** tidak terbukti ada efek. Ini bukan bukti bahwa pasangan ragu aman. C2 juga punya data latih lebih banyak, jadi kenaikan kecil pun tidak bisa langsung disebut kebocoran.

### Di mana kenaikannya terjadi

A − B dengan logit gabungan antar-fold:

| Gambar uji | Jinak / ganas | AUROC A (CI) | AUROC B (CI) | Selisih (CI) |
|---|---|---|---|---|
| 135, punya kembaran | 94 / 41 | 1,000 (1,000–1,000) | 0,929 (0,862–0,979) | **0,071 (0,021 sampai 0,138)** |
| 322, tidak punya | 202 / 120 | 0,958 (0,934–0,976) | 0,949 (0,919–0,972) | 0,009 (-0,001 sampai 0,022) |

Kenaikan terlihat pada gambar yang punya kembaran. Pada gambar lain tidak terbukti ada kenaikan. CI "1,000–1,000" muncul karena A memisahkan ke-135 gambar tanpa salah urut, jadi bootstrap tidak bisa menunjukkan ketidakpastiannya.

### Pendukung, eksploratif, bukan penentu

Margin = logit A − logit B, dibalik tandanya untuk gambar jinak. Positif berarti A lebih yakin ke arah yang benar.

| Gambar uji | Rata-rata margin (CI) |
|---|---|
| 135, punya kembaran | 2,02 (1,34 sampai 2,79) |
| 322, tidak punya | 0,10 (-0,09 sampai 0,30) |
| Selisih keduanya | 1,92 (1,27 sampai 2,65) |

Arahnya sama dengan hasil utama.

### Selisih AUROC per seed

| Seed | A − B (CI) | B − C (CI) | C2 − C (CI) |
|---|---|---|---|
| 0 | 0,036 (0,015 sampai 0,065) | -0,004 (-0,025 sampai 0,019) | 0,007 (-0,012 sampai 0,033) |
| 1 | 0,025 (0,003 sampai 0,056) | -0,001 (-0,016 sampai 0,013) | 0,011 (-0,008 sampai 0,035) |
| 2 | 0,040 (0,018 sampai 0,072) | -0,012 (-0,029 sampai 0,004) | 0,011 (0,001 sampai 0,023) |

### Sebaran AUROC

| Skenario | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | SD fold | Seed 0 | Seed 1 | Seed 2 | SD seed |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0,979 | 0,980 | 0,998 | 0,994 | 0,929 | 0,028 | 0,972 | 0,966 | 0,974 | 0,004 |
| B | 0,927 | 0,950 | 0,985 | 0,954 | 0,909 | 0,029 | 0,936 | 0,940 | 0,934 | 0,003 |
| C | 0,926 | 0,957 | 0,989 | 0,959 | 0,914 | 0,030 | 0,940 | 0,941 | 0,946 | 0,003 |
| C2 | 0,952 | 0,960 | 0,993 | 0,961 | 0,921 | 0,026 | 0,947 | 0,952 | 0,957 | 0,005 |

A lebih tinggi dari B di kelima fold (0,013 sampai 0,052) dan di ketiga seed.

### Ilustrasi saja: split acak pada 647 gambar mentah

AUROC rata-rata 5 fold **0,974** (SD antar-fold 0,018). Per seed: 0,965, 0,967, dan 0,975. Gambar ujinya berbeda dari A, B, dan C, jadi angka ini tidak boleh dikurangkan dengan skor lain dan tidak dipakai untuk kesimpulan.

## Output mentah

| Fold | Data latih A = B | Jinak | Ganas | Kembaran ditambah = dibuang | C | C2 | Gambar uji | Uji punya kembaran |
|---|---|---|---|---|---|---|---|---|
| 0 | 429 | 297 | 132 | 41 | 311 | 337 | 86 | 33 |
| 1 | 395 | 275 | 120 | 47 | 282 | 310 | 96 | 24 |
| 2 | 409 | 299 | 110 | 47 | 276 | 304 | 97 | 26 |
| 3 | 430 | 303 | 127 | 49 | 311 | 340 | 85 | 31 |
| 4 | 414 | 291 | 123 | 38 | 294 | 322 | 93 | 21 |

Training: 60 model (A, B, C2, ilustrasi; masing-masing 5 fold x 3 seed). Selisih terbesar dari scikit-learn 4,4e-16.

Pemeriksaan setelah skor terlihat, untuk menjelaskan poin 1 di bawah. AUROC jika 135 gambar dibuat sempurna:

```
A auroc 0.9761 twins perfect gives 0.9795 gain 0.0034 pooled twin auroc 1.0
B auroc 0.9451 twins perfect gives 0.975 gain 0.0299 pooled twin auroc 0.9292
C auroc 0.9492 twins perfect gives 0.974 gain 0.0249 pooled twin auroc 0.9481
```

### pytest

137 tes, semua lulus. Dijalankan sebagai empat proses paralel.

```
7 passed in 191.50s (0:03:11)
6 passed in 112.30s (0:01:52)
33 passed in 81.09s (0:01:21)
91 passed in 52.18s
```

## Yang tidak sesuai harapan

1. **Selisih A − B (0,031) lebih besar dari perkiraan kenaikan maksimum (0,025).** Perkiraan itu dihitung dari C, sedangkan pembandingnya B. B lebih lemah dari C pada 135 gambar itu (0,929 dibanding 0,948), jadi ruang naiknya 0,030. Sisanya datang dari gambar tanpa kembaran.
2. **Skenario A sempurna pada 135 gambar.** Ini cocok dengan model yang mengenali gambar yang pernah dilihat, tetapi mekanismenya tidak diuji langsung.
3. **Angka 0,031 berlaku untuk skenario ini saja.** A sengaja memasukkan semua kembaran pasti. Pada split acak biasa hanya sebagian yang bocor, jadi efeknya bisa berbeda.
4. **A punya gambar bersih lebih sedikit dari B** (selisihnya 7–23 gambar per model). Kembaran yang ditambahkan kebanyakan bukan gambar bersih, sedangkan yang dibuang dipilih acak. Jumlah total dan per kelas tetap sama.
5. **Lima gambar uji punya kembaran berlabel lawan di A.** Untuk satu di antaranya, `benign_0179`, semua kembarannya berlabel ganas. Ini bisa mengecilkan efek H1 sedikit.
6. **CI mungkin terlalu sempit**, seperti di Phase 2 dan 3. Bootstrap tidak mencakup variasi training, dan tidak ada koreksi untuk uji berganda.

Setelah skor terlihat, tidak ada yang dilatih ulang atau diubah. PRD, split, purge, dan hasil Phase 1–3 tidak berubah.

**Pilihan Claude yang tidak disebut di instruksi** dicatat di `DECISIONS.md` sebelum training. Bobot ada di `models/phase_4/` dan tidak di-commit.

## Butuh keputusan Philip

Tidak ada yang menghalangi. Mohon audit laporan ini sebelum Phase 5 dibuka.

## Commit

| Hash | Isi |
|---|---|
| `11cc4ca` | Kode, konfigurasi, dan keputusan, sebelum training |
| `ac68aae` | Uji waktu, daftar gambar, dan checksum bobot, sebelum ada skor |

Hasil dan laporan ini masuk di commit sesudahnya.
