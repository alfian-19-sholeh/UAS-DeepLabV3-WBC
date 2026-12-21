# Evaluasi Ketahanan Pergeseran Domain pada Segmentasi Semantik Sel Darah Putih (WBC)

Repositori ini berisi kode eksperimen, berkas pembagian data bebas kebocoran (*leakage-free splits*), hasil evaluasi 3-*seed*, visualisasi analisis kesalahan, serta laporan akhir untuk **Tugas Besar Deep Learning for Image (Topik T3)**.

## Ringkasan Proyek
Penelitian ini mengukur ketahanan pergeseran domain (*domain shift*) dua arsitektur segmentasi semantik (**U-Net** dan **DeepLabV3+** dengan *backbone* **ResNet-34**) pada dataset **WBC Zheng et al. (2018)** secara dua arah (**D1 $\rightarrow$ D2** dan **D2 $\rightarrow$ D1**), disertai ablasi dua faktor:
1. **Ablasi 1 (Domain Warna):** Tanpa augmentasi warna vs **ColorJitter** vs **Normalisasi Pewarnaan Reinhard (CIE LAB)**.
2. **Ablasi 2 (Strategi Fine-Tuning):** *Full Fine-Tuning* vs *Frozen Encoder*.

### Temuan Utama (Uji Final 3 Seed)
* **Audit Kebocoran (pHash):** Terdeteksi dan dibersihkan 3 pasangan duplikat/sangat mirip pada D1 (`id 139–112`, `171–166`, `157–158`) sehingga evaluasi 100% bebas kebocoran.
* **ColorJitter paling konsisten di kedua arah:** Menaikkan Cross-Domain mIoU DeepLabV3+ dari `0,6590` menjadi **`0,7140 ± 0,0144`** (D1 $\rightarrow$ D2) dan dari `0,3118` menjadi **`0,6232 ± 0,0549`** (D2 $\rightarrow$ D1).
* **Asimetri Normalisasi Reinhard:** Unggul pada arah D2 $\rightarrow$ D1 (`0,6322 ± 0,0264`; HD95 nukleus `9,01 px`) namun turun pada D1 $\rightarrow$ D2 (`0,6086`) karena variansi warna referensi D1 yang tinggi ($\sigma_B = 43,76$).
* **Efisiensi:** DeepLabV3+ lebih ringkas (`22,44M` parameter, `85,77 MB`, `7,15 ms` / `140,0 FPS` pada GPU T4) dibanding U-Net (`24,44M`, `93,39 MB`, `7,19 ms`).

---

## Struktur Repositori
```text
Tubes_CVL_T3/
├── notebooks/
│   └── Tubes_CVL_T3_WBC_DomainShift.ipynb   # Notebook utama Google Colab (Sel 1–17)
├── m2_outputs/
│   ├── split_skenario_A_D1_to_D2_clean.csv  # Split bersih D1->D2 (0 duplikat)
│   ├── split_skenario_B_D2_to_D1.csv        # Split bersih D2->D1 (0 duplikat)
│   ├── eda_summary.csv                      # Statistik EDA per citra
│   ├── ringkasan_M3A_validasi.csv           # Hasil validasi M3-A (seed 42)
│   ├── ringkasan_uji_final_3seed.csv        # Hasil uji final M3-B (3 seed)
│   ├── efisiensi_model.csv                  # Hasil latensi & parameter (GPU T4)
│   ├── verifikasi_20_masker.png             # Overlay 20 sampel acak D1 & D2
│   ├── eda_domain_shift.png                 # Grafik distribusi kelas & warna RGB
│   ├── inspeksi_duplikat_D1.png             # Visualisasi 3 pasangan duplikat D1
│   ├── galeri_kesalahan_8_kasus.png         # 4 kasus terburuk in-domain & 4 cross-domain
│   └── gradcam_analisis.png                 # Peta aktivasi Seg-Grad-CAM
├── docs/
│   ├── Laporan_Akhir_M3_SINTA2_T3_WBC.docx  # Laporan akhir format artikel SINTA 2
│   └── slide_presentasi.md                  # Materi slide presentasi akhir
├── MODEL_CARD.md                            # Model Card model terbaik
└── README.md                                # Dokumentasi repositori ini
```

---

## Cara Reproduksi Eksperimen

### 1. Persiapan Dataset
1. Unduh dataset **Zheng et al. (2018)** dari Mendeley Data (`https://data.mendeley.com/datasets/w7cvnmn4c5/1`).
2. Unggah berkas `Dataset 1.rar` dan `Dataset 2.rar` ke folder Google Drive `/MyDrive/Tubes_CVL_T3/`.

### 2. Lingkungan & Dependensi
Eksperimen dijalankan di **Google Colab (GPU NVIDIA Tesla T4)** dengan pustaka utama:
```bash
pip install torch torchvision segmentation-models-pytorch albumentations imagehash opencv-python-headless scipy pandas matplotlib seaborn scikit-learn
```

### 3. Urutan Menjalankan Notebook
1. **Sel 1–6 (Audit Data & EDA):** Mount Drive, ekstrak `.rar`, verifikasi 20 masker, EDA warna/resolusi, pembuatan *split* awal (`seed 42`), dan cek duplikat pHash.
2. **Sel 7–10 (Baseline M2):** Pelatihan awal U-Net (R1) pada set validasi.
3. **Sel 11–14 (M3-A — Pembersihan & Ablasi):** Pembersihan 3 duplikat D1 (`split_skenario_A_D1_to_D2_clean.csv`), pelatihan R1 Clean, R2 (DeepLabV3+), Ablasi 1 (`ColorJitter` & `StainNorm`), dan Ablasi 2 (`Frozen Encoder`). *Tips: salin folder `data` ke disk lokal `/content/local_data` untuk menghindari bottleneck I/O Google Drive.*
4. **Sel 15–17 (M3-B — Evaluasi Final 3 Seed):** Pelatihan `seed 102` dan `202`, evaluasi satu kali pada `test_in_domain` & `test_cross_domain`, uji efisiensi `batch_size=1`, pembuatan galeri 8 kasus kesalahan, dan visualisasi Seg-Grad-CAM.

---

## Sitasi Dataset
Jika menggunakan dataset ini, silakan sitasi publikasi asli:
> X. Zheng, Y. Wang, G. Wang, and J. Liu, "Fast and robust segmentation of white blood cell images by self-supervised learning," *Micron*, vol. 107, pp. 55–71, 2018.
