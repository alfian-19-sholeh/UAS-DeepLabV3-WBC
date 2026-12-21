# Model Card: DeepLabV3+ (ResNet-34) + ColorJitter untuk Segmentasi Semantik WBC Lintas Domain

## 1. Detail Model
* **Nama Model:** `A1_deeplabv3plus_colorjitter` (DeepLabV3+ dengan *encoder* ResNet-34 pralatih ImageNet)
* **Tugas:** Segmentasi semantik 3 kelas pada citra mikroskop sel darah putih (*White Blood Cell* / WBC):
  * `0`: Latar belakang (*Background*)
  * `1`: Sitoplasma (*Cytoplasm*)
  * `2`: Nukleus (*Nucleus*)
* **Pengembang:** [Nama Lengkap Mahasiswa] ([NIM Mahasiswa]) — Tugas Besar Mata Kuliah Deep Learning for Image (Topik T3)
* **Kerangka Kerja:** PyTorch & `segmentation_models_pytorch` (`smp.DeepLabV3Plus`)
* **Resolusi Masukan:** $256 \times 256$ piksel (RGB, normalisasi ImageNet)
* **Spesifikasi Efisiensi (GPU NVIDIA Tesla T4, `batch_size=1`):**
  * Jumlah Parameter: **22,44 juta**
  * Ukuran Bobot: **85,77 MB**
  * Latensi Inferensi: **$7,15 \pm 0,64\text{ ms}$** ($\approx 140,0\text{ FPS}$)
* **Lisensi:** Akademik / Penelitian Non-Komersial

---

## 2. Tujuan Penggunaan (*Intended Use*)
* **Penggunaan yang Dianjurkan:**
  * Riset akademik dan evaluasi ketahanan pergeseran domain (*domain shift*) pada segmentasi citra hematologi mikroskopik.
  * Prototipe alat bantu segmentasi morfologi WBC (pemisahan inti sel dan sitoplasma) pada citra apusan darah tepi beresolusi tunggal per sel.
* **Penggunaan di Luar Cakupan (*Out-of-Scope*):**
  * **Bukan alat diagnostik klinis mandiri.** Model ini belum melalui uji klinis prospektif maupun persetujuan regulasi medis, sehingga tidak boleh digunakan secara langsung untuk mengambil keputusan medis pasien tanpa verifikasi ahli patologi klinik.
  * Tidak dirancang untuk citra *Whole Slide Imaging* (WSI) multi-sel tanpa tahap deteksi/pemotongan sel tunggal (*single-cell cropping*) terlebih dahulu.

---

## 3. Data Pelatihan & Evaluasi
* **Dataset:** Benchmark WBC **Zheng et al. (2018)** (400 pasangan citra–masker):
  * **Domain 1 (D1):** 300 citra (resolusi rata-rata $118,1 \times 118,2\text{ px}$), pewarnaan cenderung kekuningan dengan variansi kanal biru tinggi ($\sigma_B = 43,76$).
  * **Domain 2 (D2):** 100 citra ($300 \times 300\text{ px}$), sistem CellaVision dengan pewarnaan keunguan seragam ($\sigma_B = 9,70$).
* **Audit Integritas Data:**
  * Pemeriksaan *perceptual hash* (`imagehash.phash`) mendeteksi 1 duplikat persis dan 2 pasangan sangat mirip pada D1. Ketiga citra pasangan (`id 112, 166, 158`) dipindahkan ke subset latih pada `split_skenario_A_D1_to_D2_clean.csv` sehingga verifikasi ulang memastikan **0 duplikat antar-subset**.
* **Strategi Pelatihan:**
  * 30 *epoch*, AdamW ($\text{lr}=10^{-4}$, *weight decay* $=10^{-4}$), *loss* gabungan Cross-Entropy + Dice Loss.
  * Augmentasi: *HorizontalFlip*, *VerticalFlip*, *RandomRotate90*, dan **ColorJitter** (`brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08, p=0.8`).

---

## 4. Ringkasan Performa Kuantitatif (3 Seed: 42, 102, 202)
Seluruh metrik dihitung per citra lalu dirata-ratakan lintas 3 *seed* (Rerata $\pm$ SD):

| Skenario Uji | In-Domain mIoU | Cross-Domain mIoU | Cross Dice Sitoplasma | Cross Dice Nukleus | Cross HD95 Sito / Nuk (px) | Domain Gap ($\Delta$ mIoU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1 $\rightarrow$ D2** (Model Utama) | $0,8992 \pm 0,0011$ | **$0,7140 \pm 0,0144$** | **$0,6986 \pm 0,0182$** | **$0,9154 \pm 0,0100$** | $27,75 / 15,52$ | **$0,1853 \pm 0,0135$** |
| **D2 $\rightarrow$ D1** (Arah Balik) | $0,8458 \pm 0,0104$ | $0,6232 \pm 0,0549$ | $0,6090 \pm 0,0608$ | $0,8236 \pm 0,0533$ | $28,04 / 16,06$ | $0,2227 \pm 0,0636$ |

*(Sebagai perbandingan, baseline DeepLabV3+ tanpa ColorJitter hanya mencapai Cross-Domain mIoU $0,6590$ pada D1 $\rightarrow$ D2 dan $0,3118$ pada D2 $\rightarrow$ D1.)*

---

## 5. Keterbatasan, Risiko, dan Rekomendasi Mitigasi
1. **Kerentanan Kelas Sitoplasma Lintas Domain:** Meskipun ColorJitter memangkas *Domain Gap* secara signifikan, kelas sitoplasma masih jauh lebih rentan dibandingkan nukleus pada citra ekstrem lintas domain (4 kasus terburuk D2 mencatat mIoU $0,2984\text{--}0,3857$).
2. **Sensitivitas Skala Sel dan Eritrosit Menempel:** Analisis galeri kesalahan dan **Seg-Grad-CAM** menunjukkan kesalahan sering muncul ketika ukuran relatif sel berubah drastis atau eritrosit menempel langsung pada membran sitoplasma.
3. **Catatan Normalisasi Reinhard:** Jika digunakan sebagai alternatif pada domain sumber yang homogen (seperti D2 $\rightarrow$ D1), normalisasi Reinhard efektif ($0,6322$ Cross mIoU), tetapi **tidak disarankan** bila statistik referensi domain sumber memiliki variansi warna tinggi seperti D1.
4. **Rekomendasi Praktis:** Lakukan kalibrasi atau *fine-tuning* ringan pada sampel lokal sebelum menerapkan model di laboratorium baru, serta tampilkan *overlay* prediksi agar analis manusia dapat memverifikasi batas sitoplasma.
