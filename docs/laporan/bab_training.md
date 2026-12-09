# Bab Training LoRA

> **Draf oleh Zafira** (ML/Fine-Tuning + Deployment). Bagian bertanda **[SCREENSHOT]** masih perlu diisi gambar dari `docs/screenshot/training/`. Semua angka diambil dari `docs/hasil/` dan `training/TRAINING.md`.

## 1. Tujuan

Tahap ini melatih adapter LoRA di atas Stable Diffusion XL (SDXL) Base 1.0 supaya model bisa menghasilkan foto empat kue tradisional Indonesia: klepon, serabi, dadar gulung, dan kue lapis. Tanpa fine-tuning, SDXL sering salah. Serabi digambar sebagai pancake barat, dan kue lapis sebagai layer cake atau red velvet.

## 2. Gambaran alur

```
data/kue_v1/train/  ──►  latih.py + configs/<run>.json  ──►  outputs/<run>/
 (116 foto + metadata.jsonl)   (skrip resmi Diffusers)          ├─ pytorch_lora_weights.safetensors
                                                                ├─ checkpoint-250, -500, ..., -1500
                                                                └─ logs/ (TensorBoard)
                                           plot_loss.py  ──►  kurva_loss.png
                                           galeri.py     ──►  galeri.png (sampel per checkpoint)
                                           banding_kandidat.py ──► pemilihan model final
```

Training memakai skrip resmi Diffusers `train_text_to_image_lora_sdxl.py` versi 0.43.0. Skrip pembungkus `training/latih.py` melakukan beberapa hal:
- mengunduh skrip resmi itu sesuai versi diffusers yang terpasang
- membaca konfigurasi dari file JSON
- mencatat waktu training dan puncak VRAM ke `ringkasan.json`

Dengan begitu setiap run tercatat lengkap dan bisa diulang.

## 3. Konsep singkat LoRA

LoRA (*Low-Rank Adaptation*) tidak mengubah bobot asli model. Untuk setiap matriks bobot yang dipilih, LoRA menambahkan dua matriks kecil A dan B dengan dimensi dalam sebesar *rank* (r). Perubahan bobot didekati dengan hasil kali B × A.

Yang dilatih hanya kedua matriks kecil itu. Akibatnya:
- **Hemat memori.** Bobot SDXL (UNet sekitar 2,6 miliar parameter) dibekukan, jadi optimizer hanya menyimpan state untuk parameter LoRA.
- **File hasil kecil.** Ukurannya 22–89 MB, sedangkan SDXL penuh sekitar 7 GB.
- **Mudah dinyalakan dan dimatikan.** Demo bisa membandingkan SDXL dengan dan tanpa LoRA memakai satu salinan model di VRAM.

Pada proyek ini LoRA dipasang di lapisan attention UNet (`to_q`, `to_k`, `to_v`, `to_out.0`) dengan alpha = rank. Text encoder tidak dilatih.

## 4. Lingkungan

| Komponen | Versi |
|---|---|
| GPU | NVIDIA RTX 5060 Ti 16 GB |
| Python | 3.12.10 (venv) |
| PyTorch | 2.11.0 dengan CUDA 12.8 |
| diffusers / transformers / peft / accelerate | 0.43.0 / 5.26.0 / 0.22.0 / 1.16.0 |
| bitsandbytes | 0.50.2 (untuk Adam 8-bit) |

Langkah pemasangan lengkap ada di bab Setup Lingkungan (`training/SETUP.md`).

## 5. Dataset yang dipakai

Dataset `kue_v1` disiapkan Safira (rincian di bab Dataset):
- 116 foto training: dadar gulung 30, klepon 29, kue lapis 32, serabi 25
- 16 foto holdout yang tidak ikut training
- semua foto berukuran 1024 × 1024

Setiap foto punya caption berbahasa Inggris di `metadata.jsonl` dengan pola:

```
a photo of <kue>, <deskripsi bentuk, warna, alas, sudut>
```

Contoh: `a photo of serabi, round white rice flour pancakes with holey surface in coconut palm sugar sauce, pandan leaf, white plate`.

## 6. Hyperparameter baseline

| Parameter | Nilai | Alasan |
|---|---|---|
| `rank` | 16 | Kapasitas cukup untuk 4 objek baru, file tetap kecil |
| `learning_rate` | 1e-4, constant | Nilai umum untuk LoRA SDXL |
| `train_batch_size` × `gradient_accumulation_steps` | 1 × 4 | Batch efektif 4 tanpa melebihi VRAM |
| `max_train_steps` | 1500 | 1500 × 4 = 6000 gambar dilihat, sekitar 52 kali per foto |
| `checkpointing_steps` | 250 | Bahan galeri per checkpoint dan cadangan kalau training terhenti |
| `gradient_checkpointing`, `use_8bit_adam` | aktif | Hemat VRAM |
| `mixed_precision` | bf16 | Didukung RTX 5060 Ti dan lebih stabil dari fp16 |
| `resolution` | 1024 | Resolusi asli SDXL |
| `random_flip` | aktif | Augmentasi ringan, karena kue tidak punya arah kiri atau kanan |
| `seed` | 42 | Supaya hasil bisa diulang |

Konfigurasi disimpan di `training/configs/r16_baseline.json`. Setiap eksperimen mengubah **satu** nilai saja dari baseline. Contohnya `r8.json` hanya berisi `"rank": 8`.

## 7. Menjalankan training

### 7.1 Tes asap

Sebelum dataset asli siap, training diuji dengan data dummy untuk memastikan prosesnya berjalan dan muat di VRAM:

```powershell
python training/buat_dummy.py
python training/latih.py training/configs/tes_dummy.json
```

Hasilnya 6,72 detik per langkah (1 langkah = 4 gambar). Dari angka ini, satu run 1500 langkah diperkirakan sekitar 2,8 jam.

**[SCREENSHOT]** terminal tes asap.

### 7.2 Run utama

```powershell
python training/latih.py training/configs/r16_baseline.json
```

Kalau training terhenti di tengah jalan, misalnya karena mati listrik, training bisa dilanjutkan dari checkpoint terakhir dengan menambahkan `--lanjut`.

**[SCREENSHOT]** terminal saat training berjalan (progress bar `Steps`), dan pesan akhir `Selesai dalam ... menit. Puncak VRAM ... GB`.

### 7.3 Kurva loss dan galeri

```powershell
python training/plot_loss.py outputs/r16_baseline
python training/galeri.py outputs/r16_baseline --prompt "..." --prompt "..."
```

- `plot_loss.py` membaca log TensorBoard dan menggambar kurva loss beserta versi yang dihaluskan.
- `galeri.py` membuat gambar dengan prompt dan seed yang sama dari SDXL polos, tiap checkpoint, dan LoRA akhir. Dari galeri terlihat bagaimana model berubah selama training.

![Galeri r8](../hasil/r8/galeri.jpg)

*Gambar: galeri run r8. Kolom pertama SDXL polos, lalu checkpoint langkah 250 sampai 1500.*

## 8. Eksperimen

Empat run dijalankan bergantian di PC yang sama:

| Run | Rank | LR | Waktu | Puncak VRAM | File LoRA | Loss halus (awal → akhir) |
|---|---|---|---|---|---|---|
| r16_baseline | 16 | 1e-4 | 164,7 menit | 10,9 GB | 44,5 MB | 0,161 → 0,149 |
| r8 | 8 | 1e-4 | 165,2 menit | 11,0 GB | 22,3 MB | 0,158 → 0,147 |
| r32 | 32 | 1e-4 | 163,4 menit | 11,1 GB | 88,8 MB | 0,161 → 0,149 |
| lr5e-5 | 16 | 5e-5 | 169,0 menit | 10,9 GB | 44,5 MB | 0,161 → 0,150 |

![Kurva loss tiga rank](../hasil/banding_rank.png)

*Gambar: kurva loss r8, r16, dan r32.*

### Temuan

1. **Rank hampir tidak memengaruhi waktu dan VRAM.** Beban utama ada di UNet SDXL yang dibekukan. Yang berubah jelas hanya ukuran file, yang sebanding dengan rank.
2. **Rank besar tidak memberi hasil yang jelas lebih baik.** Dengan 116 foto dan 4 jenis kue, rank 8 sudah cukup menangkap bentuk dan tekstur kue.
3. **Loss tidak bisa dipakai untuk memilih run.** Kurva keempat run hampir berimpit. Penyebabnya, seed yang sama membuat tiap langkah memakai tingkat noise (*timestep*) yang sama. Loss diffusion juga memang naik-turun karena timestep diambil acak. Karena itu pemilihan model memakai galeri dan evaluasi visual.
4. **Learning rate lebih kecil hanya memperlambat training.**
   - lr5e-5 di langkah 1500 kira-kira setara r16 di langkah 750–1000.
   - Di langkah 250–500 serabi masih berbentuk seperti pangsit.
   - Kelebihannya, hasil di akhir training lebih stabil.
5. **Kualitas mulai menurun di langkah 1500 untuk sebagian kue.** Klepon di r8 dan r16 menjadi buram dan menggumpal. Checkpoint di tengah training (1000–1250) dipertimbangkan sebagai kandidat.
6. **Tulisan dan logo palsu kadang muncul** di pojok gambar. Foto dataset sudah dicek dan tidak ada watermark yang terlihat, jadi kemungkinan ini kecenderungan SDXL sendiri. Untuk mengatasinya dipakai negative prompt `text, watermark, logo`.

## 9. Pemilihan model final

Empat kandidat dibandingkan dengan prompt baru yang berbeda dari caption training, ditambah SDXL polos sebagai pembanding:

```powershell
python training/banding_kandidat.py
```

| Kandidat | Klepon | Serabi | Dadar gulung | Kue lapis | Rata-rata CLIP |
|---|---|---|---|---|---|
| SDXL polos | 21,85 | 27,85 | 28,68 | 30,11 | 27,12 |
| r16 checkpoint-1250 | 26,45 | 27,64 | 27,92 | 28,75 | 27,69 |
| **r8 checkpoint-1250** | 25,80 | 29,54 | 28,58 | 27,40 | **27,83** |
| r32 akhir | 24,95 | 27,37 | 24,77 | 28,41 | 26,38 |
| lr5e-5 akhir | 26,34 | 28,78 | 28,61 | 28,16 | 27,97 |

Selisih CLIP score antarkandidat kurang dari 1,6 poin, dan SDXL polos ada di tengah-tengahnya. CLIP tidak mengenal nama kue Indonesia, jadi skornya hanya dipakai sebagai pendukung.

![Banding kandidat](../hasil/banding_kandidat/banding.jpg)

**Model final: r8 `checkpoint-1250`** (22,3 MB). Alasannya:
- satu-satunya kandidat yang lapisan kue lapisnya muncul di kedua prompt
- CLIP score setara yang tertinggi
- ukuran file paling kecil

Cadangannya lr5e-5 akhir.

## 10. Temuan penting: deskripsi kue

Pada perbandingan kandidat, prompt yang hanya berisi nama kue dan konteks membuat beberapa kue gagal. Paling parah serabi: `a photo of serabi on a banana leaf` menghasilkan daun pisang kosong dengan serangga, bahkan sosok manusia.

Semua caption training memakai pola `a photo of <kue>, <deskripsi>`. Akibatnya model lebih mengaitkan tampilan kue dengan **deskripsinya** daripada dengan **nama kuenya**.

Temuan ini diterapkan di dua tempat:
- **Demo Gradio** otomatis menambahkan deskripsi singkat per kue, misalnya `round white rice flour pancakes with holey surface` untuk serabi.
- **Prompt evaluasi** memuat deskripsi, ditambah satu prompt nama saja per kue sebagai uji ketahanan.

## 11. Error yang ditemui

| Pesan error | Penyebab | Solusi |
|---|---|---|
| `OSError: madebyollin/sdxl-vae-fp16-fix does not appear to have a file named diffusion_pytorch_model.fp16.bin.` | Skrip resmi memakai `--variant fp16` untuk semua model, sedangkan repo VAE fp16-fix tidak punya file varian fp16 | Training memakai VAE bawaan SDXL dalam float32. VAE tidak ikut dilatih, jadi saat generate tetap boleh memakai VAE fp16-fix |
| `ValueError: Found metadata files with different extensions: ['.csv', '.jsonl']` | Zip dataset ikut membawa `metadata.csv` ke folder `train/`, padahal loader Hugging Face hanya menerima satu jenis file metadata | `metadata.csv` dipindahkan keluar folder. `zip_dataset.py` tidak lagi memasukkan CSV, dan `latih.py` sekarang berhenti dengan pesan yang jelas kalau file itu masih ada |

## 12. Keterbatasan dan saran

- **Ketergantungan pada deskripsi.** Variasi caption bisa diperbaiki: sebagian caption cukup `a photo of <kue>`, supaya nama kue membawa arti sendiri.
- **Kue di luar dataset ditarik ke kue yang mirip.** Prompt onde onde menghasilkan bola berbalur kelapa yang mirip klepon. Untuk menambah jenis kue, perlu dataset dan training ulang.
- **Bias dataset.** Hasil LoRA sering berona pink dan bergaya foto rumahan, mengikuti foto sumber dataset yang dikumpulkan dari internet.
- **Kue lapis bervariasi.** Dataset kue lapis mencampur kue lapis kukus dan lapis legit, dan ada satu foto duplikat (`kue_lapis_04` = `kue_lapis_10`).
- **Eksperimen terbatas.** Hanya rank dan learning rate yang divariasikan, dengan satu seed per run. Eksperimen lanjutan bisa mencoba melatih text encoder, menambah jumlah foto, atau memakai beberapa seed.
