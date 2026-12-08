# Training LoRA (Zafira)

Panduan menjalankan training di PC, setelah `training/SETUP.md` langkah 1–6 berhasil. Semua perintah memakai PowerShell dari folder repo, dengan venv aktif (`.\.venv\Scripts\Activate.ps1`).

Seperti di setup, **ambil screenshot tiap langkah** ke `docs/screenshot/training/` dan catat error di tabel paling bawah.

## Gambaran alur

```
data/kue_v1/train/  ──►  latih.py + configs/<run>.json  ──►  outputs/<run>/
 (gambar + metadata.jsonl)   (skrip resmi Diffusers)          ├─ pytorch_lora_weights.safetensors
                                                              ├─ checkpoint-250, -500, ...
                                                              └─ logs/ (TensorBoard)
                                         plot_loss.py  ──►  kurva_loss.png
                                         galeri.py     ──►  galeri.png (sampel per checkpoint)
                                         generate.py   ──►  gambar evaluasi untuk Celsyka
```

Training memakai skrip resmi Diffusers `train_text_to_image_lora_sdxl.py`. `latih.py` mengunduhnya otomatis sesuai versi diffusers yang terpasang (0.43.0) ke `training/vendor/` (tidak di-commit), lalu menjalankannya dengan argumen dari file konfigurasi.

Yang dilatih hanya adapter LoRA di lapisan attention UNet (`to_q`, `to_k`, `to_v`, `to_out.0`), dengan alpha = rank. Text encoder dan bobot SDXL asli dibekukan.

## Langkah 0: Pasang library tambahan

```powershell
pip install -r requirements.txt
```

Langkah ini menambah `matplotlib` untuk kurva loss.

## Langkah 1: Tes asap dengan data dummy

Tes ini bisa dijalankan sebelum dataset dari Safira siap. Tujuannya memastikan training jalan, muat di VRAM, dan mengukur waktu per langkah.

```powershell
python training/buat_dummy.py
python training/latih.py training/configs/tes_dummy.json
```

`latih.py` mencatat puncak VRAM otomatis lewat `nvidia-smi` setiap 5 detik, lalu menyimpannya di `outputs/<run>/ringkasan.json`. Angka ini pemakaian seluruh GPU, termasuk sekitar 0,5 GB yang dipakai Windows.

**Hasil di PC Zafira (4 Des 2026):**

| Hal | Hasil |
|---|---|
| Berhasil sampai selesai? | Ya. checkpoint-10, checkpoint-20, dan LoRA akhir tersimpan, tanpa out of memory |
| Detik per langkah | **6,72 detik** (1 langkah = 4 gambar, karena gradient accumulation 4) |
| Waktu training 20 langkah | 2 menit 20 detik |
| Total waktu | 27,1 menit, tetapi sekitar 24 menit di antaranya mengunduh VAE varian fp16 untuk pertama kali (hanya sekali) |

Perkiraan run utama: 1500 langkah × 6,72 detik ≈ **2,8 jam per run**. Empat run (baseline + 3 eksperimen) sekitar 11 jam, jadi bisa dijalankan bergantian di malam hari.

Setelah itu cek bahwa LoRA hasil tes bisa dimuat:

```powershell
python training/tes_generate.py --lora outputs/tes_dummy
```

Gambarnya tidak perlu bagus. Yang penting tidak error.

## Langkah 2: Siapkan dataset asli

Unduh `kue_v1.zip` dari Drive, lalu ekstrak sehingga ada `data/kue_v1/train/metadata.jsonl`. Cek jumlahnya:

```powershell
(Get-ChildItem data/kue_v1/train/*.jpg).Count
Get-Content data/kue_v1/train/metadata.jsonl -TotalCount 3
```

## Langkah 3: Run utama

```powershell
python training/latih.py training/configs/r16_baseline.json
```

| Parameter | Nilai | Alasan |
|---|---|---|
| `rank` | 16 | Kapasitas cukup untuk 4–5 objek baru, file LoRA tetap kecil |
| `learning_rate` | 1e-4, constant | Nilai umum untuk LoRA SDXL |
| `train_batch_size` × `gradient_accumulation_steps` | 1 × 4 | Batch efektif 4 tanpa melebihi VRAM |
| `max_train_steps` | 1500 | 1500 × 4 = 6000 gambar dilihat, yaitu sekitar 30–40 kali per foto untuk 150–200 foto. Kalau checkpoint akhir sudah overfit, galeri menunjukkan checkpoint sebelumnya yang lebih baik. Lama sekitar 2,8 jam |
| `checkpointing_steps` | 250 | Bahan galeri per checkpoint dan cadangan kalau berhenti |
| `gradient_checkpointing`, `use_8bit_adam` | aktif | Hemat VRAM |
| `mixed_precision` | bf16 | Didukung RTX 5060 Ti, lebih stabil dari fp16 |
| `resolution` | 1024 | Resolusi asli SDXL |
| `random_flip` | aktif | Augmentasi ringan; kue tidak punya arah kiri/kanan |

Kalau training terhenti di tengah (mati lampu, PC restart), lanjutkan dari checkpoint terakhir:

```powershell
python training/latih.py training/configs/r16_baseline.json --lanjut
```

Untuk melihat log secara langsung saat training:

```powershell
tensorboard --logdir outputs
```

Lalu buka `http://localhost:6006`.

## Langkah 4: Kurva loss dan galeri

```powershell
python training/plot_loss.py outputs/r16_baseline
python training/galeri.py outputs/r16_baseline --prompt "a photo of klepon, on a banana leaf" --prompt "a photo of serabi on a white plate, top view"
```

Loss diffusion **memang naik-turun**, karena tiap langkah memakai tingkat noise acak. Yang dilihat adalah kurva yang dihaluskan: idealnya turun lalu mendatar. Karena itu galeri sampel per checkpoint juga penting sebagai bukti bahwa gambar makin mirip kue asli.

Kalau gambar di checkpoint akhir mulai terlihat sama persis dengan foto training atau warnanya rusak, itu tanda **overfit**. Pilih checkpoint sebelumnya yang masih bagus.

## Langkah 5: Eksperimen

Satu eksperimen mengubah **satu** nilai dari baseline:

| Config | Yang diubah |
|---|---|
| `r8.json` | rank 8 |
| `r32.json` | rank 32 |
| `lr5e-5.json` | learning rate 5e-5 |

```powershell
python training/latih.py training/configs/r8.json
python training/latih.py training/configs/r32.json
python training/plot_loss.py outputs/r16_baseline outputs/r8 outputs/r32 --out docs/hasil/kurva_loss_rank.png
```

Pilih run terbaik berdasarkan **galeri**, bukan hanya angka loss. Model final yang terpilih adalah **r8 `checkpoint-1250`** (lihat Langkah 5b), dan dipakai untuk generate gambar evaluasi:

```powershell
python training/generate.py --prompts eval/prompts.json --nama lora --lora outputs/r8/checkpoint-1250 --out outputs/eval_lora
```

## Langkah 6: Bagikan hasil

Upload ke Drive:
- `outputs/<run>/pytorch_lora_weights.safetensors` (file LoRA)
- `kurva_loss.png`, `galeri.png`, `konfigurasi.json`, `ringkasan.json` dari tiap run
- folder `outputs/eval_lora/` untuk Celsyka

Salin hasil yang ringan ke `docs/hasil/<run>/` supaya bisa di-commit (file LoRA tetap lewat Drive):

```powershell
python training/salin_hasil.py outputs/r16_baseline outputs/r8 outputs/r32 outputs/lr5e-5
```

Tabel ringkas eksperimen (angka dari `docs/hasil/<run>/hasil.json`; semua run di RTX 5060 Ti 16 GB, seed 42, 116 foto):

| Run | Rank | LR | Langkah | Waktu | Puncak VRAM | File LoRA | Loss halus (awal → akhir) | Catatan visual |
|---|---|---|---|---|---|---|---|---|
| r16_baseline | 16 | 1e-4 | 1500 | 164,7 menit | 10,9 GB | 44,5 MB | 0,161 → 0,149 | Klepon dan serabi sudah benar sejak langkah 250. Perubahan besar di langkah 250–750, setelah itu kecil. Di langkah 1500 klepon mulai berbintik kasar dan muncul logo di pojok gambar kue lapis |
| r8 | 8 | 1e-4 | 1500 | 165,2 menit | 11,0 GB | 22,3 MB | 0,158 → 0,147 | Hasil mirip r16. Serabi langkah 1250–1500 paling meyakinkan (putih bersarang, kuah di mangkuk). Klepon langkah 1500 jadi buram dan menggumpal. Tulisan mirip watermark muncul di dadar gulung langkah 500–1250 |
| r32 | 32 | 1e-4 | 1500 | 163,4 menit | 11,1 GB | 88,8 MB | 0,161 → 0,149 | Tidak jelas lebih baik dari r16/r8. Klepon tetap rapi sampai langkah 1500 (tidak menurun seperti r8). Serabi langkah 1000–1250 kecokelatan dan tipis mirip crepe, baru di langkah 1500 putih bersarang dengan kuah. Dadar gulung langkah 1500 isiannya terlihat. Tulisan palsu ("KUE ...") di kue lapis langkah 500 |
| lr5e-5 | 16 | 5e-5 | 1500 | 169,0 menit | 10,9 GB | 44,5 MB | 0,161 → 0,150 | Belajar lebih lambat. Di langkah 250–500 serabi masih berbentuk seperti pangsit dan kue lapis masih mirip SDXL polos (potongan kecil warna pelangi). Bentuk benar baru dari langkah 750. Sebaliknya, langkah 1500 paling stabil: klepon tidak menurun dan tidak ada logo di kue lapis. Serabi lebih halus, kurang bersarang. Tulisan palsu di dadar gulung langkah 250 dan 1250 |

Temuan dari keempat run:
- **Rank hampir tidak memengaruhi waktu dan VRAM** (163–165 menit, 10,9–11,1 GB untuk ketiga rank). Beban utama adalah UNet SDXL yang dibekukan (sekitar 2,6 miliar parameter), sedangkan parameter LoRA hanya puluhan juta. Yang berubah jelas adalah ukuran file, sebanding dengan rank: 22,3 MB (r8), 44,5 MB (r16), 88,8 MB (r32).
- **Rank lebih besar tidak memberi hasil yang jelas lebih baik.** Dengan 116 foto dan 4 jenis kue, rank 8 sudah cukup menangkap bentuk dan tekstur. r32 sedikit lebih stabil di langkah akhir (klepon tidak menurun), tetapi filenya 4 kali r8.
- **Kurva loss ketiga rank hampir berimpit** (`docs/hasil/banding_rank.png`). Dengan seed yang sama, tiap langkah memakai timestep dan noise yang sama, jadi bentuk kurva ditentukan oleh timestep yang terambil, bukan oleh rank. Naiknya loss di langkah 1300–1500 juga terjadi di kedua run, jadi itu efek timestep, bukan tanda overfit. Karena itu pemilihan checkpoint memakai galeri dan evaluasi, bukan loss.
- **Checkpoint 1000–1250 kandidat terbaik.** Di langkah 1500 klepon r8 dan r16 mulai menurun kualitasnya, sedangkan serabi justru paling meyakinkan di langkah 1250–1500. Jadi tidak ada satu langkah yang terbaik untuk semua kue.
- **Learning rate lebih kecil memperlambat, bukan memperbaiki.** lr5e-5 di langkah 1500 kira-kira setara r16 di langkah 750–1000, tetapi lebih stabil di akhir (tidak ada klepon yang menurun atau logo). Loss halusnya juga hampir sama (`docs/hasil/banding_lr.png`), jadi perbedaannya hanya terlihat di galeri.
- **Kandidat final** dibandingkan di Langkah 5b: r16 `checkpoint-1250`, r8 `checkpoint-1250`, r32 akhir, dan lr5e-5 akhir.

## Langkah 5b: Pilih model final

```powershell
python training/banding_kandidat.py
```

Skrip ini membuat gambar dari 5 model (4 kandidat + SDXL polos) dengan prompt baru di `training/prompts_kandidat.json`, lalu menghitung CLIP score. Hasil dan analisisnya ada di `docs/hasil/banding_kandidat/`.

**Model final: r8 `checkpoint-1250`** (22,3 MB), diputuskan 8 Des 2026.
- Satu-satunya kandidat yang lapisan kue lapisnya muncul di kedua prompt.
- CLIP score rata-ratanya 27,83, setara yang tertinggi. Selisih antarkandidat kurang dari 1,6 poin, jadi CLIP tidak menentukan.
- File paling kecil.

Cadangan: lr5e-5 akhir.

**Temuan penting dari banding ini:** kalau prompt hanya berisi nama kue tanpa deskripsi, beberapa kue gagal. Paling parah serabi, misalnya `a photo of serabi on a banana leaf` menghasilkan daun kosong. Semua caption training memakai pola `a photo of <kue>, <deskripsi>`, jadi model lebih mengaitkan tampilan kue dengan deskripsinya. Karena itu demo Gradio sekarang otomatis menambahkan deskripsi singkat per kue (`DESKRIPSI_KUE` di `app/app.py`).
- **Tulisan dan logo palsu** kadang muncul di pojok gambar. Foto dataset dadar gulung dan kue lapis sudah dicek (bagian bawah tiap foto diperbesar) dan tidak ada watermark yang terlihat, jadi kemungkinan besar ini kecenderungan SDXL sendiri untuk gaya "foto makanan dari internet". Untuk evaluasi dan demo dipakai negative prompt `text, watermark, logo`.
- Dataset kue lapis mencampur kue lapis kukus dan lapis legit (dipanggang), dan `kue_lapis_04` sama persis dengan `kue_lapis_10`. Ini menjelaskan kenapa hasil kue lapis paling bervariasi.

---

## Catatan error

| Langkah | Pesan error (salin utuh) | Penyebab | Solusi |
|---|---|---|---|
| 3 | `ValueError: Found metadata files with different extensions: ['.csv', '.jsonl']` | Zip dataset membawa `metadata.csv` (file bantu edit caption) ke `train/`. Loader imagefolder Hugging Face hanya menerima satu jenis file metadata | `metadata.csv` dipindah keluar dari `train/` dan `holdout/`. `zip_dataset.py` tidak lagi memasukkan CSV, dan `latih.py` sekarang berhenti dengan pesan jelas kalau masih ada (PR `fix/sumber-serabi`) |
| 1 | `OSError: madebyollin/sdxl-vae-fp16-fix does not appear to have a file named diffusion_pytorch_model.fp16.bin.` | Skrip resmi memakai `--variant fp16` untuk semua model, termasuk VAE. Repo VAE fp16-fix tidak punya file varian fp16 | `pretrained_vae_model_name_or_path` dihapus dari config. Training memakai VAE bawaan SDXL dalam float32 (skrip otomatis memakai fp32 untuk VAE bawaan, jadi tidak ada risiko NaN). VAE tidak ikut dilatih, jadi generate tetap boleh memakai VAE fp16-fix |

Kemungkinan masalah yang sudah diantisipasi:
- **Out of memory:** turunkan `resolution` ke 768 di config, atau matikan `random_flip`. Pastikan game dan aplikasi lain ditutup.
- **Error dari bitsandbytes:** hapus baris `use_8bit_adam` di config (pakai Adam biasa, VRAM naik sedikit).
- **Loss `nan`:** turunkan `learning_rate`.
