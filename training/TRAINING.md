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

Selama jalan, buka PowerShell kedua dan pantau VRAM:

```powershell
nvidia-smi -l 5
```

Yang dicatat untuk laporan:

| Hal | Hasil |
|---|---|
| Berhasil sampai selesai? | |
| Detik per langkah (lihat progress bar) | |
| Puncak VRAM dari `nvidia-smi` | |
| Total waktu (dari `outputs/tes_dummy/ringkasan.json`) | |

Dari detik per langkah bisa diperkirakan lama run utama: 2000 langkah × detik per langkah.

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
| `max_train_steps` | 2000 | Sekitar 10–15 kali melihat tiap gambar untuk 150–200 gambar dengan batch efektif 4 |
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

Pilih run terbaik berdasarkan **galeri**, bukan hanya angka loss. Run terbaik dipakai untuk generate gambar evaluasi:

```powershell
python training/generate.py --prompts eval/prompts.json --nama lora --lora outputs/<run_terbaik> --out outputs/eval_lora
```

## Langkah 6: Bagikan hasil

Upload ke Drive:
- `outputs/<run>/pytorch_lora_weights.safetensors` (file LoRA)
- `kurva_loss.png`, `galeri.png`, `konfigurasi.json`, `ringkasan.json` dari tiap run
- folder `outputs/eval_lora/` untuk Celsyka

Tabel ringkas eksperimen (isi setelah semua run selesai):

| Run | Rank | LR | Langkah | Waktu | Loss akhir (halus) | Catatan visual |
|---|---|---|---|---|---|---|
| r16_baseline | 16 | 1e-4 | 2000 | | | |
| r8 | 8 | 1e-4 | 2000 | | | |
| r32 | 32 | 1e-4 | 2000 | | | |
| lr5e-5 | 16 | 5e-5 | 2000 | | | |

---

## Catatan error

| Langkah | Pesan error (salin utuh) | Penyebab | Solusi |
|---|---|---|---|
| 1 | `OSError: madebyollin/sdxl-vae-fp16-fix does not appear to have a file named diffusion_pytorch_model.fp16.bin.` | Skrip resmi memakai `--variant fp16` untuk semua model, termasuk VAE. Repo VAE fp16-fix tidak punya file varian fp16 | `pretrained_vae_model_name_or_path` dihapus dari config. Training memakai VAE bawaan SDXL dalam float32 (skrip otomatis memakai fp32 untuk VAE bawaan, jadi tidak ada risiko NaN). VAE tidak ikut dilatih, jadi generate tetap boleh memakai VAE fp16-fix |

Kemungkinan masalah yang sudah diantisipasi:
- **Out of memory:** turunkan `resolution` ke 768 di config, atau matikan `random_flip`. Pastikan game dan aplikasi lain ditutup.
- **Error dari bitsandbytes:** hapus baris `use_8bit_adam` di config (pakai Adam biasa, VRAM naik sedikit).
- **Loss `nan`:** turunkan `learning_rate`.
