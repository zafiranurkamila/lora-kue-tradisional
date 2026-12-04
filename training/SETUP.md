# Setup Lingkungan di PC (Zafira)

Panduan ini dijalankan di PC dengan GPU (RTX 5060 Ti 16 GB, Windows 11). Semua perintah memakai **PowerShell** dari folder repo.

Selama mengerjakan, **ambil screenshot tiap langkah** dan simpan ke `docs/screenshot/setup/`. Kalau ada error, catat di tabel paling bawah. Keduanya bahan bab "Setup Lingkungan" dan "Error Handling" di laporan.

---

## Langkah 1: Cek GPU dan ruang disk

```powershell
nvidia-smi
```

Yang dicatat: nama GPU, versi driver, versi CUDA di pojok kanan atas (harus **12.8 atau lebih**), dan VRAM (16 GB).

Ruang disk yang dibutuhkan sekitar **30 GB**: model SDXL kira-kira 7 GB, venv dan PyTorch kira-kira 6 GB, sisanya untuk dataset, checkpoint, dan gambar.

```powershell
Get-PSDrive C
```

## Langkah 2: Pasang Python 3.12

Python 3.14 yang sudah ada di PC **belum didukung** oleh sebagian library training (misalnya `bitsandbytes`). Pasang Python 3.12 berdampingan, tanpa menghapus 3.14:

```powershell
winget install Python.Python.3.12
```

Atau unduh installer dari python.org. Setelah itu cek:

```powershell
py -0
```

Harus muncul `3.12` di daftar.

## Langkah 3: Clone repo dan buat venv

```powershell
git clone https://github.com/zafiranurkamila/lora-kue-tradisional.git
cd lora-kue-tradisional
git checkout feat/baseline
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

`python --version` harus menunjukkan **3.12.x**. Kalau muncul error "running scripts is disabled", jalankan sekali:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Langkah 4: Instal PyTorch (CUDA 12.8) dan library

RTX seri 50 **wajib** memakai PyTorch build cu128. Versi biasa dari pip tidak mengenali GPU ini.

```powershell
python -m pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Unduhan PyTorch sekitar 3 GB, jadi langkah ini cukup lama.

## Langkah 5: Cek lingkungan

```powershell
python training/cek_gpu.py
```

Semua baris harus berstatus `OK`. Kalau ada yang `GAGAL`, lihat pesan di bawahnya.

Setelah semuanya OK, kunci versi library:

```powershell
pip freeze | Out-File -Encoding ascii training/versi_terpasang.txt
```

Jangan memakai `pip freeze > ...` di Windows PowerShell 5.1, karena `>` menyimpan file sebagai UTF-16 dan GitHub menampilkannya sebagai file biner.

Versi paket utama dari file itu sudah dipindahkan ke `requirements.txt`.

**Hasil di PC Zafira (4 Des 2026):** semua `OK`. Python 3.12.10, torch 2.11.0+cu128, RTX 5060 Ti (compute capability 12.0, VRAM 15,9 GB, bf16 didukung).

## Langkah 6: Tes generate SDXL pertama

```powershell
python training/tes_generate.py --prompt "a photo of klepon, on a banana leaf"
```

Run pertama akan mengunduh model SDXL (kira-kira 7 GB), jadi butuh waktu. Gambar tersimpan di `outputs/tes/`, dan terminal mencetak waktu generate dan puncak VRAM. **Catat dua angka itu** untuk laporan.

Kemungkinan besar klepon yang dihasilkan **salah bentuk**. Itu justru bukti awal bahwa SDXL polos belum mengenal kue ini.

Sebelum menjalankan, **tutup game dan aplikasi berat lain** supaya VRAM tidak terbagi.

**Hasil di PC Zafira (4 Des 2026):**

| Hal | Hasil |
|---|---|
| Unduh model (pertama kali) | 6,94 GB, sekitar 15 menit (8,7 MB/s) |
| Muat model (sudah tersimpan di cache) | beberapa detik |
| Generate 1 gambar 1024 × 1024, 30 langkah | **13,2 detik** |
| Puncak VRAM | **9,0 GB** dari 16 GB |

Artinya SDXL berjalan tanpa CPU offload, dan masih ada sisa VRAM sekitar 7 GB untuk training LoRA.

## Langkah 7: Generate baseline (setelah prompt dari Celsyka siap)

Celsyka menyiapkan `eval/prompts.json` dengan format seperti `training/prompts_contoh.json`. Setelah file itu ada:

```powershell
python training/generate.py --prompts eval/prompts.json --nama base --out outputs/baseline
```

Hasilnya:
- gambar dengan nama `base_<kue>_p<nomor>_s<seed>.png`
- `daftar.csv` berisi prompt, seed, dan waktu tiap gambar

Folder `outputs/baseline/` di-zip lalu dikirim ke Celsyka lewat Drive.

Skrip yang sama dipakai lagi setelah training. Tambahkan `--lora` dan ganti `--nama lora` supaya prompt dan seed-nya identik dengan baseline.

---

## Catatan error

| Langkah | Pesan error/peringatan (salin utuh) | Penyebab | Solusi |
|---|---|---|---|
| 2 | `Found an existing package already installed... No available upgrade found.` | Python 3.12 ternyata sudah terpasang di PC | Tidak perlu instal ulang, langsung `py -3.12 -m venv .venv` |
| 5, 6 | `W... flop_counter.py:29] triton not found; flop counting will not work for triton kernels` | Triton tidak tersedia resmi di Windows | Aman diabaikan, hanya peringatan; tidak dipakai di proyek ini |
| 6 | `UserWarning: The local_dir_use_symlinks argument is deprecated and ignored in hf_hub_download` | Peringatan internal library `huggingface_hub` | Aman diabaikan |
| 6 | `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN...` | Unduh model tanpa login Hugging Face, kecepatan dibatasi | Opsional: buat token gratis di huggingface.co lalu `setx HF_TOKEN <token>`; tanpa token tetap berhasil, hanya lebih lambat |
| 5 | Tidak ada pesan error, tetapi GitHub menampilkan `versi_terpasang.txt` sebagai file biner | `pip freeze > file` di PowerShell 5.1 menyimpan dengan encoding UTF-16 | Simpan ulang dengan `pip freeze \| Out-File -Encoding ascii training/versi_terpasang.txt` |
| 6 | `FutureWarning: torch_dtype is deprecated and will be removed in version 1.0.0. Please use dtype instead.` | diffusers 0.43 mengganti nama argumen `torch_dtype` menjadi `dtype` | `training/pipeline.py` diubah memakai `dtype=` |
