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
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Langkah 5: Cek lingkungan

```powershell
python training/cek_gpu.py
```

Semua baris harus berstatus `OK`. Kalau ada yang `GAGAL`, lihat pesan di bawahnya.

Setelah semuanya OK, kunci versi library:

```powershell
pip freeze > training/versi_terpasang.txt
```

Versi paket utama dari file itu nanti dipindahkan ke `requirements.txt`.

## Langkah 6: Tes generate SDXL pertama

```powershell
python training/tes_generate.py --prompt "a photo of klepon, on a banana leaf"
```

Run pertama akan mengunduh model SDXL (kira-kira 7 GB), jadi butuh waktu. Gambar tersimpan di `outputs/tes/`, dan terminal mencetak waktu generate dan puncak VRAM. **Catat dua angka itu** untuk laporan.

Kemungkinan besar klepon yang dihasilkan **salah bentuk**. Itu justru bukti awal bahwa SDXL polos belum mengenal kue ini.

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

| Langkah | Pesan error (salin utuh) | Penyebab | Solusi |
|---|---|---|---|
| | | | |
