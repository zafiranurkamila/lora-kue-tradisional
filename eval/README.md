# Evaluasi: SDXL polos vs SDXL + LoRA (r8, checkpoint-1250)

Folder ini berisi semua yang dipakai untuk membandingkan model SDXL Base 1.0 tanpa LoRA dengan model yang sudah di-fine-tune dengan LoRA r8 (checkpoint-1250).

## Ringkasan metode

- **Gambar uji:** 4 kue x 3 prompt x 3 seed = 36 gambar per model (72 total).
- **Prompt:** `p1` dan `p2` deskriptif, `p3` hanya menyebut nama kue. Daftar lengkap ada di `prompts.json`.
- **Seed:** 42, 123, 777. Seed yang sama dipakai untuk kedua model.
- **Parameter generate:** 30 steps, guidance 7.0, negative prompt `text, watermark, logo, blurry, low quality`.
- **Metrik:** CLIP ViT-B/32 (`openai/clip-vit-base-patch32`). Tiap gambar hasil dibandingkan dengan rata-rata fitur foto holdout kue yang sama memakai cosine similarity. Makin tinggi, makin mirip dengan foto asli.
- **Foto acuan:** 16 foto holdout (tidak dipakai saat training) di `data/kue_v1/holdout`.

## Hasil

| Kue | SDXL polos | LoRA r8 | Selisih |
|---|---|---|---|
| Klepon | 0,8501 | 0,8991 | +0,049 |
| Dadar gulung | 0,8329 | 0,8600 | +0,027 |
| Kue lapis | 0,8100 | 0,8593 | +0,049 |
| Serabi | 0,7113 | 0,7450 | +0,034 |
| **Keseluruhan** | **0,8011** | **0,8408** | **+0,040** |

Angka di atas dihitung dari `clip_scores.csv`. Skor serabi paling rendah karena prompt `p3` (nama saja) gagal di kedua model, sehingga demo Gradio menambahkan deskripsi kue secara otomatis.

Perbandingan visual ada di `../docs/hasil/evaluasi/` (galeri per kue dan `tabel_perbandingan.md`).

## Isi folder

| File | Fungsi |
|---|---|
| `prompts.json` | Prompt, seed, steps, guidance, dan negative prompt untuk evaluasi. |
| `cek_prompts.py` | Memeriksa `prompts.json` sama dengan `training/prompts_kandidat.json` (key, steps, guidance, negative prompt) dan setiap kue punya 3 prompt dengan awalan yang benar. |
| `clip_score.py` | Menghitung skor CLIP tiap gambar dan menyimpannya ke `clip_scores.csv`. |
| `clip_scores.csv` | Hasil skor per gambar (kolom `model`, `kue`, `file`, `skor`). |
| `analisis_clip.py` | Merangkum skor per jenis prompt dan per kue. |
| `buat_galeri.py` | Membuat galeri perbandingan dan tabel di `docs/hasil/evaluasi/`. |
| `buat_survei.py` | Menyiapkan pasangan gambar acak (A/B) dan `kunci.csv` untuk survei buta. Opsional. |

## Cara menjalankan

Semua perintah dijalankan dari **root repo**, bukan dari dalam folder `eval/`.

### 1. Siapkan lingkungan

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers pillow pandas
```

### 2. Siapkan data

Data tidak ada di repo (ukurannya besar). Unduh dari Google Drive tim, lalu:

- `kue_v1.zip` diekstrak ke `data/` sehingga foto holdout ada di `data/kue_v1/holdout/`.
- `eval_gambar.zip` diekstrak ke `eval/` sehingga ada `eval/eval_base/` dan `eval/eval_lora/` (masing-masing 36 gambar).

Nama file gambar harus berpola `base_<kue>_p<1-3>_s<seed>.png` atau `lora_<kue>_p<1-3>_s<seed>.png`.

### 3. Jalankan berurutan

```bash
python3 eval/cek_prompts.py
python3 eval/clip_score.py
python3 eval/analisis_clip.py
python3 eval/buat_galeri.py
```

Keterangan tiap langkah:

1. `cek_prompts.py`: opsional, memvalidasi `prompts.json`.
2. `clip_score.py`: menghitung skor dan menulis `eval/clip_scores.csv`.
3. `analisis_clip.py`: merangkum skor per jenis prompt dan per kue.
4. `buat_galeri.py`: membuat galeri ke `docs/hasil/evaluasi/`.

Jangan menempelkan komentar (`# ...`) di baris yang sama dengan perintah. Di zsh (macOS) komentar itu dibaca sebagai argumen dan `clip_score.py` gagal dengan `unrecognized arguments`.

Pengguna Windows mengaktifkan venv dengan `.venv\Scripts\Activate.ps1`.

Pertama kali dijalankan, `clip_score.py` mengunduh model CLIP (sekitar 600 MB) dari Hugging Face. Perlu internet. GPU tidak wajib; CPU cukup untuk 72 gambar.

Hasil yang diharapkan: rata-rata keseluruhan SDXL polos 0,8011 dan LoRA r8 0,8408. Selisih kecil di desimal ke-4 masih wajar bila versi library berbeda.

### 4. (Opsional) Survei buta

```bash
python3 eval/buat_survei.py
```

Perintah ini memilih satu pasangan gambar untuk tiap kombinasi kue dan prompt (12 pasangan), mengacak posisi A/B, dan menyalinnya ke `eval/survey/` beserta foto acuan dan `kunci.csv`. Script ini hanya menyiapkan bahan survei, tidak mengolah jawaban responden.

## Catatan dan keterbatasan

- CLIP mengukur kemiripan visual dengan foto holdout, bukan kebenaran detail kue. Skor tinggi tidak otomatis berarti gambar tampak realistis bagi manusia.
- Hanya 16 foto holdout, jadi acuan per kue terbatas.
- Skor `p3` (nama saja) pada serabi rendah di kedua model (LoRA r8 0,6276, SDXL polos 0,6171), hampir tidak ada perbaikan.
- Penilaian visual dilakukan oleh tim. (Sesuaikan baris ini kalau survei benar-benar dijalankan.)
