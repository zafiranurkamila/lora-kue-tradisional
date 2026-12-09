# Evaluasi base vs LoRA (pengamatan visual)

Gambar dibuat dengan `training/generate.py` memakai `eval/prompts.json`:
- 4 kue × 3 prompt × 3 seed = 36 gambar per model
- model final: r8 `checkpoint-1250`
- negative prompt: `text, watermark, logo, blurry, low quality`

Grid disusun dengan `training/grid_eval.py`, satu file per seed: `grid_s42.jpg`, `grid_s123.jpg`, `grid_s777.jpg`. Gambar ukuran penuh ada di Drive (`eval_base/`, `eval_lora/`).

Prompt 1 dan 2 memuat deskripsi singkat kue. Prompt 3 hanya berisi nama kue, sebagai uji ketahanan.

Catatan ini pengamatan awal dari ketiga grid. Angka CLIP score dan hasil survei menyusul (Celsyka).

## Ringkasan per kue

| Kue | Prompt 1–2 (dengan deskripsi) | Prompt 3 (nama saja) |
|---|---|---|
| Klepon | **LoRA lebih baik.** Selalu bola hijau berbalur kelapa parut tebal. Base kadang benar, kadang bola nasi putih (s42 p1) atau kotak (s123 p1) | **LoRA lebih baik.** Klepon benar di ketiga seed. Base tidak konsisten: gundukan kelapa (s123), bola putih berdaun (s777) |
| Serabi | **LoRA jauh lebih baik.** Base menghasilkan pancake barat berwarna keemasan. LoRA menghasilkan serabi putih bersarang, dengan pinggiran cokelat renyah di p2 | **Keduanya gagal.** Base: daun pisang dengan serangga atau kucing. LoRA: bentuk aneh mirip hewan di atas daun |
| Dadar gulung | **Seimbang.** Keduanya gulungan hijau. LoRA punya tekstur dadar berpori yang lebih khas, tetapi di p2 base lebih patuh pada "cut in half showing filling" | **LoRA sedikit lebih baik.** Bentuk gulungan benar, tetapi warnanya hijau zaitun kusam. Base menghasilkan gulungan kuning atau sayuran |
| Kue lapis | **LoRA jauh lebih baik.** Base menghasilkan kue lapis barat (red velvet, bolu bertingkat). LoRA menghasilkan kue lapis kukus yang kenyal dan mengilap dengan garis warna sesuai prompt | **LoRA sedikit lebih baik.** s42 berlapis, s123 dan s777 kotak hijau dengan garis samar. Base menghasilkan kotak kuning-biru yang bukan kue lapis |

## Temuan

1. **LoRA paling berguna untuk kue yang tidak dikenal SDXL.** Serabi dan kue lapis paling jelas: tanpa LoRA, SDXL mengganti keduanya dengan makanan barat yang mirip (pancake, layer cake). Klepon dan dadar gulung sudah cukup dikenal SDXL kalau diberi deskripsi, jadi selisihnya lebih kecil.
2. **Deskripsi tetap penting.** Dengan prompt nama saja, serabi gagal di kedua model. Ini sama dengan temuan di `docs/hasil/banding_kandidat/README.md`.
3. **LoRA kurang patuh pada detail komposisi.** Contohnya "cut in half showing filling" di dadar gulung p2. Base lebih sering menurutinya, karena LoRA menarik gambar ke tampilan rata-rata foto training.
4. **Gaya foto ikut berubah.**
   - Base terlihat seperti foto studio yang rapi.
   - LoRA terlihat seperti foto rumahan dari internet, sesuai sumber dataset.
   - LoRA juga sering memberi rona pink atau ungu dan taplak kotak-kotak, yang kemungkinan bias dari foto dataset. Paling jelas di klepon s42.

## Saran untuk survei dan laporan

- Untuk survei, pakai pasangan prompt 1–2 dari ketiga seed (24 pasangan). Acak posisi kiri-kanan dan sembunyikan label model.
- Prompt 3 dibahas terpisah sebagai uji ketahanan. Gambar serabi p3 bisa jadi contoh kegagalan di bab keterbatasan.
- Rona pink pada hasil LoRA layak disebut sebagai efek bias dataset.
