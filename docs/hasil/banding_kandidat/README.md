# Banding kandidat LoRA

Dibuat dengan `python training/banding_kandidat.py`. Ada 5 model, termasuk SDXL polos sebagai pembanding, dan tiap model membuat 16 gambar: 4 kue × 2 prompt × seed 42 dan 123. Prompt ada di `training/prompts_kandidat.json`, negative prompt `text, watermark, logo, blurry, low quality`. Grid `banding.jpg` menampilkan seed 42.

## CLIP score rata-rata

| Kandidat | Klepon | Serabi | Dadar gulung | Kue lapis | Rata-rata |
|---|---|---|---|---|---|
| SDXL polos | 21,85 | 27,85 | 28,68 | 30,11 | 27,12 |
| r16 checkpoint-1250 | 26,45 | 27,64 | 27,92 | 28,75 | 27,69 |
| r8 checkpoint-1250 | 25,80 | 29,54 | 28,58 | 27,40 | 27,83 |
| r32 akhir | 24,95 | 27,37 | 24,77 | 28,41 | 26,38 |
| lr5e-5 akhir | 26,34 | 28,78 | 28,61 | 28,16 | 27,97 |

Selisih antarkandidat LoRA kurang dari 1,6 poin, dan SDXL polos ada di tengah-tengahnya. Perbedaan yang jelas hanya di klepon: semua LoRA sekitar 4 poin di atas SDXL polos. CLIP tidak mengenal nama kue Indonesia, jadi skor ini terutama mengukur apakah gambar cocok dengan kata-kata umum di prompt ("plate", "banana leaf", "layer cake"), bukan apakah kuenya benar. Pemilihan model memakai pengamatan visual.

## Pengamatan visual

- **Dadar gulung, prompt 1:** semua LoRA benar (gulungan hijau di piring), SDXL polos tidak.
- **Klepon:** LoRA membuat kue berlapis kelapa parut dengan warna hijau yang benar, tetapi bentuknya sering kotak, bukan bola.
- **Kue lapis:** hanya r8 yang menampilkan lapisan bergaris di kedua prompt. Kandidat lain membuat balok cokelat polos di prompt 1.
- **Serabi gagal di kedua prompt.**
  - Prompt 1 (dengan kuah gula merah): yang muncul hanya mangkuk kuah, tanpa serabi.
  - Prompt 2 (`on a banana leaf, top view`): yang muncul daun pisang kosong dengan serangga, bahkan sosok manusia di r32.
- **Dadar gulung prompt 2** ("cut in half showing the coconut filling"): gulungan putih, bukan hijau. Hanya r32 yang menampilkan isian.

## Temuan penting: nama kue saja belum cukup

Di galeri training, prompt memuat deskripsi ("round rice flour pancakes with palm sugar sauce"), dan hasilnya bagus. Di sini prompt hanya berisi nama kue dan konteks, dan beberapa kue gagal.

Semua caption training memakai pola `a photo of <kue>, <deskripsi bentuk dan warna>`. Jadi kemungkinan model mengaitkan tampilan kue terutama dengan deskripsinya, bukan dengan nama kuenya. Untuk serabi, nama `serabi` saja belum cukup kuat mengalahkan konteks lain di prompt ("banana leaf").

Akibatnya:
- **Demo:** prompt di Gradio sebaiknya otomatis ditambah deskripsi singkat per kue, misalnya `round white rice flour pancakes` untuk serabi.
- **Evaluasi:** prompt di `eval/prompts.json` sebaiknya memuat deskripsi singkat, ditambah beberapa prompt nama saja sebagai uji ketahanan. Temuan ini juga dibahas jujur di laporan sebagai keterbatasan.
- **Perbaikan di masa depan:** variasikan caption, sebagian hanya `a photo of <kue>` tanpa deskripsi, supaya nama kue membawa arti sendiri.

## Keputusan

Model final: **r8 checkpoint-1250**, diputuskan 8 Des 2026. Alasannya:
- satu-satunya kandidat yang lapisan kue lapisnya muncul di kedua prompt
- CLIP rata-ratanya setara yang tertinggi
- file paling kecil (22,3 MB)

Cadangan: lr5e-5 akhir.
