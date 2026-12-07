# data/

Dataset tidak di-commit ke Git. Unduh `kue_vN.zip` dari folder Google Drive kelompok, lalu ekstrak ke sini sehingga menjadi `data/kue_vN/train/` dan `data/kue_vN/holdout/`.

Format dan aturan penamaan ada di `KONTRAK.md` bagian 4.

## Ringkasan kue_v1

| Kue | Train | Holdout | Total |
|---|---|---|---|
| Dadar gulung | 30 | 4 | 34 |
| Klepon | 29 | 4 | 33 |
| Kue lapis | 32 | 4 | 36 |
| Serabi | 25 | 4 | 29 |
| **Total** | **116** | **16** | **132** |

- Semua foto di-crop persegi dari tengah dan di-resize ke 1024 × 1024 JPG (kualitas 95).
- Foto asli dengan sisi terpendek di bawah 512 px tidak dipakai.
- Holdout dipilih acak 4 foto per kue (`scripts/pisah_holdout.py`, seed 42).
- Caption bahasa Inggris, diawali `a photo of <kue>`, ditulis per foto sesuai isinya (warna, jumlah, isian, alas, sudut) dan dicek manual.

### Catatan kelas

- **Kue lapis** mencakup tiga jenis: kue lapis kukus (bergaris warna-warni, kenyal), lapis legit (dipanggang, lapisan tipis cokelat), dan lapis Surabaya (bolu kuning dan cokelat). Ketiganya dibedakan lewat caption: `steamed layer cake`, `baked thousand-layer cake`, dan `sponge layer cake`.
- **Dadar gulung** juga memuat beberapa variasi warna dan bentuk (ungu, pink, cokelat, motif polkadot, bentuk mawar). Variasi ini disebutkan di caption.
- Holdout dadar gulung berisi `dadar_gulung_18` dan `dadar_gulung_20` yang berbentuk mawar, bukan gulungan biasa.

## Struktur

```
data/
├── README.md            ← satu-satunya file di data/ yang masuk Git
├── raw/                 ← foto mentah per kue (raw/klepon/, raw/serabi/, ...)
├── raw_tambahan/        ← foto tambahan yang diproses setelah raw/
└── kue_v1/
    ├── train/           ← 116 foto + metadata.jsonl + metadata.csv
    ├── holdout/         ← 16 foto + metadata.jsonl + metadata.csv, TIDAK ikut training
    ├── laporan/         ← grafik jumlah per kelas, grid contoh, ringkasan.csv
    └── resolusi_asli.csv
```

## Cara membuat dataset

Jalankan dari folder utama repo:

```bash
python scripts/rapikan_foto.py          # data/raw/<kue>/ -> data/kue_v1/train/, crop 1024x1024
python scripts/buat_metadata.py         # buat metadata.jsonl + metadata.csv
#   -> edit caption di data/kue_v1/train/metadata.csv satu per satu
python scripts/csv_ke_jsonl.py          # CSV -> metadata.jsonl (dengan validasi)
python scripts/pisah_holdout.py --n 4   # pindahkan holdout
python scripts/analisis_data.py         # grafik & grid untuk laporan -> data/kue_v1/laporan/
python scripts/zip_dataset.py           # kue_v1.zip, upload ke Drive kelompok
```

`metadata.csv` hanya alat bantu untuk mengedit caption dan tidak ikut masuk zip. Kalau satu folder berisi `metadata.csv` dan `metadata.jsonl` sekaligus, loader imagefolder Hugging Face gagal (`Found metadata files with different extensions`). Kalau masih punya zip lama yang berisi `metadata.csv`, pindahkan dulu file itu keluar dari `train/` dan `holdout/` sebelum training.

## Kriteria seleksi foto

Dibuang kalau: buram, ada watermark/logo/tulisan, kolase, kuenya kecil atau terpotong, duplikat, salah label (bukan kue yang dimaksud), atau sisi terpendek di bawah 512 px.

Dari 166 foto hasil seleksi awal, 35 dibuang setelah dicek ulang (16 karena watermark/tulisan/kolase, 13 duplikat, 6 bukan kue yang dimaksud), lalu ditambah 3 foto serabi dari sumber lain.

## Sumber foto

| File | Sumber | Lisensi |
|---|---|---|
| `dadar_gulung_*`, `klepon_*`, `kue_lapis_*`, `serabi_01`–`serabi_41` | Kaggle, dataset "Kue Indonesia" — https://www.kaggle.com/datasets/ilhamfp31/kue-indonesia | Tidak dicantumkan di Kaggle; foto dikumpulkan pembuat dataset dari pencarian gambar Bing, hak cipta tetap milik pemilik asli|
| `serabi_42.jpg` (asli: `01kh81d2jhh4h6kcxemy1vzf3f.jpeg.webp`) | Traveloka Explore, "Sejarah Serabi: Jajanan Tradisional Nusantara yang Bertahan Lintas Generasi" (12 Feb 2026) — https://www.traveloka.com/id-id/explore/destination/sejarah-serabi-jajanan-tradisional-trp/1005610 | Tidak dicantumkan; hak cipta milik Traveloka |
| `serabi_43.jpg` (asli: `Resep-Serabi-Banjar-Lembut-dan-Bersarang-Dengan-Kuah-Gula-Merah-yang-Kental.jpg`) | Blog TokoWahab, "Resep Serabi Banjar Lembut dan Bersarang Dengan Kuah Gula Merah Kental" (11 Nov 2025) — https://blog.tokowahab.com/resep-serabi-banjar-lembut-dan-bersarang-dengan-kuah-gula-merah-kental/ | Tidak dicantumkan; hak cipta milik TokoWahab |
| `serabi_44.jpg` (asli: `Serabi.jpeg`) | detikFood, "Resep Serabi Tepung Terigu yang Empuk Legit untuk Camilan" — https://food.detik.com/kue/d-5636787/resep-serabi-tepung-terigu-yang-empuk-legit-untuk-camilan | Foto stok iStock (kredit di artikel: "Foto: iStock") |

Sumber `serabi_42`–`serabi_44` dilacak ulang dengan pencarian balik gambar (Google Lens) dan pencocokan nama file asli, lalu dicek bahwa fotonya sama.

Pasangan nama file asli ↔ nama baru untuk foto Kaggle ada di `data/kue_v1/resolusi_asli.csv`.

Dataset ini dipakai hanya untuk keperluan tugas kuliah (CAK4KBB3 2026-1) dan tidak didistribusikan ulang.
