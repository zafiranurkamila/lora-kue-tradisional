# data/

Dataset tidak di-commit ke Git. Unduh `kue_vN.zip` dari folder Google Drive kelompok, lalu ekstrak ke sini sehingga menjadi `data/kue_vN/train/` dan `data/kue_vN/holdout/`.

Format dan aturan penamaan ada di `KONTRAK.md` bagian 4.

## Struktur

```
data/
├── README.md       ← satu-satunya file di data/ yang masuk Git
├── raw/            ← foto mentah per kue (raw/klepon/, raw/serabi/, ...)
└── kue_v1/
    ├── train/      ← foto 1024x1024 + metadata.jsonl + metadata.csv
    ├── holdout/    ← 3–5 foto per kue, TIDAK ikut training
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

## Kriteria seleksi foto

Dibuang kalau: buram, ada watermark atau tulisan, kuenya kecil di pojok, duplikat,
atau sisi terpendek di bawah 512 px.

## Sumber foto

Pasangan file asli ↔ nama baru ada di `data/kue_v1/resolusi_asli.csv`.

| File | Sumber | Lisensi |
|---|---|---|
| | | |
