"""
Rapikan foto mentah jadi dataset persegi 1024x1024.

Input : data/raw/<nama_kue>/*.(jpg|jpeg|png|webp)   contoh: data/raw/klepon/, data/raw/dadar_gulung/
        (data/raw/ otomatis tidak ikut Git karena .gitignore mengabaikan data/*)
Output: data/kue_v1/train/<nama_kue>_01.jpg, <nama_kue>_02.jpg, ...
        data/kue_v1/resolusi_asli.csv  (dipakai analisis_data.py untuk laporan)

Aturan:
- Orientasi EXIF dibetulkan dulu (foto HP sering kebalik/miring).
- Center-crop jadi persegi, resize ke 1024x1024 (LANCZOS), simpan JPG kualitas 95.
- Gambar dengan sisi terpendek < 512 px dilewati dan dicetak di akhir.

Pemakaian:
    python scripts/rapikan_foto.py
    python scripts/rapikan_foto.py --raw data/raw --out data/kue_v1/train --size 1024 --min-side 512
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageOps

EKSTENSI = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def center_crop_persegi(img: Image.Image) -> Image.Image:
    w, h = img.size
    sisi = min(w, h)
    kiri = (w - sisi) // 2
    atas = (h - sisi) // 2
    return img.crop((kiri, atas, kiri + sisi, atas + sisi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="folder berisi subfolder per kue")
    ap.add_argument("--out", default="data/kue_v1/train")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--min-side", type=int, default=512)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    raw_dir, out_dir = Path(args.raw), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "resolusi_asli.csv"

    dilewati, log_rows = [], []

    folder_kue = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if not folder_kue:
        raise SystemExit(f"Tidak ada subfolder di {raw_dir}/. Contoh: {raw_dir}/klepon/")

    for folder in folder_kue:
        nama_kue = folder.name.strip().lower().replace(" ", "_").replace("-", "_")
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in EKSTENSI)
        nomor = 0
        for f in files:
            try:
                with Image.open(f) as im:
                    im = ImageOps.exif_transpose(im)
                    w, h = im.size
                    if min(w, h) < args.min_side:
                        dilewati.append((str(f), f"{w}x{h}", "sisi terpendek < %d px" % args.min_side))
                        continue
                    im = im.convert("RGB")
                    im = center_crop_persegi(im).resize((args.size, args.size), Image.LANCZOS)
                    nomor += 1
                    nama_baru = f"{nama_kue}_{nomor:02d}.jpg"
                    im.save(out_dir / nama_baru, "JPEG", quality=args.quality)
                    log_rows.append({"file_name": nama_baru, "kelas": nama_kue,
                                     "file_asli": str(f), "lebar_asli": w, "tinggi_asli": h})
            except Exception as e:  # file rusak / bukan gambar
                dilewati.append((str(f), "-", f"gagal dibuka: {e}"))
        print(f"{nama_kue:<20} {nomor:>3} foto tersimpan")

    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "kelas", "file_asli", "lebar_asli", "tinggi_asli"])
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nTotal tersimpan: {len(log_rows)} -> {out_dir}/")
    print(f"Log resolusi asli: {log_path}")
    if dilewati:
        print(f"\n{len(dilewati)} gambar DILEWATI:")
        for path, res, alasan in dilewati:
            print(f"  - {path} ({res}): {alasan}")


if __name__ == "__main__":
    main()
