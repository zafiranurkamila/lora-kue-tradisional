"""
Buat metadata.jsonl (format Hugging Face imagefolder) + metadata.csv untuk diedit manual.

Tiap gambar di data/kue_v1/train/ jadi satu baris:
    {"file_name": "klepon_01.jpg", "text": "a photo of klepon, ..."}

Nama kue diambil dari nama file sebelum angka, underscore -> spasi
(dadar_gulung_03.jpg -> "dadar gulung").

Deskripsi di DESKRIPSI_AWAL cuma titik awal yang sama untuk semua foto satu kelas.
WAJIB dicek dan diedit manual di metadata.csv supaya sesuai isi tiap foto
(alas daun pisang / piring, jumlah kue, warna, potongan, dll), lalu jalankan
csv_ke_jsonl.py.

Pemakaian:
    python scripts/buat_metadata.py
    python scripts/buat_metadata.py --dir data/kue_v1/train --overwrite
"""
import argparse
import csv
import json
import re
from pathlib import Path

POLA = re.compile(r"^(?P<nama>.+?)_(?P<no>\d+)$")

# Titik awal saja -- sesuaikan per foto di CSV.
DESKRIPSI_AWAL = {
    "klepon": "green glutinous rice balls coated with grated coconut",
    "serabi": "round Indonesian pancakes made from rice flour and coconut milk",
    "dadar gulung": "green pandan crepe rolls filled with sweet grated coconut",
    "kue lapis": "layered steamed cake with colorful thin layers",
    "onde onde": "fried sesame-coated glutinous rice balls",
    "kue putu": "green steamed rice flour cakes topped with grated coconut",
    "lumpur": "small round custard cakes with a soft golden top",
    "nagasari": "steamed rice flour cake with banana wrapped in banana leaf",
}


def nama_kue_dari_file(nama_file: str) -> str:
    stem = Path(nama_file).stem
    m = POLA.match(stem)
    nama = m.group("nama") if m else stem
    return nama.replace("_", " ").strip()


def buat_caption(nama_kue: str) -> str:
    desk = DESKRIPSI_AWAL.get(nama_kue)
    return f"a photo of {nama_kue}, {desk}" if desk else f"a photo of {nama_kue}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/kue_v1/train")
    ap.add_argument("--overwrite", action="store_true",
                    help="timpa metadata.csv yang sudah ada (hati-hati: editan manual hilang)")
    args = ap.parse_args()

    d = Path(args.dir)
    csv_path, jsonl_path = d / "metadata.csv", d / "metadata.jsonl"
    if csv_path.exists() and not args.overwrite:
        raise SystemExit(f"{csv_path} sudah ada. Pakai --overwrite kalau memang mau ditimpa.")

    files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"Tidak ada gambar di {d}/")

    rows = [{"file_name": f, "text": buat_caption(nama_kue_dari_file(f))} for f in files]

    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig biar rapi di Excel
        w = csv.DictWriter(fh, fieldnames=["file_name", "text"])
        w.writeheader()
        w.writerows(rows)

    tanpa_desk = sorted({nama_kue_dari_file(f) for f in files} - DESKRIPSI_AWAL.keys())
    print(f"{len(rows)} baris -> {jsonl_path} dan {csv_path}")
    if tanpa_desk:
        print("Belum ada deskripsi awal untuk:", ", ".join(tanpa_desk), "-> isi manual di CSV.")
    print("Langkah berikut: edit caption di metadata.csv, lalu jalankan scripts/csv_ke_jsonl.py")


if __name__ == "__main__":
    main()
