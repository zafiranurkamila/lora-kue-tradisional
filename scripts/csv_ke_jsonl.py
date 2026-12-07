"""
Ubah metadata.csv yang sudah diedit manual kembali jadi metadata.jsonl.

Sekalian dicek:
- semua file di CSV benar-benar ada di folder,
- semua gambar di folder punya caption,
- caption diawali "a photo of <nama kue>" sesuai nama file,
- tidak ada caption kosong atau file dobel.

Pemakaian:
    python scripts/csv_ke_jsonl.py
    python scripts/csv_ke_jsonl.py --dir data/kue_v1/train
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buat_metadata import nama_kue_dari_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/kue_v1/train")
    args = ap.parse_args()

    d = Path(args.dir)
    with open(d / "metadata.csv", newline="", encoding="utf-8-sig") as fh:
        rows = [{"file_name": r["file_name"].strip(), "text": " ".join(r["text"].split())}
                for r in csv.DictReader(fh)]

    masalah = []
    gambar = {f.name for f in d.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    dilihat = set()
    for r in rows:
        f, t = r["file_name"], r["text"]
        if f in dilihat:
            masalah.append(f"{f}: muncul dua kali")
        dilihat.add(f)
        if f not in gambar:
            masalah.append(f"{f}: ada di CSV tapi file-nya tidak ada")
        if not t:
            masalah.append(f"{f}: caption kosong")
        elif not t.lower().startswith(f"a photo of {nama_kue_dari_file(f)}"):
            masalah.append(f"{f}: caption tidak diawali 'a photo of {nama_kue_dari_file(f)}'")
    for f in sorted(gambar - dilihat):
        masalah.append(f"{f}: ada di folder tapi tidak ada di CSV")

    if masalah:
        print("Ditemukan masalah, metadata.jsonl TIDAK ditulis:")
        for m in masalah:
            print("  -", m)
        sys.exit(1)

    with open(d / "metadata.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"OK: {len(rows)} baris -> {d / 'metadata.jsonl'}")


if __name__ == "__main__":
    main()
