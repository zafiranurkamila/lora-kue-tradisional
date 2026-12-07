"""
Pindahkan 3-5 foto per kue dari train/ ke holdout/ (tidak ikut training).

Baris caption foto holdout ikut dipindah dari train/metadata.jsonl & metadata.csv
ke holdout/metadata.jsonl & metadata.csv. Ini penting: imagefolder Hugging Face
error kalau metadata.jsonl menyebut file yang tidak ada di folder.

Pemilihan acak tapi pakai seed tetap, jadi hasilnya bisa diulang.

Pemakaian:
    python scripts/pisah_holdout.py              # 4 foto per kue
    python scripts/pisah_holdout.py --n 5 --seed 42
"""
import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buat_metadata import nama_kue_dari_file  # noqa: E402


def baca_jsonl(p):
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def tulis(folder, rows):
    with open(folder / "metadata.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(folder / "metadata.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_name", "text"])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/kue_v1")
    ap.add_argument("--n", type=int, default=4, help="jumlah foto holdout per kue (3-5)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    train, holdout = root / "train", root / "holdout"
    holdout.mkdir(parents=True, exist_ok=True)
    if any(holdout.glob("*.jpg")):
        raise SystemExit("holdout/ sudah berisi foto. Kosongkan dulu kalau mau mengulang.")

    per_kelas = defaultdict(list)
    for f in sorted(train.glob("*.jpg")):
        per_kelas[nama_kue_dari_file(f.name)].append(f.name)

    rng = random.Random(args.seed)
    terpilih = set()
    for kelas, files in per_kelas.items():
        if len(files) <= args.n:
            print(f"PERINGATAN: {kelas} cuma punya {len(files)} foto, dilewati")
            continue
        pilih = rng.sample(files, args.n)
        terpilih.update(pilih)
        print(f"{kelas:<20} holdout: {', '.join(sorted(pilih))}")

    for f in terpilih:
        shutil.move(str(train / f), str(holdout / f))

    meta = baca_jsonl(train / "metadata.jsonl")
    if meta:
        tulis(train, [r for r in meta if r["file_name"] not in terpilih])
        tulis(holdout, [r for r in meta if r["file_name"] in terpilih])
        print("metadata train/ dan holdout/ sudah dipisah.")
    else:
        print("Belum ada metadata.jsonl di train/ — jalankan buat_metadata.py untuk tiap folder.")

    print(f"\n{len(terpilih)} foto dipindah ke {holdout}/")


if __name__ == "__main__":
    main()
