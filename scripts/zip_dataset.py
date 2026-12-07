"""
Zip data/kue_v1/train + holdout jadi kue_v1.zip untuk diupload ke Google Drive kelompok.
Folder laporan/ dan file log tidak ikut.

Pemakaian:
    python scripts/zip_dataset.py
"""
import argparse
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/kue_v1")
    ap.add_argument("--out", default="kue_v1.zip")
    args = ap.parse_args()

    root = Path(args.root)
    n = 0
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("train", "holdout"):
            for f in sorted((root / sub).iterdir()):
                # metadata.csv tidak ikut: imagefolder Hugging Face menolak folder yang
                # berisi metadata.csv dan metadata.jsonl sekaligus.
                if f.suffix.lower() in {".jpg", ".jsonl"}:
                    z.write(f, arcname=f"{sub}/{f.name}")
                    n += 1
    print(f"{n} file -> {args.out}")


if __name__ == "__main__":
    main()
