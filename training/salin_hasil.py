"""Menyalin hasil training yang ringan dari outputs/<run>/ ke docs/hasil/<run>/ supaya bisa di-commit.

Folder outputs/ tidak masuk Git karena berisi file LoRA dan checkpoint yang besar. Script ini hanya
menyalin yang dibutuhkan untuk laporan dan analisis:
    ringkasan.json, konfigurasi.json   waktu, puncak VRAM, hyperparameter
    kurva_loss.png, kurva_loss.csv     dari training/plot_loss.py
    galeri.jpg                         grid galeri, disimpan sebagai JPG supaya kecil
    galeri/*.jpg                       gambar ukuran penuh, dikecilkan ke 768 px
    galeri/prompt.txt
    hasil.json                         ringkasan untuk tabel eksperimen (ukuran file LoRA, loss awal/akhir)

Contoh:
    python training/salin_hasil.py outputs/r16_baseline outputs/r8
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

from PIL import Image

TUJUAN = Path("docs/hasil")
UKURAN_PENUH = 768


def simpan_jpg(sumber, tujuan, ukuran=None):
    gambar = Image.open(sumber).convert("RGB")
    if ukuran:
        gambar.thumbnail((ukuran, ukuran))
    gambar.save(tujuan, quality=88)


def loss_awal_akhir(path_csv):
    with path_csv.open(encoding="utf-8") as f:
        baris = list(csv.DictReader(f))
    if not baris:
        return None, None
    halus = [float(b["loss_halus"]) for b in baris]
    return round(halus[min(20, len(halus) - 1)], 4), round(halus[-1], 4)


def salin(run):
    run = Path(run)
    if not run.is_dir():
        print(f"Lewati {run}: folder tidak ada.")
        return
    out = TUJUAN / run.name
    out.mkdir(parents=True, exist_ok=True)
    disalin, kurang = [], []

    for nama in ("ringkasan.json", "konfigurasi.json", "kurva_loss.png", "kurva_loss.csv"):
        if (run / nama).exists():
            shutil.copy2(run / nama, out / nama)
            disalin.append(nama)
        else:
            kurang.append(nama)

    if (run / "galeri.png").exists():
        simpan_jpg(run / "galeri.png", out / "galeri.jpg")
        disalin.append("galeri.jpg")
    else:
        kurang.append("galeri.png")

    galeri = run / "galeri"
    if galeri.is_dir():
        (out / "galeri").mkdir(exist_ok=True)
        for png in sorted(galeri.glob("*.png")):
            simpan_jpg(png, out / "galeri" / f"{png.stem}.jpg", UKURAN_PENUH)
        if (galeri / "prompt.txt").exists():
            shutil.copy2(galeri / "prompt.txt", out / "galeri" / "prompt.txt")
        disalin.append(f"galeri/ ({len(list(galeri.glob('*.png')))} gambar)")

    hasil = {"run": run.name}
    if (run / "ringkasan.json").exists():
        hasil.update(json.loads((run / "ringkasan.json").read_text(encoding="utf-8")))
    lora = run / "pytorch_lora_weights.safetensors"
    hasil["ukuran_lora_mb"] = round(lora.stat().st_size / 2**20, 1) if lora.exists() else None
    if (run / "kurva_loss.csv").exists():
        hasil["loss_awal_halus"], hasil["loss_akhir_halus"] = loss_awal_akhir(run / "kurva_loss.csv")
    (out / "hasil.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{run.name} -> {out}: {', '.join(disalin) or 'tidak ada'}")
    if kurang:
        print(f"  belum ada: {', '.join(kurang)} (jalankan plot_loss.py / galeri.py dulu kalau perlu)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="folder run di outputs/")
    for run in p.parse_args().runs:
        salin(run)


if __name__ == "__main__":
    main()
