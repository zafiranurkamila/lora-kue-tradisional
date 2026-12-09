"""Menyusun gambar evaluasi base vs LoRA jadi grid JPG yang ringan, untuk dicek, laporan, dan survei.

Gambar evaluasi dari generate.py (outputs/eval_base, outputs/eval_lora) terlalu besar untuk Git.
Script ini mengambil satu seed, menaruh base dan LoRA berdampingan per prompt (satu baris per kue),
lalu menyimpan JPG kecil.

Contoh:
    python training/grid_eval.py
    python training/grid_eval.py --seed 42 --seed 123 --seed 777

Hasil: docs/hasil/eval/grid_s<seed>.jpg
"""

import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

UKURAN_SEL = 320
TINGGI_LABEL = 66
LEBAR_TEKS = 80
JARAK = 24


def muat_font(ukuran):
    for nama in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nama, ukuran)
        except OSError:
            continue
    return ImageFont.load_default()


def buat_grid(data, folder_base, folder_lora, seed, out):
    """Baris = kue, kolom = pasangan (base, LoRA) untuk tiap prompt."""
    daftar_kue = list(data["kue"].items())
    n_prompt = max(len(d) for _, d in daftar_kue)
    lebar_pasangan = UKURAN_SEL * 2 + JARAK
    grid = Image.new("RGB", (lebar_pasangan * n_prompt - JARAK, 50 + (TINGGI_LABEL + UKURAN_SEL + JARAK) * len(daftar_kue)),
                     "white")
    d = ImageDraw.Draw(grid)
    font, font_kecil = muat_font(24), muat_font(16)
    hilang = []

    d.text((10, 12), f"Kiri: SDXL tanpa LoRA     Kanan: SDXL dengan LoRA     Seed {seed}", fill="black", font=font)
    for r, (kue, daftar) in enumerate(daftar_kue):
        y = 50 + r * (TINGGI_LABEL + UKURAN_SEL + JARAK)
        for i, prompt in enumerate(daftar, start=1):
            x0 = (i - 1) * lebar_pasangan
            label = "\n".join(textwrap.wrap(f"{kue} p{i}: {prompt}", LEBAR_TEKS)[:3])
            d.multiline_text((x0 + 8, y + 6), label, fill="black", font=font_kecil)
            for c, (nama, folder) in enumerate((("base", folder_base), ("lora", folder_lora))):
                path = folder / f"{nama}_{kue}_p{i}_s{seed}.png"
                x = x0 + c * UKURAN_SEL
                if path.exists():
                    grid.paste(Image.open(path).convert("RGB").resize((UKURAN_SEL, UKURAN_SEL)), (x, y + TINGGI_LABEL))
                else:
                    hilang.append(path.name)
                    d.rectangle((x, y + TINGGI_LABEL, x + UKURAN_SEL - 1, y + TINGGI_LABEL + UKURAN_SEL - 1),
                                outline="red")
                    d.text((x + 10, y + TINGGI_LABEL + 10), "tidak ada", fill="red", font=font_kecil)

    tujuan = out / f"grid_s{seed}.jpg"
    grid.save(tujuan, quality=85)
    print(f"{tujuan}: {sum(len(dd) for _, dd in daftar_kue)} prompt"
          + (f", {len(hilang)} gambar tidak ditemukan" if hilang else ""))
    for nama in hilang:
        print(f"  tidak ada: {nama}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="eval/prompts.json")
    p.add_argument("--base", default="outputs/eval_base")
    p.add_argument("--lora", default="outputs/eval_lora")
    p.add_argument("--seed", type=int, action="append", help="boleh diulang; default seed pertama di prompts.json")
    p.add_argument("--out", default="docs/hasil/eval")
    a = p.parse_args()

    data = json.loads(Path(a.prompts).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seed or data["seeds"][:1]:
        buat_grid(data, Path(a.base), Path(a.lora), seed, out)


if __name__ == "__main__":
    main()
