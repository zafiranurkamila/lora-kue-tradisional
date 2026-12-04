"""Membuat galeri sampel per checkpoint: bukti visual bahwa model makin bagus selama training.

Kolom pertama SDXL polos (tanpa LoRA), lalu tiap checkpoint, lalu LoRA akhir. Tiap baris satu prompt.
Semua gambar memakai seed yang sama, jadi perbedaannya murni karena training.

Contoh:
    python training/galeri.py outputs/r16_baseline
    python training/galeri.py outputs/r16_baseline --prompt "a photo of klepon, on a banana leaf" --prompt "a photo of serabi, top view"

Hasil: outputs/<run>/galeri.png, plus gambar ukuran penuh di outputs/<run>/galeri/.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from pipeline import buat_gambar, muat_pipeline

UKURAN_SEL = 384
TINGGI_LABEL = 44


def daftar_lora(folder_run):
    """[(label, path)] untuk tiap checkpoint berurutan, ditambah LoRA akhir kalau ada."""
    run = Path(folder_run)
    ckpt = [d for d in run.glob("checkpoint-*") if (d / "pytorch_lora_weights.safetensors").exists()]
    ckpt.sort(key=lambda d: int(d.name.split("-")[1]))
    hasil = [(f"langkah {d.name.split('-')[1]}", d) for d in ckpt]
    if (run / "pytorch_lora_weights.safetensors").exists():
        hasil.append(("akhir", run))
    return hasil


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="folder run di outputs/")
    p.add_argument("--prompt", action="append", help="boleh diulang; default satu prompt klepon")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.0)
    a = p.parse_args()

    prompts = a.prompt or ["a photo of klepon, on a banana leaf"]
    loras = daftar_lora(a.run)
    if not loras:
        raise SystemExit(f"Tidak ada checkpoint atau LoRA di {a.run}.")

    folder = Path(a.run) / "galeri"
    folder.mkdir(parents=True, exist_ok=True)
    kolom = [("SDXL polos", None), *loras]
    print(f"{len(prompts)} prompt × {len(kolom)} kolom = {len(prompts) * len(kolom)} gambar")

    pipe = muat_pipeline()
    sel = {}
    for label, path in kolom:
        if path is not None:
            pipe.load_lora_weights(str(path))
        for i, prompt in enumerate(prompts):
            nama = f"p{i + 1}_{label.replace(' ', '_')}.png"
            gambar = buat_gambar(pipe, prompt, a.seed, a.steps, a.guidance)
            gambar.save(folder / nama)
            sel[(i, label)] = gambar.resize((UKURAN_SEL, UKURAN_SEL))
            print(f"  {label}, prompt {i + 1}: selesai")
        if path is not None:
            pipe.unload_lora_weights()

    lebar = UKURAN_SEL * len(kolom)
    tinggi = (UKURAN_SEL + TINGGI_LABEL) * len(prompts)
    grid = Image.new("RGB", (lebar, tinggi), "white")
    d = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, prompt in enumerate(prompts):
        y = i * (UKURAN_SEL + TINGGI_LABEL)
        for j, (label, _) in enumerate(kolom):
            x = j * UKURAN_SEL
            d.text((x + 10, y + 10), label, fill="black", font=font)
            grid.paste(sel[(i, label)], (x, y + TINGGI_LABEL))

    out = Path(a.run) / "galeri.png"
    grid.save(out)
    (folder / "prompt.txt").write_text(
        "\n".join(f"p{i + 1}: {t}" for i, t in enumerate(prompts)) + f"\nseed: {a.seed}\n", encoding="utf-8"
    )
    print(f"Galeri disimpan di {out}")


if __name__ == "__main__":
    main()
