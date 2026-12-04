"""Membuat dataset dummy kecil untuk tes asap (smoke test) training, sebelum dataset asli dari Safira siap.

Isinya 8 gambar lingkaran berwarna 1024x1024 dengan metadata.jsonl berformat sama dengan dataset asli
(KONTRAK.md bagian 4). Tujuannya hanya memastikan training bisa jalan, muat di VRAM, dan mengukur
waktu per langkah. Hasil LoRA dari data ini tidak dipakai.

    python training/buat_dummy.py
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path("data/dummy/train")
WARNA = {
    "hijau": (60, 160, 70),
    "cokelat": (130, 75, 30),
    "kuning": (235, 190, 60),
    "merah muda": (225, 90, 140),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    baris = []
    for i in range(8):
        nama_warna, rgb = list(WARNA.items())[i % len(WARNA)]
        img = Image.new("RGB", (1024, 1024), (245, 240, 225))
        d = ImageDraw.Draw(img)
        for _ in range(rng.randint(3, 6)):
            r = rng.randint(90, 180)
            x, y = rng.randint(r, 1024 - r), rng.randint(r, 1024 - r)
            d.ellipse([x - r, y - r, x + r, y + r], fill=rgb, outline=(40, 40, 40), width=6)
        nama = f"dummy_{i + 1:02d}.jpg"
        img.save(OUT / nama, quality=95)
        baris.append({"file_name": nama, "text": f"a photo of dummycake, {nama_warna} round cakes on a plate"})

    with (OUT / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for b in baris:
            f.write(json.dumps(b) + "\n")
    print(f"{len(baris)} gambar dummy + metadata.jsonl dibuat di {OUT}")


if __name__ == "__main__":
    main()
