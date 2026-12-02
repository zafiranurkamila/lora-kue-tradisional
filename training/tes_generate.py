"""Tes generate satu gambar dengan SDXL polos untuk memastikan pipeline jalan.

Contoh:
    python training/tes_generate.py --prompt "a photo of klepon, on a banana leaf"
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch

from pipeline import buat_gambar, muat_pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default="a photo of klepon, on a banana leaf")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--lora", help="path file/folder LoRA (opsional)")
    p.add_argument("--cpu-offload", action="store_true", help="pakai kalau kena out of memory")
    p.add_argument("--out", default="outputs/tes")
    args = p.parse_args()

    t0 = time.perf_counter()
    pipe = muat_pipeline(lora=args.lora, cpu_offload=args.cpu_offload)
    print(f"Model dimuat dalam {time.perf_counter() - t0:.1f} detik")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    gambar = buat_gambar(pipe, args.prompt, args.seed, args.steps, args.guidance)
    durasi = time.perf_counter() - t0
    vram = torch.cuda.max_memory_allocated() / 1024**3

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"tes_{datetime.now():%Y%m%d_%H%M%S}_s{args.seed}.png"
    gambar.save(file)

    print(f"Prompt      : {args.prompt}")
    print(f"Seed/steps  : {args.seed} / {args.steps}")
    print(f"Waktu       : {durasi:.1f} detik")
    print(f"Puncak VRAM : {vram:.1f} GB")
    print(f"Tersimpan   : {file}")


if __name__ == "__main__":
    main()
