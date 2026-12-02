"""Generate gambar evaluasi dari daftar prompt tetap, untuk baseline maupun LoRA.

Prompt, seed, steps, dan guidance dibaca dari file JSON (format: training/prompts_contoh.json),
sehingga gambar base dan LoRA dibuat dengan kondisi yang identik.

Contoh:
    # baseline (SDXL polos)
    python training/generate.py --prompts eval/prompts.json --nama base --out outputs/baseline

    # setelah training
    python training/generate.py --prompts eval/prompts.json --nama lora \
        --lora outputs/<nama_run>/pytorch_lora_weights.safetensors --out outputs/eval_lora

Nama file: <nama>_<kue>_p<nomor prompt>_s<seed>.png (KONTRAK.md bagian 6).
Gambar yang sudah ada dilewati, jadi kalau proses terhenti cukup jalankan ulang perintah yang sama.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from pipeline import buat_gambar, muat_pipeline

KOLOM_CSV = ["file", "model", "kue", "prompt_no", "seed", "prompt", "negative_prompt",
             "steps", "guidance", "detik"]


def baca_prompts(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for kunci in ("seeds", "kue"):
        if kunci not in data:
            raise SystemExit(f"File {path} tidak punya kunci '{kunci}'. Lihat training/prompts_contoh.json.")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True, help="file JSON berisi daftar prompt dan seed")
    p.add_argument("--nama", required=True, help="awalan nama file, misalnya base atau lora")
    p.add_argument("--out", required=True, help="folder hasil")
    p.add_argument("--lora", help="path file/folder LoRA; kosongkan untuk SDXL polos")
    p.add_argument("--cpu-offload", action="store_true", help="pakai kalau kena out of memory")
    args = p.parse_args()

    data = baca_prompts(args.prompts)
    seeds = data["seeds"]
    steps = data.get("steps", 30)
    guidance = data.get("guidance", 7.0)
    negative = data.get("negative_prompt") or None

    tugas = [
        (kue, i, prompt, seed)
        for kue, daftar in data["kue"].items()
        for i, prompt in enumerate(daftar, start=1)
        for seed in seeds
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "daftar.csv"
    csv_baru = not csv_path.exists()

    sisa = [t for t in tugas if not (out / f"{args.nama}_{t[0]}_p{t[1]}_s{t[3]}.png").exists()]
    print(f"Total {len(tugas)} gambar, {len(tugas) - len(sisa)} sudah ada, {len(sisa)} akan dibuat.")
    if not sisa:
        return

    pipe = muat_pipeline(lora=args.lora, cpu_offload=args.cpu_offload)

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        tulis = csv.DictWriter(f, fieldnames=KOLOM_CSV)
        if csv_baru:
            tulis.writeheader()

        for n, (kue, i, prompt, seed) in enumerate(sisa, start=1):
            nama_file = f"{args.nama}_{kue}_p{i}_s{seed}.png"
            t0 = time.perf_counter()
            gambar = buat_gambar(pipe, prompt, seed, steps, guidance, negative_prompt=negative)
            detik = time.perf_counter() - t0
            gambar.save(out / nama_file)

            tulis.writerow({
                "file": nama_file, "model": args.nama, "kue": kue, "prompt_no": i, "seed": seed,
                "prompt": prompt, "negative_prompt": negative or "", "steps": steps,
                "guidance": guidance, "detik": f"{detik:.1f}",
            })
            f.flush()
            print(f"[{n}/{len(sisa)}] {nama_file} ({detik:.1f} detik)")

    print(f"Selesai. Puncak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB. Hasil di {out}")


if __name__ == "__main__":
    main()
