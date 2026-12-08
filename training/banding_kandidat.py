"""Membandingkan beberapa LoRA kandidat untuk memilih model final (gambar + CLIP score).

Semua kandidat memakai prompt, seed, dan negative prompt yang sama, ditambah SDXL polos sebagai
pembanding. Prompt-nya sengaja berbeda dari prompt galeri dan caption training, supaya yang diukur
kemampuan umum, bukan hafalan.

Langkah:
    1. Generate gambar tiap kandidat. Gambar yang sudah ada dilewati, jadi aman dijalankan ulang.
    2. Hitung CLIP score (kemiripan gambar dengan prompt, skala 0–100) memakai openai/clip-vit-large-patch14.
    3. Simpan skor.csv (per gambar), ringkasan.csv (rata-rata per kandidat dan kue), dan banding.jpg (grid).

CLIP belum tentu mengenal nama kue Indonesia, jadi skornya hanya angka pendukung. Keputusan akhir
tetap melihat banding.jpg.

Contoh:
    python training/banding_kandidat.py --cek     # tampilkan daftar kandidat dan jumlah gambar saja
    python training/banding_kandidat.py
    python training/banding_kandidat.py --kandidat r16_1250=outputs/r16_baseline/checkpoint-1250 --kandidat r8_akhir=outputs/r8

Hasil di outputs/banding_kandidat/.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

KANDIDAT_DEFAULT = [
    "sdxl_polos=",
    "r16_1250=outputs/r16_baseline/checkpoint-1250",
    "r8_1250=outputs/r8/checkpoint-1250",
    "r32_akhir=outputs/r32",
    "lr5e-5_akhir=outputs/lr5e-5",
]
MODEL_CLIP = "openai/clip-vit-large-patch14"
UKURAN_SEL = 320
TINGGI_LABEL = 40


def baca_kandidat(daftar, cek_file=True):
    hasil = []
    for item in daftar:
        if "=" not in item:
            raise SystemExit(f"Format kandidat harus nama=path (path kosong untuk SDXL polos): {item}")
        nama, path = item.split("=", 1)
        if cek_file and path and not (Path(path) / "pytorch_lora_weights.safetensors").exists():
            raise SystemExit(f"LoRA {nama} tidak ditemukan: {Path(path) / 'pytorch_lora_weights.safetensors'}")
        hasil.append((nama, Path(path) if path else None))
    return hasil


def baca_tugas(path_prompts):
    data = json.loads(Path(path_prompts).read_text(encoding="utf-8"))
    tugas = [
        (kue, i, prompt, seed)
        for kue, daftar in data["kue"].items()
        for i, prompt in enumerate(daftar, start=1)
        for seed in data["seeds"]
    ]
    return data, tugas


def nama_file(kandidat, kue, i, seed):
    return f"{kandidat}_{kue.replace(' ', '_')}_p{i}_s{seed}.png"


def generate(kandidat, data, tugas, out):
    from pipeline import buat_gambar, muat_pipeline

    pipe = None
    for nama, path in kandidat:
        sisa = [t for t in tugas if not (out / nama_file(nama, t[0], t[1], t[3])).exists()]
        if not sisa:
            print(f"{nama}: semua {len(tugas)} gambar sudah ada")
            continue
        if pipe is None:
            pipe = muat_pipeline()
        if path is not None:
            pipe.load_lora_weights(str(path))
        for n, (kue, i, prompt, seed) in enumerate(sisa, start=1):
            gambar = buat_gambar(pipe, prompt, seed, data.get("steps", 30), data.get("guidance", 7.0),
                                 negative_prompt=data.get("negative_prompt") or None)
            gambar.save(out / nama_file(nama, kue, i, seed))
            print(f"{nama} [{n}/{len(sisa)}] {kue} p{i} s{seed}")
        if path is not None:
            pipe.unload_lora_weights()
    if pipe is not None:
        import torch

        del pipe
        torch.cuda.empty_cache()


def skor_clip(kandidat, tugas, out):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    perangkat = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_CLIP).to(perangkat).eval()
    prosesor = CLIPProcessor.from_pretrained(MODEL_CLIP)

    baris = []
    for nama, _ in kandidat:
        for kue, i, prompt, seed in tugas:
            gambar = Image.open(out / nama_file(nama, kue, i, seed)).convert("RGB")
            masukan = prosesor(text=[prompt], images=[gambar], return_tensors="pt",
                               padding=True, truncation=True).to(perangkat)
            with torch.no_grad():
                keluaran = model(**masukan)
            gambar_vec = keluaran.image_embeds / keluaran.image_embeds.norm(dim=-1, keepdim=True)
            teks_vec = keluaran.text_embeds / keluaran.text_embeds.norm(dim=-1, keepdim=True)
            skor = max(100 * (gambar_vec * teks_vec).sum().item(), 0)
            baris.append({"kandidat": nama, "kue": kue, "prompt_no": i, "seed": seed,
                          "prompt": prompt, "clip_score": round(skor, 2)})
    return baris


def tulis_ringkasan(baris, kandidat, out):
    with (out / "skor.csv").open("w", newline="", encoding="utf-8") as f:
        tulis = csv.DictWriter(f, fieldnames=list(baris[0]))
        tulis.writeheader()
        tulis.writerows(baris)

    daftar_kue = list(dict.fromkeys(b["kue"] for b in baris))
    nilai = defaultdict(list)
    for b in baris:
        nilai[(b["kandidat"], b["kue"])].append(b["clip_score"])
        nilai[(b["kandidat"], "rata-rata")].append(b["clip_score"])

    kolom = ["kandidat", *daftar_kue, "rata-rata"]
    tabel = [{"kandidat": nama, **{k: round(sum(nilai[(nama, k)]) / len(nilai[(nama, k)]), 2)
                                    for k in kolom[1:]}} for nama, _ in kandidat]
    with (out / "ringkasan.csv").open("w", newline="", encoding="utf-8") as f:
        tulis = csv.DictWriter(f, fieldnames=kolom)
        tulis.writeheader()
        tulis.writerows(tabel)

    print("\nCLIP score rata-rata (makin tinggi makin cocok dengan prompt):")
    print(" | ".join(f"{k:>12}" for k in kolom))
    for t in tabel:
        print(" | ".join(f"{t[k]:>12}" for k in kolom))


def buat_grid(kandidat, tugas, out):
    """Baris = tiap prompt (seed pertama), kolom = tiap kandidat."""
    from PIL import Image, ImageDraw, ImageFont

    seed_awal = tugas[0][3]
    baris_grid = [t for t in tugas if t[3] == seed_awal]
    grid = Image.new("RGB", (UKURAN_SEL * len(kandidat), (UKURAN_SEL + TINGGI_LABEL) * len(baris_grid)), "white")
    d = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for r, (kue, i, _, seed) in enumerate(baris_grid):
        y = r * (UKURAN_SEL + TINGGI_LABEL)
        for c, (nama, _) in enumerate(kandidat):
            x = c * UKURAN_SEL
            d.text((x + 8, y + 8), f"{nama} | {kue} p{i}", fill="black", font=font)
            sel = Image.open(out / nama_file(nama, kue, i, seed)).convert("RGB").resize((UKURAN_SEL, UKURAN_SEL))
            grid.paste(sel, (x, y + TINGGI_LABEL))
    grid.save(out / "banding.jpg", quality=88)
    print(f"Grid disimpan di {out / 'banding.jpg'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="training/prompts_kandidat.json")
    p.add_argument("--kandidat", action="append", help="nama=path, boleh diulang; default 4 kandidat + SDXL polos")
    p.add_argument("--out", default="outputs/banding_kandidat")
    p.add_argument("--cek", action="store_true", help="tampilkan rencana saja, tanpa generate")
    a = p.parse_args()

    data, tugas = baca_tugas(a.prompts)
    kandidat = baca_kandidat(a.kandidat or KANDIDAT_DEFAULT, cek_file=not a.cek)
    print(f"{len(kandidat)} kandidat x {len(tugas)} gambar = {len(kandidat) * len(tugas)} gambar")
    for nama, path in kandidat:
        print(f"  {nama}: {path or 'tanpa LoRA'}")
    if a.cek:
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    generate(kandidat, data, tugas, out)
    tulis_ringkasan(skor_clip(kandidat, tugas, out), kandidat, out)
    buat_grid(kandidat, tugas, out)


if __name__ == "__main__":
    main()
