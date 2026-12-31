import json, os
from PIL import Image, ImageDraw, ImageFont

KUE = ["klepon", "serabi", "dadar gulung", "kue lapis"]
SEEDS = [42, 123, 777]
BASE, LORA = "eval/eval_base", "eval/eval_lora"
OUT = "docs/hasil/evaluasi"
THUMB = 256
prompts = json.load(open("eval/prompts.json", encoding="utf-8"))["kue"]

try:
    font = ImageFont.load_default(size=16)
except TypeError:
    font = ImageFont.load_default()

def path(model, kue, p, s):
    d = BASE if model == "base" else LORA
    return f"{d}/{model}_{kue}_p{p}_s{s}.png"

def galeri(kue):
    lm, tm, g = 110, 64, 6
    W, H = lm + 6 * (THUMB + g), tm + 3 * (THUMB + g)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((lm, 8), "SDXL polos", fill="black", font=font)
    d.text((lm + 3 * (THUMB + g), 8), "LoRA r8", fill="black", font=font)
    for c in range(6):
        model = "base" if c < 3 else "lora"
        s = SEEDS[c % 3]
        x = lm + c * (THUMB + g)
        d.text((x, 36), f"seed {s}", fill="gray", font=font)
        for r, p in enumerate((1, 2, 3)):
            y = tm + r * (THUMB + g)
            t = Image.open(path(model, kue, p, s)).convert("RGB").resize((THUMB, THUMB))
            im.paste(t, (x, y))
    for r, p in enumerate((1, 2, 3)):
        d.text((8, tm + r * (THUMB + g) + THUMB // 2), f"prompt {p}", fill="black", font=font)
    return im

os.makedirs(f"{OUT}/perbandingan", exist_ok=True)
baris = ["| Kue | Prompt | SDXL polos | LoRA r8 |", "|---|---|---|---|"]
for kue in KUE:
    k_ = kue.replace(" ", "_")
    galeri(kue).save(f"{OUT}/galeri_{k_}.jpg", quality=90)
    for p in (1, 2, 3):
        sel = []
        for model in ("base", "lora"):
            nama = f"{k_}_p{p}_{model}.jpg"
            Image.open(path(model, kue, p, 42)).convert("RGB").resize((384, 384)).save(
                f"{OUT}/perbandingan/{nama}", quality=90)
            sel.append(f'<img src="perbandingan/{nama}" width="220">')
        teks = prompts[kue][p - 1]
        baris.append(f"| {kue.title()} | p{p}: `{teks}` | {sel[0]} | {sel[1]} |")

with open(f"{OUT}/tabel_perbandingan.md", "w", encoding="utf-8") as fh:
    fh.write("\n".join(baris) + "\n")
print("Selesai. Lihat folder", OUT)
