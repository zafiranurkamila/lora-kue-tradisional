import csv, glob, os, random, re, shutil

KUE = ["klepon", "serabi", "dadar gulung", "kue lapis"]
IMG = (".png", ".jpg", ".jpeg", ".webp")
BASE, LORA, HOLDOUT, OUT = "eval/eval_base", "eval/eval_lora", "data/kue_v1/holdout", "eval/survey"

def kunci(path):
    return re.sub(r"^(base|lora)_", "", os.path.basename(path))

def muat(d):
    return {kunci(f): f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(IMG)}

base, lora = muat(BASE), muat(LORA)
sama = sorted(set(base) & set(lora))
assert len(sama) == 36, f"Pasangan ditemukan: {len(sama)}, seharusnya 36"

random.seed(7)
os.makedirs(OUT, exist_ok=True)
rows, no = [], 0
for k in KUE:
    for p in (1, 2, 3):
        kandidat = [n for n in sama if n.startswith(f"{k}_p{p}_")]
        f = random.choice(kandidat)
        no += 1
        lora_di_a = random.random() < 0.5
        a_src, b_src = (lora[f], base[f]) if lora_di_a else (base[f], lora[f])
        shutil.copy(a_src, f"{OUT}/p{no:02d}_A.png")
        shutil.copy(b_src, f"{OUT}/p{no:02d}_B.png")
        rows.append({"pasangan": no, "kue": k, "prompt": f"p{p}", "file": f,
                     "A": "LoRA" if lora_di_a else "SDXL polos",
                     "B": "SDXL polos" if lora_di_a else "LoRA"})
    awal = k.replace(" ", "_") + "_"
    refs = sorted(r for r in glob.glob(os.path.join(HOLDOUT, "*"))
                  if os.path.basename(r).startswith(awal) and r.lower().endswith(IMG)
                  and not (k == "dadar gulung" and re.search(r"_(18|20)\.", r)))
    if refs:
        shutil.copy(refs[0], f"{OUT}/acuan_{awal[:-1]}{os.path.splitext(refs[0])[1]}")

with open(f"{OUT}/kunci.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)
print(no, "pasangan dibuat di", OUT)
