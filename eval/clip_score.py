
import argparse, glob, os, re
import pandas as pd, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

KUE = ["klepon", "serabi", "dadar gulung", "kue lapis"]
IMG = (".png", ".jpg", ".jpeg", ".webp")

def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())

def kue_dari(path):
    n = norm(os.path.splitext(os.path.basename(path))[0])
    for k in KUE:
        if norm(k) in n:
            return k
    return None

def daftar(d):
    return sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(IMG))

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="eval/eval_base")
ap.add_argument("--lora", default="eval/eval_lora")
ap.add_argument("--holdout", default="data/kue_v1/holdout")
ap.add_argument("--out", default="eval/clip_scores.csv")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

@torch.no_grad()
def feat(path):
    x = proc(images=Image.open(path).convert("RGB"), return_tensors="pt").to(dev)
    f = model.visual_projection(model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
    return f / f.norm(dim=-1, keepdim=True)

refs = {}
for p in daftar(a.holdout):
    k = kue_dari(p)
    if k:
        refs.setdefault(k, []).append(feat(p))
for k in KUE:
    assert k in refs, f"Foto holdout untuk '{k}' tidak ditemukan di {a.holdout}"
    print(f"Holdout {k}: {len(refs[k])} foto")
    m = torch.cat(refs[k]).mean(0, keepdim=True)
    refs[k] = m / m.norm(dim=-1, keepdim=True)

rows = []
for nama, d in [("SDXL polos", a.base), ("LoRA r8", a.lora)]:
    for p in daftar(d):
        k = kue_dari(p)
        if k is None:
            print("Dilewati (kue tidak dikenali):", p)
            continue
        rows.append({"model": nama, "kue": k, "file": os.path.basename(p),
                     "skor": round((feat(p) @ refs[k].T).item(), 4)})

df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
print("\nJumlah gambar per model dan kue:")
print(df.groupby(["model", "kue"]).size().unstack())
print("\nRata-rata skor:")
print(df.groupby(["kue", "model"])["skor"].mean().unstack().round(4))
print("\nRata-rata keseluruhan:")
print(df.groupby("model")["skor"].mean().round(4))

