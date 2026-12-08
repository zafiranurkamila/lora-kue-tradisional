"""
Demo Gradio: bandingkan SDXL dasar vs SDXL + LoRA kue, dengan seed yang sama.

Pemakaian:
    # Tes UI tanpa GPU/model (gambar dummy):
    python app/app.py --dummy

    # Beneran (di PC Zafira):
    python app/app.py --lora outputs/r8/checkpoint-1250        # model final
    python app/app.py --lora outputs/r8/checkpoint-1250 --share

Catatan:
- Pipeline dimuat SEKALI lewat muat_pipeline() dari training/pipeline.py.
- LoRA dipasang dengan adapter_name="kue". Hasil "model dasar" dibuat dengan
  pipe.disable_lora(), hasil LoRA dengan pipe.enable_lora(), jadi tidak perlu
  dua salinan SDXL di VRAM.
- Pipeline dan fungsi generate diambil dari training/pipeline.py (muat_pipeline,
  buat_gambar), jadi VAE fp16-fix, dtype, dan seed sama dengan generate evaluasi.
"""
import argparse
import random
import sys
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

JENIS_KUE = ["klepon", "serabi", "dadar gulung", "kue lapis", "onde onde"]
MAX_SEED = 2**32 - 1

PIPE = None
ARGS = None


# ---------------------------------------------------------------- pipeline
def siapkan_pipeline(lora_path: str, cpu_offload: bool = False):
    # import di sini supaya mode --dummy tidak butuh torch/diffusers
    from training.pipeline import muat_pipeline

    # SDXL dimuat tanpa LoRA dulu, lalu LoRA dipasang sebagai adapter bernama "kue"
    # supaya bisa dinyalakan/dimatikan tanpa memuat SDXL dua kali.
    pipe = muat_pipeline(lora=None, cpu_offload=cpu_offload)
    pipe.load_lora_weights(lora_path, adapter_name="kue")
    return pipe


def generate(pipe, prompt, negative, steps, guidance, seed, pakai_lora, size):
    from training.pipeline import buat_gambar  # sama persis dengan generate.py milik training

    if pakai_lora:
        pipe.enable_lora()
    else:
        pipe.disable_lora()
    return buat_gambar(pipe, prompt, int(seed), int(steps), float(guidance),
                       negative_prompt=negative or None, ukuran=size)


def gambar_dummy(teks: str, seed: int, warna: str) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (512, 512), warna)
    d = ImageDraw.Draw(img)
    for _ in range(12):  # lingkaran acak yang sama untuk seed yang sama
        x, y, r = rng.randint(40, 470), rng.randint(40, 470), rng.randint(15, 60)
        d.ellipse((x - r, y - r, x + r, y + r), outline="white", width=3)
    d.multiline_text((16, 16), teks, fill="white")
    return img


# ---------------------------------------------------------------- handler
# Deskripsi singkat per kue, diambil dari pola caption training. Tanpa deskripsi, LoRA sering
# gagal (misalnya "a photo of serabi on a banana leaf" menghasilkan daun kosong), karena model
# lebih mengaitkan tampilan kue dengan deskripsinya daripada dengan namanya.
# Lihat docs/hasil/banding_kandidat/README.md.
DESKRIPSI_KUE = {
    "klepon": "green glutinous rice balls coated with grated coconut",
    "serabi": "round white rice flour pancakes with holey surface",
    "dadar gulung": "green pandan crepe rolls with sweet coconut filling",
    "kue lapis": "layered steamed cake slices",
}


def susun_prompt(jenis_kue: str, prompt: str, pakai_deskripsi: bool = True) -> str:
    """Susun prompt dengan pola caption training: 'a photo of <kue>, <deskripsi>, <prompt tambahan>'."""
    prompt = (prompt or "").strip()
    awalan = f"a photo of {jenis_kue}"
    if prompt.lower().startswith(awalan):
        return prompt
    deskripsi = DESKRIPSI_KUE.get(jenis_kue) if pakai_deskripsi else None
    return ", ".join(bagian for bagian in (awalan, deskripsi, prompt) if bagian)


def jalankan(prompt, jenis_kue, pakai_deskripsi, negative, steps, guidance, seed, acak_seed):
    if acak_seed or seed is None or seed < 0:
        seed = random.randint(0, MAX_SEED)
    seed = int(seed)
    full_prompt = susun_prompt(jenis_kue, prompt, pakai_deskripsi)

    if ARGS.dummy:
        info = f"{full_prompt}\nsteps={steps} cfg={guidance} seed={seed}"
        dasar = gambar_dummy("MODEL DASAR\n" + info, seed, "#555555")
        lora = gambar_dummy("DENGAN LoRA\n" + info, seed, "#2E7D32")
    else:
        dasar = generate(PIPE, full_prompt, negative, steps, guidance, seed, False, ARGS.size)
        lora = generate(PIPE, full_prompt, negative, steps, guidance, seed, True, ARGS.size)

    return dasar, lora, seed, f"Prompt dipakai: `{full_prompt}`  |  seed: `{seed}`"


# ---------------------------------------------------------------- UI
def buat_ui():
    with gr.Blocks(title="Kue Tradisional: SDXL vs SDXL + LoRA") as demo:
        gr.Markdown(
            "# Kue Tradisional Indonesia — SDXL vs SDXL + LoRA\n"
            "Kedua gambar dibuat dengan prompt dan seed yang sama, jadi bedanya murni dari LoRA."
            + ("\n\n**Mode dummy**: model tidak dimuat." if ARGS.dummy else "")
        )
        with gr.Row():
            with gr.Column(scale=1):
                jenis = gr.Dropdown(JENIS_KUE, value=JENIS_KUE[0], label="Jenis kue")
                prompt = gr.Textbox(
                    label="Prompt tambahan",
                    placeholder="on a banana leaf, top view, natural light",
                    lines=2,
                )
                deskripsi = gr.Checkbox(
                    value=True,
                    label="Tambahkan deskripsi kue otomatis (disarankan)",
                )
                negative = gr.Textbox(
                    label="Negative prompt",
                    value="blurry, low quality, text, watermark, logo, deformed",
                )
                steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
                guidance = gr.Slider(1.0, 15.0, value=7.0, step=0.5, label="Guidance scale")
                with gr.Row():
                    seed = gr.Number(value=42, precision=0, label="Seed")
                    acak = gr.Checkbox(value=False, label="Seed acak")
                tombol = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    out_dasar = gr.Image(label="Model dasar (SDXL)", type="pil")
                    out_lora = gr.Image(label="Dengan LoRA kue", type="pil")
                info = gr.Markdown()

        tombol.click(
            jalankan,
            inputs=[prompt, jenis, deskripsi, negative, steps, guidance, seed, acak],
            outputs=[out_dasar, out_lora, seed, info],
        )
        gr.Examples(
            [["on a banana leaf, top view", "klepon"],
             ["stacked on a white plate, close-up", "dadar gulung"],
             ["freshly cooked in a clay pan", "serabi"]],
            inputs=[prompt, jenis],
        )
    return demo


def main():
    global PIPE, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", help="path folder/file LoRA (.safetensors)")
    ap.add_argument("--dummy", action="store_true", help="tes UI tanpa memuat model")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--cpu-offload", action="store_true", help="hemat VRAM, lebih lambat")
    ap.add_argument("--share", action="store_true", help="buat link publik Gradio")
    ARGS = ap.parse_args()

    if not ARGS.dummy:
        if not ARGS.lora:
            ap.error("--lora wajib diisi (atau pakai --dummy untuk tes UI)")
        if not Path(ARGS.lora).exists():
            ap.error(f"LoRA tidak ditemukan: {ARGS.lora}")
        print("Memuat SDXL + LoRA...")
        PIPE = siapkan_pipeline(ARGS.lora, ARGS.cpu_offload)

    buat_ui().queue(max_size=8).launch(server_port=ARGS.port, share=ARGS.share)


if __name__ == "__main__":
    main()
