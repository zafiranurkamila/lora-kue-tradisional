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
import html
import random
import sys
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Hanya kue yang ada di dataset training (data/kue_v1).
JENIS_KUE = ["klepon", "serabi", "dadar gulung", "kue lapis"]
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
        dasar = gambar_dummy("SDXL TANPA LoRA\n" + info, seed, "#555555")
        lora = gambar_dummy("SDXL DENGAN LoRA\n" + info, seed, "#2E7D32")
    else:
        dasar = generate(PIPE, full_prompt, negative, steps, guidance, seed, False, ARGS.size)
        lora = generate(PIPE, full_prompt, negative, steps, guidance, seed, True, ARGS.size)

    return dasar, lora, seed, kartu_info(full_prompt, seed, steps, guidance)


def kartu_info(full_prompt, seed, steps, guidance):
    return (
        '<div class="kartu-info">'
        '<div class="judul-kecil">Prompt yang dipakai</div>'
        f'<code>{html.escape(full_prompt)}</code>'
        '<div class="meta">'
        f'<span>Seed {seed}</span><span>{int(steps)} langkah</span><span>Guidance {guidance}</span>'
        '</div>'
        '</div>'
    )


# ---------------------------------------------------------------- UI
CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
#kepala { text-align: center; padding: 28px 16px 8px; }
#kepala h1 { font-size: 2.1rem; margin: 0 0 6px; color: var(--body-text-color); }
#kepala p { margin: 0; color: var(--body-text-color-subdued); font-size: 1.02rem; }
#kepala .lencana { display: inline-block; margin-top: 12px; padding: 4px 12px; border-radius: 999px;
                   background: var(--color-accent-soft); color: var(--color-accent); font-size: 0.85rem; font-weight: 600; }
.panel { border-radius: 16px !important; }
.judul-bagian { font-weight: 700; color: var(--body-text-color); font-size: 1.05rem; margin-bottom: 2px; }
#tombol-buat { font-size: 1.05rem; padding: 12px 0; border-radius: 12px; }
.label-gambar { text-align: center; font-weight: 700; margin: 0 0 6px; }
.label-gambar.dasar { color: var(--body-text-color-subdued); }
.label-gambar.lora { color: var(--color-accent); }
.kartu-info { color: var(--body-text-color); background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 16px; }
.kartu-info .judul-kecil { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em;
                           color: var(--body-text-color-subdued); margin-bottom: 6px; font-weight: 600; }
.kartu-info code { white-space: pre-wrap; font-size: 0.92rem; color: var(--body-text-color); background: none; }
.kartu-info .meta { margin-top: 8px; font-size: 0.85rem; color: var(--body-text-color-subdued);
                     display: flex; gap: 16px; flex-wrap: wrap; }
#kaki { text-align: center; color: var(--body-text-color-subdued); font-size: 0.85rem; padding: 8px 0 20px; }
"""

TEMA = gr.themes.Soft(primary_hue="green", secondary_hue="emerald", neutral_hue="stone",
                      radius_size="lg")


def buat_ui():
    with gr.Blocks(title="Kue Tradisional Indonesia dengan LoRA") as demo:
        gr.HTML(
            '<div id="kepala">'
            "<h1>Kue Tradisional Indonesia</h1>"
            "<p>Bandingkan gambar dari SDXL biasa dengan SDXL yang sudah dilatih LoRA kue tradisional</p>"
            '<span class="lencana">'
            + ("Mode dummy, model tidak dimuat" if ARGS.dummy else "LoRA rank 8, langkah 1250")
            + "</span></div>"
        )

        # Hasil: dua gambar berdampingan di atas
        with gr.Row(equal_height=True):
            with gr.Column(min_width=260):
                gr.HTML('<div class="label-gambar dasar">SDXL tanpa LoRA</div>')
                out_dasar = gr.Image(type="pil", show_label=False, height=480)
            with gr.Column(min_width=260):
                gr.HTML('<div class="label-gambar lora">SDXL dengan LoRA kue</div>')
                out_lora = gr.Image(type="pil", show_label=False, height=480)
        info = gr.HTML(
            '<div class="kartu-info"><div class="judul-kecil">Cara pakai</div>'
            "Pilih kue, atur suasana foto kalau perlu, lalu tekan Buat gambar<br>"
            "Kedua gambar memakai prompt dan seed yang sama, jadi perbedaannya murni karena LoRA</div>"
        )

        # Pengaturan di bawah gambar
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300, elem_classes="panel"):
                gr.HTML('<div class="judul-bagian">1. Pilih kue</div>')
                jenis = gr.Radio(JENIS_KUE, value=JENIS_KUE[0], show_label=False)

                gr.HTML('<div class="judul-bagian">2. Atur suasana foto (opsional)</div>')
                prompt = gr.Textbox(
                    show_label=False,
                    placeholder="contoh: on a banana leaf, top view, natural light",
                    lines=2,
                    info="Tulis dalam bahasa Inggris, misalnya alas, sudut kamera, atau pencahayaan",
                )
                deskripsi = gr.Checkbox(
                    value=True,
                    label="Tambahkan ciri khas kue secara otomatis",
                    info="Disarankan tetap menyala, tanpa ini LoRA sering gagal mengenali kue",
                )

            with gr.Column(scale=1, min_width=300, elem_classes="panel"):
                gr.HTML('<div class="judul-bagian">3. Buat gambar</div>')
                tombol = gr.Button("Buat gambar", variant="primary", elem_id="tombol-buat")

                with gr.Accordion("Pengaturan lanjutan", open=False):
                    negative = gr.Textbox(
                        label="Hindari (negative prompt)",
                        value="blurry, low quality, text, watermark, logo, deformed",
                    )
                    steps = gr.Slider(10, 60, value=30, step=1, label="Jumlah langkah")
                    guidance = gr.Slider(1.0, 15.0, value=7.0, step=0.5, label="Kepatuhan pada prompt")
                    with gr.Row():
                        seed = gr.Number(value=42, precision=0, label="Seed")
                        acak = gr.Checkbox(value=False, label="Seed acak")

                gr.Examples(
                    [["klepon", "on a banana leaf, top view"],
                     ["serabi", "with palm sugar sauce in a small bowl"],
                     ["dadar gulung", "on a white plate, close-up"],
                     ["kue lapis", "slices on a plate, side view"]],
                    inputs=[jenis, prompt],
                    label="Coba contoh",
                )

        gr.HTML('<div id="kaki">Proyek 2 Generative AI CAK4KBB3<br>Stable Diffusion XL dengan LoRA</div>')

        tombol.click(
            jalankan,
            inputs=[prompt, jenis, deskripsi, negative, steps, guidance, seed, acak],
            outputs=[out_dasar, out_lora, seed, info],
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

    buat_ui().queue(max_size=8).launch(server_port=ARGS.port, share=ARGS.share, theme=TEMA, css=CSS,
                                            footer_links=[])


if __name__ == "__main__":
    main()
