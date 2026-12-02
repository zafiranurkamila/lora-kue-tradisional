"""Memuat pipeline SDXL yang dipakai bersama oleh tes_generate.py dan generate.py.

Pengaturan di sini sama dengan yang dipakai saat training (KONTRAK.md bagian 5),
supaya gambar baseline dan gambar LoRA dibuat dengan kondisi yang identik.
"""

import torch

MODEL_SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE_FIX = "madebyollin/sdxl-vae-fp16-fix"


def muat_pipeline(lora=None, cpu_offload=False):
    """Kembalikan StableDiffusionXLPipeline di GPU, opsional dengan bobot LoRA."""
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    if not torch.cuda.is_available():
        raise SystemExit("GPU tidak terdeteksi. Jalankan dulu: python training/cek_gpu.py")

    dtype = torch.bfloat16
    vae = AutoencoderKL.from_pretrained(VAE_FIX, torch_dtype=dtype)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_SDXL,
        vae=vae,
        torch_dtype=dtype,
        variant="fp16",          # unduh bobot fp16 (sekitar 7 GB), bukan fp32 (sekitar 13 GB)
        use_safetensors=True,
    )
    if lora:
        pipe.load_lora_weights(lora)

    if cpu_offload:
        pipe.enable_model_cpu_offload()  # lebih hemat VRAM, lebih lambat
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(leave=False)
    return pipe


def buat_gambar(pipe, prompt, seed, steps, guidance, negative_prompt=None, ukuran=1024):
    """Generate satu gambar dengan seed tetap supaya hasilnya bisa diulang."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=ukuran,
        width=ukuran,
        generator=generator,
    ).images[0]
