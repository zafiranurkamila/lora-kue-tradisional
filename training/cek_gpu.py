"""Cek apakah lingkungan di PC siap untuk training LoRA SDXL.

Jalankan dari folder repo:
    python training/cek_gpu.py
"""

import importlib
import shutil
import sys
from pathlib import Path

LIBRARY = ["torch", "torchvision", "diffusers", "transformers", "accelerate",
           "peft", "bitsandbytes", "datasets", "tensorboard", "gradio"]

DISK_MINIMAL_GB = 30

semua_ok = True


def lapor(ok, judul, detail=""):
    global semua_ok
    semua_ok = semua_ok and ok
    status = "OK   " if ok else "GAGAL"
    print(f"[{status}] {judul}" + (f": {detail}" if detail else ""))


def versi(nama):
    try:
        modul = importlib.import_module(nama)
        return getattr(modul, "__version__", "terpasang")
    except Exception as e:  # noqa: BLE001 - library opsional bisa gagal dengan berbagai error
        return None if isinstance(e, ModuleNotFoundError) else f"error saat import: {e}"


def main():
    print("=== Python ===")
    py_ok = sys.version_info[:2] in [(3, 11), (3, 12)]
    lapor(py_ok, "Versi Python", sys.version.split()[0])
    if not py_ok:
        print("        Pakai Python 3.11 atau 3.12 (lihat training/SETUP.md langkah 2).")

    print("\n=== Library ===")
    for nama in LIBRARY:
        v = versi(nama)
        lapor(v is not None and not str(v).startswith("error"), nama, v or "belum terpasang")

    print("\n=== GPU ===")
    cek_gpu()

    print("\n=== Disk ===")
    bebas_gb = shutil.disk_usage(Path.home()).free / 1024**3
    lapor(bebas_gb >= DISK_MINIMAL_GB, "Ruang kosong di drive cache Hugging Face",
          f"{bebas_gb:.0f} GB (minimal {DISK_MINIMAL_GB} GB)")

    print("\n" + ("Semua siap." if semua_ok else "Ada yang GAGAL, cek pesan di atas."))


def cek_gpu():
    try:
        import torch
    except ModuleNotFoundError:
        lapor(False, "PyTorch", "belum terpasang")
        return

    lapor(torch.version.cuda is not None, "PyTorch build CUDA", str(torch.version.cuda))
    if not torch.cuda.is_available():
        lapor(False, "GPU terdeteksi", "torch.cuda.is_available() = False")
        print("        Biasanya karena PyTorch versi CPU. Instal ulang dengan --index-url .../whl/cu128.")
        return

    props = torch.cuda.get_device_properties(0)
    lapor(True, "Nama GPU", props.name)
    lapor(True, "Compute capability", f"{props.major}.{props.minor}")
    vram_gb = props.total_memory / 1024**3
    lapor(vram_gb >= 12, "VRAM", f"{vram_gb:.1f} GB")
    lapor(torch.cuda.is_bf16_supported(), "Dukungan bf16")

    try:
        x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        hasil = (x @ x).float().sum().item()
        lapor(hasil == hasil, "Tes perkalian matriks di GPU")  # NaN != NaN
    except RuntimeError as e:
        lapor(False, "Tes perkalian matriks di GPU", str(e).splitlines()[0])
        print("        'no kernel image' berarti build PyTorch tidak mendukung GPU ini; pakai cu128.")


if __name__ == "__main__":
    main()
