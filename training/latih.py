"""Menjalankan training LoRA SDXL dari file konfigurasi di training/configs/.

Training memakai skrip resmi Diffusers `train_text_to_image_lora_sdxl.py`, diunduh otomatis
sesuai versi diffusers yang terpasang (KONTRAK.md bagian 1: satu jalur training saja).

Contoh:
    python training/latih.py training/configs/tes_dummy.json        # tes asap pakai data dummy
    python training/latih.py training/configs/r16_baseline.json     # run utama
    python training/latih.py training/configs/r16_baseline.json --lanjut   # lanjut dari checkpoint terakhir

Hasil ada di outputs/<nama run>/:
    pytorch_lora_weights.safetensors   file LoRA akhir
    checkpoint-<langkah>/              checkpoint berkala (berisi LoRA pada langkah itu)
    logs/                              log TensorBoard (train_loss)
    konfigurasi.json, perintah.txt     untuk replikasi dan laporan
    ringkasan.json                     waktu training, puncak VRAM, dan status
"""

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

FOLDER_SKRIP = Path("training/vendor")
NAMA_SKRIP = "train_text_to_image_lora_sdxl.py"
URL_SKRIP = "https://raw.githubusercontent.com/huggingface/diffusers/v{versi}/examples/text_to_image/" + NAMA_SKRIP


def baca_konfigurasi(path):
    """Baca config; kalau punya kunci "dasar", gabungkan dengan config dasarnya (args di-override)."""
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "dasar" in cfg:
        dasar = baca_konfigurasi(path.parent / cfg["dasar"])
        args = {**dasar["args"], **cfg.get("args", {})}
        cfg = {**dasar, **{k: v for k, v in cfg.items() if k not in ("dasar", "args")}, "args": args}
    for kunci in ("nama", "data", "args"):
        if kunci not in cfg:
            raise SystemExit(f"Konfigurasi {path} tidak punya kunci '{kunci}'.")
    return cfg


def pastikan_skrip():
    """Unduh skrip training resmi yang cocok dengan versi diffusers terpasang, kalau belum ada."""
    import diffusers

    versi = diffusers.__version__
    tujuan = FOLDER_SKRIP / f"v{versi}" / NAMA_SKRIP
    if tujuan.exists():
        return tujuan
    if "dev" in versi:
        raise SystemExit(f"diffusers {versi} adalah versi dev; pasang versi rilis sesuai requirements.txt.")
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    url = URL_SKRIP.format(versi=versi)
    print(f"Mengunduh skrip training resmi diffusers v{versi}...")
    urllib.request.urlretrieve(url, tujuan)
    return tujuan


class PantauVram:
    """Catat pemakaian VRAM tertinggi lewat nvidia-smi selama training berjalan.

    Angkanya pemakaian seluruh GPU, jadi termasuk sekitar 0,5 GB yang dipakai Windows.
    """

    def __init__(self, jeda=5):
        self.jeda = jeda
        self.puncak_mib = None
        self._berhenti = threading.Event()
        self._thread = threading.Thread(target=self._jalan, daemon=True)

    def _jalan(self):
        perintah = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--id=0"]
        while not self._berhenti.is_set():
            try:
                mib = int(subprocess.check_output(perintah, text=True, timeout=10).strip())
                self.puncak_mib = max(self.puncak_mib or 0, mib)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self._berhenti.wait(self.jeda)

    def __enter__(self):
        if shutil.which("nvidia-smi"):
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._berhenti.set()

    @property
    def puncak_gb(self):
        return None if self.puncak_mib is None else round(self.puncak_mib / 1024, 1)


def ke_argumen(args):
    """Ubah dict {"rank": 16, "gradient_checkpointing": true} jadi daftar argumen CLI."""
    hasil = []
    for k, v in args.items():
        if v is None or v is False:
            continue
        hasil.append(f"--{k}")
        if v is not True:
            hasil.append(str(v))
    return hasil


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="file JSON di training/configs/")
    p.add_argument("--lanjut", action="store_true", help="lanjutkan dari checkpoint terakhir run ini")
    p.add_argument("--cek", action="store_true", help="cetak perintah saja, tanpa menjalankan training")
    a = p.parse_args()

    cfg = baca_konfigurasi(a.config)
    data = Path(cfg["data"])
    if not (data / "metadata.jsonl").exists():
        raise SystemExit(f"{data / 'metadata.jsonl'} tidak ditemukan. Ekstrak dataset dulu (lihat data/README.md).")
    lain = sorted(f.name for f in data.glob("metadata.*") if f.suffix != ".jsonl")
    if lain:
        raise SystemExit(
            f"Di {data} ada {', '.join(lain)} selain metadata.jsonl. Loader Hugging Face menolak lebih dari "
            f"satu jenis file metadata, jadi pindahkan file itu keluar dari {data} dulu."
        )

    out = Path("outputs") / cfg["nama"]
    args = {**cfg["args"], "train_data_dir": data.as_posix(), "output_dir": out.as_posix()}
    if a.lanjut:
        args["resume_from_checkpoint"] = "latest"

    skrip = pastikan_skrip()
    perintah = [sys.executable, str(skrip), *ke_argumen(args)]
    print("Perintah:\n  " + " ".join(perintah))
    if a.cek:
        return

    out.mkdir(parents=True, exist_ok=True)
    (out / "konfigurasi.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "perintah.txt").write_text(" ".join(perintah) + "\n", encoding="utf-8")

    mulai = datetime.now()
    t0 = time.perf_counter()
    with PantauVram() as vram:
        kode = subprocess.call(perintah)
    menit = (time.perf_counter() - t0) / 60

    ringkasan = {
        "nama": cfg["nama"],
        "mulai": mulai.strftime("%Y-%m-%d %H:%M"),
        "durasi_menit": round(menit, 1),
        "puncak_vram_gb": vram.puncak_gb,
        "berhasil": kode == 0,
        "lanjutan": a.lanjut,
    }
    (out / "ringkasan.json").write_text(json.dumps(ringkasan, indent=2), encoding="utf-8")
    status = "Selesai" if kode == 0 else f"GAGAL (kode {kode})"
    print(f"\n{status} dalam {menit:.1f} menit. Puncak VRAM {vram.puncak_gb} GB. Hasil di {out}")
    sys.exit(kode)


if __name__ == "__main__":
    main()
