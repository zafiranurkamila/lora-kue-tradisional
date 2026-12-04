"""Membuat kurva loss training dari log TensorBoard, untuk laporan.

Loss diffusion sangat berisik (tiap langkah memakai timestep dan noise acak), jadi grafik menampilkan
loss mentah (tipis) dan versi yang dihaluskan dengan rata-rata bergerak eksponensial (tebal).

Contoh:
    python training/plot_loss.py outputs/r16_baseline
    python training/plot_loss.py outputs/r16_baseline outputs/r8 outputs/r32 --out docs/hasil/kurva_loss_rank.png

Satu run: grafik disimpan di outputs/<run>/kurva_loss.png, dan nilainya di kurva_loss.csv.
Beberapa run: hanya kurva halus, digambar bersama untuk dibandingkan.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

TAG = "train_loss"


def baca_loss(folder_run):
    file_log = sorted(Path(folder_run).rglob("events.out.tfevents*"))
    if not file_log:
        raise SystemExit(f"Tidak ada log TensorBoard di {folder_run}. Apakah training sudah jalan?")
    nilai = {}
    for f in file_log:  # gabungkan semua file log (misalnya kalau training dilanjutkan)
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        if TAG not in ea.Tags().get("scalars", []):
            continue
        for e in ea.Scalars(TAG):
            nilai[e.step] = e.value
    if not nilai:
        raise SystemExit(f"Log di {folder_run} tidak berisi '{TAG}'.")
    urut = sorted(nilai)
    return urut, [nilai[s] for s in urut]


def haluskan(ys, bobot):
    hasil, rata = [], ys[0]
    for y in ys:
        rata = bobot * rata + (1 - bobot) * y
        hasil.append(rata)
    return hasil


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="folder run di outputs/")
    p.add_argument("--halus", type=float, default=0.95, help="bobot penghalusan 0-1 (default 0.95)")
    p.add_argument("--out", help="path gambar hasil")
    a = p.parse_args()

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    satu_run = len(a.runs) == 1

    for run in a.runs:
        xs, ys = baca_loss(run)
        halus = haluskan(ys, a.halus)
        nama = Path(run).name
        if satu_run:
            ax.plot(xs, ys, color="#9cc9a6", linewidth=0.8, label="loss per langkah")
            ax.plot(xs, halus, color="#1f5d3a", linewidth=2.4, label=f"dihaluskan (EMA {a.halus})")
            with (Path(run) / "kurva_loss.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["langkah", "loss", "loss_halus"])
                w.writerows(zip(xs, ys, (round(h, 6) for h in halus)))
        else:
            ax.plot(xs, halus, linewidth=2.2, label=nama)
        print(f"{nama}: {len(xs)} langkah, loss awal (halus) {halus[min(20, len(halus) - 1)]:.4f}, "
              f"loss akhir (halus) {halus[-1]:.4f}")

    ax.set_xlabel("Langkah training")
    ax.set_ylabel("Train loss (MSE noise)")
    judul = Path(a.runs[0]).name if satu_run else "Perbandingan run"
    ax.set_title(f"Kurva loss: {judul}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = Path(a.out) if a.out else Path(a.runs[0]) / "kurva_loss.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Grafik disimpan di {out}")


if __name__ == "__main__":
    main()
