"""
Analisis dataset untuk laporan.

Hasil (di data/kue_v1/laporan/):
- jumlah_per_kelas.png : bar chart jumlah foto per kue (train vs holdout)
- grid_<kue>.png       : grid 4x4 contoh foto per kue
- ringkasan.csv        : jumlah + statistik resolusi asli per kue
                         (resolusi asli dibaca dari resolusi_asli.csv buatan rapikan_foto.py)

Pemakaian:
    python scripts/analisis_data.py
    python scripts/analisis_data.py --root data/kue_v1 --grid 4
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buat_metadata import nama_kue_dari_file  # noqa: E402


def hitung(folder: Path) -> Counter:
    return Counter(nama_kue_dari_file(f.name) for f in folder.glob("*.jpg")) if folder.exists() else Counter()


def bar_chart(train: Counter, holdout: Counter, out: Path):
    kelas = sorted(set(train) | set(holdout))
    t = [train[k] for k in kelas]
    h = [holdout[k] for k in kelas]
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(kelas)), 4.5))
    ax.bar(kelas, t, label="train", color="#4C78A8")
    ax.bar(kelas, h, bottom=t, label="holdout", color="#F58518")
    for i, (a, b) in enumerate(zip(t, h)):
        ax.text(i, a + b + 0.4, str(a + b), ha="center", fontsize=10)
    ax.set_ylabel("Jumlah foto")
    ax.set_title("Jumlah foto per jenis kue")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def grid(files, kelas: str, n: int, out: Path):
    files = files[: n * n]
    fig, axes = plt.subplots(n, n, figsize=(2.2 * n, 2.2 * n))
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, files):
        with Image.open(f) as im:
            im.thumbnail((256, 256))
            ax.imshow(im)
        ax.set_title(f.name, fontsize=7)
    fig.suptitle(f"Contoh foto: {kelas} ({len(files)} ditampilkan)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/kue_v1")
    ap.add_argument("--grid", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.root)
    out = root / "laporan"
    out.mkdir(exist_ok=True)

    train, holdout = hitung(root / "train"), hitung(root / "holdout")
    bar_chart(train, holdout, out / "jumlah_per_kelas.png")

    per_kelas = defaultdict(list)
    for d in ("train", "holdout"):
        for f in sorted((root / d).glob("*.jpg")):
            per_kelas[nama_kue_dari_file(f.name)].append(f)
    for kelas, files in per_kelas.items():
        grid(files, kelas, args.grid, out / f"grid_{kelas.replace(' ', '_')}.png")

    # Resolusi asli
    res = defaultdict(list)
    log = root / "resolusi_asli.csv"
    if log.exists():
        with open(log, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                res[r["kelas"].replace("_", " ")].append((int(r["lebar_asli"]), int(r["tinggi_asli"])))

    rows = []
    for k in sorted(per_kelas):
        sisi_min = [min(w, h) for w, h in res.get(k, [])]
        rows.append({
            "kue": k, "train": train[k], "holdout": holdout[k], "total": train[k] + holdout[k],
            "sisi_terpendek_min": min(sisi_min) if sisi_min else "",
            "sisi_terpendek_median": int(median(sisi_min)) if sisi_min else "",
            "sisi_terpendek_maks": max(sisi_min) if sisi_min else "",
        })
    with open(out / "ringkasan.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'kue':<16}{'train':>7}{'holdout':>9}{'total':>7}{'res.min':>9}{'res.median':>12}")
    for r in rows:
        print(f"{r['kue']:<16}{r['train']:>7}{r['holdout']:>9}{r['total']:>7}"
              f"{str(r['sisi_terpendek_min']):>9}{str(r['sisi_terpendek_median']):>12}")
    if not log.exists():
        print("\n(resolusi_asli.csv tidak ditemukan, kolom resolusi kosong)")
    print(f"\nGrafik & grid tersimpan di {out}/")


if __name__ == "__main__":
    main()
