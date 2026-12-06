#!/usr/bin/env python3
"""Generate grayscale Week-12 charts strictly from persisted run artifacts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def finish(out_dir: Path, stem: str):
    plt.tight_layout()
    plt.savefig(out_dir / f"{stem}.png", dpi=180)
    plt.savefig(out_dir / f"{stem}.pdf")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    run_dir = ROOT / "runs/week12" / args.run_id
    out_dir = ROOT / "deliverables/week12" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
    abst = json.loads((run_dir / "abstention_curve.json").read_text(encoding="utf-8"))
    diff = json.loads((run_dir / "error_diff.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "models/week12" / args.run_id / "config.json").read_text(encoding="utf-8"))
    cm = np.load(run_dir / "confusion.npy")
    classes = cfg["classes"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})

    # Chart 1: Horizontal bar comparison across baseline + all Week-12 runs
    labels = ["Aturan kata kunci\n(W11)", "LogReg balanced\nWord 20k (W11)"]
    accs = [comp["baselines"]["keyword_rules"]["accuracy"], comp["baselines"]["week11_logreg_balanced"]["accuracy"]]
    f1s = [comp["baselines"]["keyword_rules"]["macro_f1"], comp["baselines"]["week11_logreg_balanced"]["macro_f1"]]
    short_names = {
        "A1_word20k_logreg_unweighted": "A1: LogReg unweighted\nWord 20k",
        "A2_word20k_logreg_sqrt": "A2: LogReg sqrt\nWord 20k",
        "B1_word50k_char50k_logreg_unweighted": "B1: LogReg unweighted\nWord+Char 100k",
        "B2_word50k_char50k_logreg_sqrt": "B2: LogReg sqrt\nWord+Char 100k",
        "C1_word50k_char50k_linearsvc_unweighted": "C1: LinearSVC cal.\nWord+Char 100k",
        "C2_word50k_char50k_linearsvc_sqrt": "C2: LinearSVC sqrt cal.\nWord+Char 100k",
        "C3_word50k_char50k_complement_nb": "C3: ComplementNB\nWord+Char 100k",
    }
    for exp in comp["experiments"]:
        labels.append(short_names.get(exp["id"], exp["id"]))
        accs.append(exp["accuracy"])
        f1s.append(exp["macro_f1"])

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.barh(y - 0.18, accs, 0.34, color="0.22", label="Akurasi validasi")
    ax.barh(y + 0.18, f1s, 0.34, color="0.65", label="Macro-F1 (123 kelas)")
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(a + 0.008, i - 0.18, f"{a:.1%}", va="center", fontsize=8)
        ax.text(f + 0.008, i + 0.18, f"{f:.4f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("Skor pada 30.971 data validasi")
    ax.set_title("Perbandingan bertahap: baseline Minggu 11 vs eksperimen Minggu 12")
    ax.legend(loc="upper right")
    ax.grid(axis="x", linestyle=":", color="0.8")
    finish(out_dir, "01-model-comparison")

    # Chart 2: Confusion matrix submatrix (12 largest train classes) for winning model
    with (ROOT / "training/train.csv").open(newline="", encoding="utf-8") as f:
        train_counts = Counter(r["label"] for r in csv.DictReader(f))
    common12 = [c for c, _ in train_counts.most_common(12)]
    ids = [classes.index(c) for c in common12]
    sub = cm[np.ix_(ids, ids)]
    plt.figure(figsize=(9.5, 7.6))
    plt.imshow(sub, cmap="Greys")
    plt.xticks(range(12), common12, rotation=90)
    plt.yticks(range(12), common12)
    plt.xlabel("Prediksi model terbaik Minggu 12")
    plt.ylabel("Kategori acuan OSM")
    plt.title(f"Matriks kebingungan 12 kategori terbesar — {comp['selected_best']['id']}")
    plt.colorbar()
    finish(out_dir, "02-confusion-best")

    # Chart 3: Coverage vs Accuracy abstention curve on val.csv
    pts = [p for p in abst if p["accuracy_on_answered"] is not None]
    covs = [p["coverage"] * 100 for p in pts]
    c_accs = [p["accuracy_on_answered"] * 100 for p in pts]
    plt.figure(figsize=(7.0, 4.4))
    plt.plot(covs, c_accs, "-o", color="black", markersize=4)
    for p in pts:
        if p["threshold"] in (0.1, 0.3, 0.5, 0.7, 0.9):
            plt.annotate(
                f"t={p['threshold']:.1f}\n({p['accuracy_on_answered']:.1%})",
                (p["coverage"] * 100, p["accuracy_on_answered"] * 100),
                textcoords="offset points",
                xytext=(-14, -22),
                fontsize=7.5,
            )
    plt.xlabel("Cakupan prediksi yang dijawab (%)")
    plt.ylabel("Akurasi pada prediksi yang dijawab (%)")
    plt.title("Kurva penolakan (abstention): cakupan vs ketepatan pada validasi")
    plt.grid(linestyle=":", color="0.8")
    finish(out_dir, "03-abstention-curve")

    # Chart 4: Error reduction & refugee_housing over-prediction fix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.0))
    cats = ["Sama-sama\nbenar", "Diperbaiki\nW12", "Turun\ndi W12", "Sama-sama\nsalah"]
    vals = [diff["both_right"], diff["fixed_in_week12"], diff["regressed_in_week12"], diff["both_wrong"]]
    ax1.bar(cats, vals, color=["0.35", "0.15", "0.75", "0.55"])
    for i, v in enumerate(vals):
        ax1.text(i, v + 250, f"{v:,}", ha="center", fontsize=8)
    ax1.set_ylabel("Jumlah baris validasi")
    ax1.set_title("Perubahan prediksi W11 -> W12")
    ax1.set_ylim(0, max(vals) * 1.15)

    r_cats = ["Aktual\n(val)", "Prediksi\nW11", "Prediksi\nW12"]
    r_vals = [29, diff["w11_refugee_housing_preds"], diff["w12_refugee_housing_preds"]]
    ax2.bar(r_cats, r_vals, color=["0.2", "0.7", "0.35"])
    for i, v in enumerate(r_vals):
        ax2.text(i, v + max(r_vals) * 0.03, f"{v:,}", ha="center", fontsize=8.5)
    ax2.set_ylabel("Jumlah baris")
    ax2.set_title("Over-prediksi amenity=refugee_housing")
    ax2.set_ylim(0, max(r_vals) * 1.18)
    finish(out_dir, "04-error-reduction")

    print("Charts saved to:", out_dir)


if __name__ == "__main__":
    main()
