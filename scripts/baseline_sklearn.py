#!/usr/bin/env python3
"""
Baseline pilot: sklearn TF-IDF + logistic regression.
Implements BASELINE_SPEC.md exactly.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = REPO_ROOT / "training" / "train.csv"
VAL_CSV = REPO_ROOT / "training" / "val.csv"
REPORT_TXT = REPO_ROOT / "training" / "baseline_report.txt"
METRICS_JSON = REPO_ROOT / "training" / "baseline_metrics.json"

EXPECTED_TRAIN_HASH = "4eafe36375df60654bc14128b805e44de882dc45174074047978160683904a6a"
EXPECTED_VAL_HASH = "3b4faae7bf22114da9db725cf7efbd1371894c0f5e18ed4d8c81601d32977fa3"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path):
    """Load CSV manually to avoid pandas dependency."""
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        name_idx = header.index("name")
        label_idx = header.index("label")
        names = []
        labels = []
        for line in f:
            # Simple CSV parsing — split on comma
            # Handle quoted fields minimally
            parts = line.strip().split(",")
            if len(parts) >= max(name_idx, label_idx) + 1:
                names.append(parts[name_idx])
                labels.append(parts[label_idx])
    return names, labels


def main():
    # ── Hash verification ──
    train_hash = sha256_file(TRAIN_CSV)
    val_hash = sha256_file(VAL_CSV)
    if train_hash != EXPECTED_TRAIN_HASH:
        print(f"FATAL: train.csv hash mismatch. Expected {EXPECTED_TRAIN_HASH}, got {train_hash}", file=sys.stderr)
        sys.exit(1)
    if val_hash != EXPECTED_VAL_HASH:
        print(f"FATAL: val.csv hash mismatch. Expected {EXPECTED_VAL_HASH}, got {val_hash}", file=sys.stderr)
        sys.exit(1)

    # ── [1/4] Load data ──
    t0 = time.perf_counter()
    train_names, train_labels = load_csv(TRAIN_CSV)
    val_names, val_labels = load_csv(VAL_CSV)
    print(f"[1/4] loaded train={len(train_names)} val={len(val_names)}")

    # ── [2/4] Vectorize ──
    t1 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
        max_features=100000,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_names)
    X_val = vectorizer.transform(val_names)
    print(f"[2/4] vectorized features={X_train.shape[1]}")

    # ── [3/4] Train ──
    t2 = time.perf_counter()
    classifier = LogisticRegression(
        solver="newton-cg",
        C=1.0,
        class_weight="balanced",
        max_iter=200,
        random_state=42,
    )
    classifier.fit(X_train, train_labels)
    train_time = time.perf_counter() - t2
    print(f"[3/4] trained in {train_time:.2f}s")

    # ── [4/4] Evaluate ──
    t3 = time.perf_counter()
    y_pred = classifier.predict(X_val)
    predict_time = time.perf_counter() - t3

    val_labels_arr = np.array(val_labels)
    y_pred_arr = np.array(y_pred)

    acc = accuracy_score(val_labels_arr, y_pred_arr)
    macro_f1 = f1_score(val_labels_arr, y_pred_arr, average="macro", zero_division=0)
    macro_prec = precision_score(val_labels_arr, y_pred_arr, average="macro", zero_division=0)
    macro_rec = recall_score(val_labels_arr, y_pred_arr, average="macro", zero_division=0)

    print(f"[4/4] val acc={acc:.4f} macroF1={macro_f1:.4f}")

    # ── Compute per-class F1 and support ──
    classes = sorted(set(train_labels) | set(val_labels))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Per-class metrics
    per_class_f1 = {}
    per_class_support = {}
    for c in classes:
        tp = int(np.sum((val_labels_arr == c) & (y_pred_arr == c)))
        fp = int(np.sum((val_labels_arr != c) & (y_pred_arr == c)))
        fn = int(np.sum((val_labels_arr == c) & (y_pred_arr != c)))
        support = int(np.sum(val_labels_arr == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class_f1[c] = f1
        per_class_support[c] = support

    # 15 lowest-F1 classes
    lowest_f1 = sorted(per_class_f1.items(), key=lambda x: (x[1], -per_class_support[x[0]]))[:15]

    # ── Confusion matrix (off-diagonal) ──
    n_classes = len(classes)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for gold, pred in zip(val_labels_arr, y_pred_arr):
        confusion[class_to_idx[gold]][class_to_idx[pred]] += 1

    # 15 most-confused off-diagonal pairs
    off_diag = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and confusion[i][j] > 0:
                off_diag.append((classes[i], classes[j], int(confusion[i][j])))
    off_diag.sort(key=lambda x: -x[2])
    most_confused = off_diag[:15]

    # ── Top-5 positive-coefficient tokens for 5 largest classes ──
    class_counts = {}
    for l in train_labels:
        class_counts[l] = class_counts.get(l, 0) + 1
    largest_classes = sorted(class_counts.items(), key=lambda x: -x[1])[:5]
    largest_class_names = [c for c, _ in largest_classes]

    feature_names = vectorizer.get_feature_names_out()
    top_tokens = {}
    for c in largest_class_names:
        idx = list(classifier.classes_).index(c)
        coefs = classifier.coef_[idx]
        top5_idx = np.argsort(coefs)[-5:][::-1]
        top_tokens[c] = [(str(feature_names[i]), float(coefs[i])) for i in top5_idx]

    # ── Write report ──
    total_time = time.perf_counter() - t0
    report_lines = [
        "BASELINE REPORT — sklearn TF-IDF + Logistic Regression",
        "=" * 60,
        "",
        f"sklearn version:  {sklearn.__version__}",
        f"scipy version:    {scipy.__version__}",
        f"numpy version:    {np.__version__}",
        "",
        f"Train size: {len(train_names)}",
        f"Val size:   {len(val_names)}",
        f"Classes:    {n_classes}",
        f"Features:   {X_train.shape[1]}",
        "",
        f"Train time:   {train_time:.2f}s",
        f"Predict time: {predict_time:.2f}s",
        f"Total time:   {total_time:.2f}s",
        "",
        "VAL METRICS",
        "-" * 40,
        f"Accuracy:      {acc:.4f}",
        f"Macro-F1:      {macro_f1:.4f}",
        f"Macro-Prec:    {macro_prec:.4f}",
        f"Macro-Recall:  {macro_rec:.4f}",
        "",
        "15 LOWEST-F1 CLASSES",
        "-" * 40,
        f"{'Class':<30} {'F1':>8} {'Support':>8}",
    ]
    for c, f1 in lowest_f1:
        report_lines.append(f"{c:<30} {f1:>8.4f} {per_class_support[c]:>8d}")

    report_lines += [
        "",
        "15 MOST-CONFUSED PAIRS (gold -> predicted, count)",
        "-" * 40,
        f"{'Gold':<25} {'Predicted':<25} {'Count':>8}",
    ]
    for gold, pred, cnt in most_confused:
        report_lines.append(f"{gold:<25} {pred:<25} {cnt:>8d}")

    report_lines += [
        "",
        "TOP-5 POSITIVE-COEFFICIENT TOKENS (5 largest classes)",
        "-" * 40,
    ]
    for c in largest_class_names:
        report_lines.append(f"\nClass: {c}")
        for token, coef in top_tokens[c]:
            report_lines.append(f"  {token:<30} {coef:>10.4f}")

    REPORT_TXT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # ── Write JSON metrics ──
    metrics = {
        "sklearn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "train_size": len(train_names),
        "val_size": len(val_names),
        "n_classes": n_classes,
        "train_time_s": round(train_time, 4),
        "predict_time_s": round(predict_time, 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"\nReport written to {REPORT_TXT}")
    print(f"Metrics written to {METRICS_JSON}")


if __name__ == "__main__":
    main()
