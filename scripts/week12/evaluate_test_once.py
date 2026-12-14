#!/usr/bin/env python3
"""One-time final evaluation on the frozen test.csv split (zero training/tuning).

Evaluates three frozen artifacts on training/test.csv:
1. Train-derived Keyword Rules (Week 11 rules.json)
2. Week 11 Baseline (models/week11/run-20261117-010632/model.joblib)
3. Week 12 Final Model B2 (models/week12/run-20261129-201000/model.joblib)

Refuses to run if test_metrics.json already exists.
"""
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
W11_RUN = "run-20261117-010632"
W12_RUN = "run-20261129-201000"
EXPECTED_HASHES = {
    "train": "4eafe36375df60654bc14128b805e44de882dc45174074047978160683904a6a",
    "val": "3b4faae7bf22114da9db725cf7efbd1371894c0f5e18ed4d8c81601d32977fa3",
    "test": "5811c12809f4ec204deec0a2060d2d0bd94f5ded39016e119eb0c4f0043df7f9",
}
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def hashfile(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> list[dict]:
    fields = ["name", "label", "key", "value", "osm_type", "osm_id", "lat", "lon"]
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected schema: {reader.fieldnames}")
        rows = list(reader)
    seen = set()
    for r in rows:
        key = (r["osm_type"], int(r["osm_id"]))
        if key in seen or not r["name"].strip() or r["label"] != f"{r['key']}={r['value']}":
            raise ValueError(f"Invalid/duplicate row: {key}")
        seen.add(key)
    return rows


def rule_predict(name: str, cues: dict, fallback: str) -> tuple[str, bool]:
    matches = set(TOKEN.findall(name.lower())) & cues.keys()
    if not matches:
        return fallback, False
    best = min(matches, key=lambda w: (-cues[w][1], -cues[w][2], w))
    return cues[best][0], True


def batched_predict(model, texts: list[str], batch_size: int = 512):
    preds, confs = [], []
    for i in range(0, len(texts), batch_size):
        prob = model.predict_proba(texts[i : i + batch_size])
        idx = prob.argmax(axis=1)
        preds.extend(model.classes_[idx].tolist())
        confs.extend(prob.max(axis=1).tolist())
    return preds, confs


def abstention_curve(y_true, y_pred, confs):
    total = len(y_true)
    out = []
    for k in range(1, 20):
        t = round(0.05 * k, 2)
        idx = [i for i, c in enumerate(confs) if c >= t]
        answered = len(idx)
        out.append(
            {
                "threshold": t,
                "answered": answered,
                "abstained": total - answered,
                "coverage": answered / total,
                "accuracy_on_answered": (
                    sum(1 for i in idx if y_pred[i] == y_true[i]) / answered if answered else None
                ),
            }
        )
    return out


def main():
    out_dir = ROOT / "runs/week12" / W12_RUN
    metrics_path = out_dir / "test_metrics.json"
    if metrics_path.exists():
        raise FileExistsError(f"Final test evaluation already exists: {metrics_path}")

    t0 = time.time()
    hashes = {s: hashfile(ROOT / "training" / f"{s}.csv") for s in EXPECTED_HASHES}
    if hashes != EXPECTED_HASHES:
        raise ValueError(f"Frozen CSV hash mismatch: {hashes}")

    w11_state = json.loads((ROOT / "runs/week11" / W11_RUN / "state.json").read_text(encoding="utf-8"))
    w12_state = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    w11_model_path = ROOT / "models/week11" / W11_RUN / "model.joblib"
    w12_model_path = ROOT / "models/week12" / W12_RUN / "model.joblib"
    assert hashfile(w11_model_path) == w11_state["model_sha256"], "W11 model checksum mismatch"
    assert hashfile(w12_model_path) == w12_state["model_sha256"], "W12 model checksum mismatch"

    test = load_csv(ROOT / "training/test.csv")
    train_keys = {
        (r["osm_type"], int(r["osm_id"]))
        for r in csv.DictReader((ROOT / "training/train.csv").open(newline="", encoding="utf-8"))
    }
    val_keys = {
        (r["osm_type"], int(r["osm_id"]))
        for r in csv.DictReader((ROOT / "training/val.csv").open(newline="", encoding="utf-8"))
    }
    test_keys = {(r["osm_type"], int(r["osm_id"])) for r in test}
    classes = sorted({r["label"] for r in test})
    assert len(test) == 30971 and len(classes) == 123
    assert not (test_keys & train_keys) and not (test_keys & val_keys)

    texts = [r["name"] for r in test]
    y_test = [r["label"] for r in test]

    # 1. Keyword rules
    rules_data = json.loads((ROOT / "runs/week11" / W11_RUN / "rules.json").read_text(encoding="utf-8"))
    rule_pairs = [rule_predict(x, rules_data["cues"], rules_data["majority_fallback"]) for x in texts]
    rule_preds = [p[0] for p in rule_pairs]
    rule_cov = sum(1 for p in rule_pairs if p[1]) / len(test)

    # 2. Week 11 baseline model
    w11_model = joblib.load(w11_model_path)
    t_w11 = time.time()
    w11_preds, _ = batched_predict(w11_model, texts)
    w11_pred_s = time.time() - t_w11
    del w11_model

    # 3. Week 12 final model (B2)
    w12_model = joblib.load(w12_model_path)
    t_w12 = time.time()
    w12_preds, w12_confs = batched_predict(w12_model, texts)
    w12_pred_s = time.time() - t_w12
    del w12_model

    def summarize(preds):
        return {
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, labels=classes, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_test, preds, labels=classes, average="weighted", zero_division=0)),
            "rows": len(y_test),
            "refugee_housing_preds": sum(1 for p in preds if p == "amenity=refugee_housing"),
        }

    res_rules = {**summarize(rule_preds), "coverage": rule_cov}
    res_w11 = {**summarize(w11_preds), "predict_seconds": round(w11_pred_s, 2)}
    res_w12 = {**summarize(w12_preds), "predict_seconds": round(w12_pred_s, 2)}

    # Persist B2 test predictions and independently recompute metrics
    pred_csv = out_dir / "test_predictions.csv"
    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["osm_type", "osm_id", "name", "reference", "prediction", "confidence"])
        for r, p, c in zip(test, w12_preds, w12_confs):
            wr.writerow([r["osm_type"], r["osm_id"], r["name"], r["label"], p, f"{c:.6f}"])

    with pred_csv.open(newline="", encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    assert abs(accuracy_score([r["reference"] for r in saved], [r["prediction"] for r in saved]) - res_w12["accuracy"]) < 1e-12
    assert abs(f1_score([r["reference"] for r in saved], [r["prediction"] for r in saved], labels=classes, average="macro", zero_division=0) - res_w12["macro_f1"]) < 1e-12

    cm = confusion_matrix(y_test, w12_preds, labels=classes)
    np.save(out_dir / "test_confusion.npy", cm)
    report = classification_report(y_test, w12_preds, labels=classes, output_dict=True, zero_division=0)
    abst = abstention_curve(y_test, w12_preds, w12_confs)

    w12_comp = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    val_best = w12_comp["selected_best"]

    payload = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": "test",
        "rows": len(test),
        "classes": len(classes),
        "input_hashes": hashes,
        "model_hashes": {
            "week11": w11_state["model_sha256"],
            "week12_b2": w12_state["model_sha256"],
        },
        "keyword_rules": res_rules,
        "week11_logreg_balanced": res_w11,
        "week12_b2_final": res_w12,
        "val_vs_test_gap_b2": {
            "val_accuracy": val_best["accuracy"],
            "test_accuracy": res_w12["accuracy"],
            "accuracy_diff": res_w12["accuracy"] - val_best["accuracy"],
            "val_macro_f1": val_best["macro_f1"],
            "test_macro_f1": res_w12["macro_f1"],
            "macro_f1_diff": res_w12["macro_f1"] - val_best["macro_f1"],
        },
        "abstention_curve_test": abst,
        "worst10": sorted(classes, key=lambda c: (report[c]["f1-score"], c))[:10],
        "per_class": {c: report[c] for c in classes},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Final hash integrity check
    assert {s: hashfile(ROOT / "training" / f"{s}.csv") for s in EXPECTED_HASHES} == hashes

    print(
        json.dumps(
            {
                "keyword_rules": res_rules,
                "week11_logreg_balanced": res_w11,
                "week12_b2_final": res_w12,
                "val_vs_test_gap_b2": payload["val_vs_test_gap_b2"],
                "abstention_t40": next(x for x in abst if x["threshold"] == 0.4),
                "abstention_t50": next(x for x in abst if x["threshold"] == 0.5),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
