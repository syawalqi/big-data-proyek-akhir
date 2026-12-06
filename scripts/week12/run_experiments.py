#!/usr/bin/env python3
"""Week-12 capped model improvement & multi-algorithm comparison runner.

Strictly name-only features, train.csv -> val.csv only.
Never reads test.csv rows (hash-verified only). Never imports legacy scripts.
"""
import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_HASHES = {
    "train": "4eafe36375df60654bc14128b805e44de882dc45174074047978160683904a6a",
    "val": "3b4faae7bf22114da9db725cf7efbd1371894c0f5e18ed4d8c81601d32977fa3",
    "test": "5811c12809f4ec204deec0a2060d2d0bd94f5ded39016e119eb0c4f0043df7f9",
}
WEEK11_RUN_ID = "run-20261117-010632"
MIN_START_RAM_BYTES = int(2.5 * 1024**3)
SAFETY_LOW_RAM_BYTES = 1024**3
SAFETY_TEMP_C = 85.0


def hashfile(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def available_ram_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def load_csv(path: Path) -> list[dict]:
    expected_fields = ["name", "label", "key", "value", "osm_type", "osm_id", "lat", "lon"]
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_fields:
            raise ValueError(f"Unexpected CSV schema: {reader.fieldnames}")
        rows = list(reader)
    seen = set()
    for r in rows:
        if set(r) != set(expected_fields) or any(v is None for v in r.values()):
            raise ValueError("Malformed row in CSV")
        key = (r["osm_type"], int(r["osm_id"]))
        if key in seen or not r["name"].strip() or r["label"] != f"{r['key']}={r['value']}":
            raise ValueError(f"Invalid or duplicate row: {key}")
        seen.add(key)
    return rows


def sqrt_class_weights(labels: list[str]) -> dict[str, float]:
    """Compute sqrt-dampened class weights normalized so mean sample weight = 1.0."""
    counts = Counter(labels)
    total = len(labels)
    raw = {c: (total / n) ** 0.5 for c, n in counts.items()}
    mean_sample_weight = sum(raw[c] * n for c, n in counts.items()) / total
    return {c: float(w / mean_sample_weight) for c, w in raw.items()}


def build_vectorizer(kind: str):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    if kind == "word20k":
        return TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
            dtype=np.float32,
        )
    if kind == "word50k_char50k":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=50000,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=3,
                        max_features=50000,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown feature kind: {kind}")


def compute_abstention_curve(
    y_true: list[str], y_pred: list[str], confidences: list[float], thresholds=None
) -> list[dict]:
    if thresholds is None:
        thresholds = [round(0.05 * k, 2) for k in range(1, 20)]
    total = len(y_true)
    curve = []
    for t in thresholds:
        idx = [i for i, c in enumerate(confidences) if c >= t]
        answered = len(idx)
        coverage = answered / total if total else 0.0
        acc = (
            sum(1 for i in idx if y_pred[i] == y_true[i]) / answered
            if answered
            else None
        )
        curve.append(
            {
                "threshold": t,
                "answered": answered,
                "abstained": total - answered,
                "coverage": coverage,
                "accuracy_on_answered": acc,
            }
        )
    return curve


def verify_cgroup() -> Path:
    cg_rel = Path("/proc/self/cgroup").read_text(encoding="utf-8").strip().split("::")[-1].lstrip("/")
    cg = Path("/sys/fs/cgroup") / cg_rel
    cpu_max = (cg / "cpu.max").read_text(encoding="utf-8").strip()
    mem_max = (cg / "memory.max").read_text(encoding="utf-8").strip()
    swap_max = (cg / "memory.swap.max").read_text(encoding="utf-8").strip()
    cpu_parts = cpu_max.split()
    cpu_ok = (
        len(cpu_parts) == 2
        and cpu_parts[0] != "max"
        and int(cpu_parts[0]) <= int(cpu_parts[1])
    )
    if not cpu_ok or mem_max != str(3 * 1024**3) or swap_max != "0":
        raise RuntimeError(
            f"Required cgroup limits missing (cpu={cpu_max!r}, mem={mem_max!r}, swap={swap_max!r})"
        )
    return cg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.run_id):
        raise ValueError("Invalid run ID")

    run_dir = ROOT / "runs/week12" / args.run_id
    model_dir = ROOT / "models/week12" / args.run_id
    if run_dir.exists():
        raise ValueError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    cg = verify_cgroup()

    state_path = run_dir / "state.json"
    state = {"run_id": args.run_id, "status": "starting", "experiments": {}}

    def save_state():
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    stopped = threading.Event()
    peak_mem_box = [0]
    peak_temp_box = [0.0]

    def watch():
        low = 0
        hot = 0
        with (run_dir / "resources.jsonl").open("a", encoding="utf-8") as f:
            while not stopped.wait(2.0):
                temps = []
                for hw in Path("/sys/class/hwmon").glob("hwmon*"):
                    try:
                        if (hw / "name").read_text(encoding="utf-8").strip() not in ("k10temp", "coretemp"):
                            continue
                        for tfile in hw.glob("temp*_input"):
                            temps.append(int(tfile.read_text(encoding="utf-8")) / 1000.0)
                    except OSError:
                        pass
                ram = available_ram_bytes()
                task_bytes = int((cg / "memory.current").read_text(encoding="utf-8"))
                temp = max(temps, default=0.0)
                if task_bytes > peak_mem_box[0]:
                    peak_mem_box[0] = task_bytes
                if temp > peak_temp_box[0]:
                    peak_temp_box[0] = temp
                low = low + 1 if ram < SAFETY_LOW_RAM_BYTES else 0
                hot = hot + 1 if temp >= SAFETY_TEMP_C else 0
                f.write(
                    json.dumps(
                        {
                            "time": time.time(),
                            "available_bytes": ram,
                            "task_bytes": task_bytes,
                            "temperature_c": temp,
                        }
                    )
                    + "\n"
                )
                f.flush()
                if low >= 3 or hot >= 3:
                    state["safety_stop"] = "memory_pressure" if low >= 3 else "temperature"
                    save_state()
                    os.kill(os.getpid(), signal.SIGTERM)
                    return

    def handle_sigterm(*_):
        raise KeyboardInterrupt("Worker received SIGTERM")

    signal.signal(signal.SIGTERM, handle_sigterm)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()

    lock_file = (ROOT / "runs/week12/worker.lock").open("w", encoding="utf-8")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started_all = time.time()

    try:
        avail = available_ram_bytes()
        if avail < MIN_START_RAM_BYTES:
            raise RuntimeError(
                f"Available RAM {avail / 1024**3:.2f} GiB < {MIN_START_RAM_BYTES / 1024**3:.2f} GiB gate"
            )

        import joblib
        import numpy as np
        import scipy
        import sklearn
        import threadpoolctl
        from importlib.metadata import version
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression, SGDClassifier
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        from sklearn.naive_bayes import ComplementNB
        from sklearn.pipeline import Pipeline
        from sklearn.svm import LinearSVC

        env = {
            pkg: version(pkg)
            for pkg in ("numpy", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl")
        }
        env["python"] = sys.version
        env["threads"] = threadpoolctl.threadpool_info()
        (run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

        hashes = {s: hashfile(ROOT / "training" / f"{s}.csv") for s in EXPECTED_HASHES}
        if hashes != EXPECTED_HASHES:
            raise ValueError(f"Frozen CSV hash mismatch: {hashes}")

        src_path = Path(__file__)
        (run_dir / "source.py").write_bytes(src_path.read_bytes())
        state.update(
            source_sha256=hashfile(src_path),
            input_hashes=hashes,
            command=sys.argv,
            status="running",
            start_available_ram_gib=round(avail / 1024**3, 3),
        )
        save_state()

        train = load_csv(ROOT / "training/train.csv")
        val = load_csv(ROOT / "training/val.csv")
        classes = sorted({r["label"] for r in train})
        assert len(train) == 247710 and len(val) == 30971 and len(classes) == 123
        assert sorted({r["label"] for r in val}) == classes
        assert not ({(r["osm_type"], r["osm_id"]) for r in train} & {(r["osm_type"], r["osm_id"]) for r in val})

        X_train_text = [r["name"] for r in train]
        y_train = [r["label"] for r in train]
        X_val_text = [r["name"] for r in val]
        y_val = [r["label"] for r in val]
        sqrt_w = sqrt_class_weights(y_train)
        print(f"Loaded train={len(train)} val={len(val)} classes={len(classes)}", flush=True)

        experiment_groups = [
            (
                "word20k",
                [
                    (
                        "A1_word20k_logreg_unweighted",
                        "Stage A",
                        "Word (1,2) 20k + LogReg unweighted (C=1.0)",
                        lambda: LogisticRegression(
                            solver="saga",
                            l1_ratio=0.0,
                            C=1.0,
                            class_weight=None,
                            tol=1e-3,
                            max_iter=150,
                            random_state=42,
                        ),
                    ),
                    (
                        "A2_word20k_logreg_sqrt",
                        "Stage A",
                        "Word (1,2) 20k + SGD log-loss sqrt-weights (alpha=1e-5)",
                        lambda: SGDClassifier(
                            loss="log_loss",
                            alpha=1e-5,
                            class_weight=sqrt_w,
                            tol=1e-3,
                            max_iter=100,
                            random_state=42,
                        ),
                    ),
                ],
            ),
            (
                "word50k_char50k",
                [
                    (
                        "B1_word50k_char50k_logreg_unweighted",
                        "Stage B",
                        "Word 50k + Char_wb(3-5) 50k + LogReg unweighted (C=2.0)",
                        lambda: LogisticRegression(
                            solver="saga",
                            l1_ratio=0.0,
                            C=2.0,
                            class_weight=None,
                            tol=1e-3,
                            max_iter=150,
                            random_state=42,
                        ),
                    ),
                    (
                        "B2_word50k_char50k_logreg_sqrt",
                        "Stage B",
                        "Word 50k + Char_wb(3-5) 50k + SGD log-loss sqrt-weights (alpha=1e-5)",
                        lambda: SGDClassifier(
                            loss="log_loss",
                            alpha=1e-5,
                            class_weight=sqrt_w,
                            tol=1e-3,
                            max_iter=100,
                            random_state=42,
                        ),
                    ),
                    (
                        "C1_word50k_char50k_linearsvc_unweighted",
                        "Stage C",
                        "Word 50k + Char_wb(3-5) 50k + LinearSVC(C=0.5) calibrated",
                        lambda: CalibratedClassifierCV(
                            estimator=LinearSVC(
                                C=0.5, class_weight=None, dual="auto", max_iter=2000, random_state=42
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                    (
                        "C2_word50k_char50k_linearsvc_sqrt",
                        "Stage C",
                        "Word 50k + Char_wb(3-5) 50k + LinearSVC(C=0.5) sqrt calibrated",
                        lambda: CalibratedClassifierCV(
                            estimator=LinearSVC(
                                C=0.5, class_weight=sqrt_w, dual="auto", max_iter=2000, random_state=42
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                    (
                        "C3_word50k_char50k_complement_nb",
                        "Stage C",
                        "Word 50k + Char_wb(3-5) 50k + ComplementNB(alpha=0.3)",
                        lambda: ComplementNB(alpha=0.3),
                    ),
                ],
            ),
        ]

        results = []
        best_record = None
        best_bundle = None  # (exp_id, vectorizer, clf, preds, confs)

        for feat_kind, specs in experiment_groups:
            t_vec = time.time()
            vec = build_vectorizer(feat_kind)
            X_tr = vec.fit_transform(X_train_text)
            X_va = vec.transform(X_val_text)
            vec_seconds = time.time() - t_vec
            zero_val = int((X_va.getnnz(axis=1) == 0).sum())
            n_features = int(X_tr.shape[1])
            print(
                f"Vectorized [{feat_kind}] features={n_features} zero_val={zero_val} in {vec_seconds:.1f}s",
                flush=True,
            )

            for exp_id, stage, desc, make_clf in specs:
                print(f"--- Running {exp_id}: {desc} ---", flush=True)
                clf = make_clf()
                t0 = time.time()
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    clf.fit(X_tr, y_train)
                fit_s = time.time() - t0
                warn_msgs = [str(x.message) for x in w]
                converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)

                t1 = time.time()
                preds = []
                confs = []
                for i in range(0, X_va.shape[0], 512):
                    prob = clf.predict_proba(X_va[i : i + 512])
                    idx = prob.argmax(axis=1)
                    preds.extend(clf.classes_[idx].tolist())
                    confs.extend(prob.max(axis=1).tolist())
                pred_s = time.time() - t1

                acc = float(accuracy_score(y_val, preds))
                macro_f1 = float(f1_score(y_val, preds, labels=classes, average="macro", zero_division=0))
                weighted_f1 = float(
                    f1_score(y_val, preds, labels=classes, average="weighted", zero_division=0)
                )
                refugee_preds = sum(1 for p in preds if p == "amenity=refugee_housing")

                rec = {
                    "id": exp_id,
                    "stage": stage,
                    "description": desc,
                    "features": feat_kind,
                    "n_features": n_features,
                    "zero_feature_val_rows": zero_val,
                    "vectorize_seconds": round(vec_seconds, 2),
                    "fit_seconds": round(fit_s, 2),
                    "predict_seconds": round(pred_s, 2),
                    "accuracy": acc,
                    "macro_f1": macro_f1,
                    "weighted_f1": weighted_f1,
                    "converged": converged,
                    "warnings": warn_msgs,
                    "refugee_housing_preds": refugee_preds,
                }
                results.append(rec)
                state["experiments"][exp_id] = rec
                save_state()
                print(
                    f"DONE {exp_id}: acc={acc:.4f} macro_f1={macro_f1:.4f} "
                    f"fit={fit_s:.1f}s converged={converged} refugee_preds={refugee_preds}",
                    flush=True,
                )

                # Primary selection metric: Macro-F1 (Proposal 3.4 & CODEX_BRIEF) among models beating W11 acc (0.6653)
                if best_record is None or (
                    acc > 0.6653 and macro_f1 > best_record["macro_f1"]
                ):
                    best_record = rec
                    best_bundle = (exp_id, vec, clf, preds, confs)
                else:
                    del clf
                time.sleep(5)

            del X_tr, X_va
            gc.collect()

        # Persist best model pipeline and verify reload equality
        best_id, best_vec, best_clf, best_preds, best_confs = best_bundle
        best_pipeline = Pipeline([("features", best_vec), ("clf", best_clf)])
        model_path = model_dir / "model.joblib"
        joblib.dump(best_pipeline, model_path)
        reloaded = joblib.load(model_path)
        assert np.array_equal(
            best_pipeline.predict(X_val_text[:256]), reloaded.predict(X_val_text[:256])
        ), "Reloaded model predictions diverged!"
        del reloaded
        model_sha = hashfile(model_path)

        # Save persisted validation predictions & independently recompute metrics
        pred_csv = run_dir / "validation_predictions.csv"
        with pred_csv.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["osm_type", "osm_id", "name", "reference", "prediction", "confidence"])
            for r, p, c in zip(val, best_preds, best_confs):
                wr.writerow([r["osm_type"], r["osm_id"], r["name"], r["label"], p, f"{c:.6f}"])

        with pred_csv.open(newline="", encoding="utf-8") as f:
            saved_rows = list(csv.DictReader(f))
        recheck_acc = float(
            accuracy_score([r["reference"] for r in saved_rows], [r["prediction"] for r in saved_rows])
        )
        recheck_f1 = float(
            f1_score(
                [r["reference"] for r in saved_rows],
                [r["prediction"] for r in saved_rows],
                labels=classes,
                average="macro",
                zero_division=0,
            )
        )
        assert abs(recheck_acc - best_record["accuracy"]) < 1e-12
        assert abs(recheck_f1 - best_record["macro_f1"]) < 1e-12

        # Detailed per-class metrics, confusion matrix, abstention curve, and Week-11 error diff
        report = classification_report(y_val, best_preds, labels=classes, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_val, best_preds, labels=classes)
        np.save(run_dir / "confusion.npy", cm)

        abstention = compute_abstention_curve(y_val, best_preds, best_confs)
        (run_dir / "abstention_curve.json").write_text(json.dumps(abstention, indent=2), encoding="utf-8")

        # Compare against Week 11 validation_predictions.csv
        w11_pred_path = ROOT / "runs/week11" / WEEK11_RUN_ID / "validation_predictions.csv"
        with w11_pred_path.open(newline="", encoding="utf-8") as f:
            w11_rows = list(csv.DictReader(f))
        assert len(w11_rows) == len(saved_rows)

        fixed_count = 0
        regressed_count = 0
        both_wrong = 0
        both_right = 0
        rule_right_w11_wrong_fixed = 0
        rule_right_w11_wrong_total = 0
        w11_conf = Counter()
        w12_conf = Counter()
        for w11, w12 in zip(w11_rows, saved_rows):
            assert w11["osm_type"] == w12["osm_type"] and w11["osm_id"] == w12["osm_id"]
            ok11 = w11["reference"] == w11["prediction"]
            ok12 = w12["reference"] == w12["prediction"]
            if not ok11:
                w11_conf[(w11["reference"], w11["prediction"])] += 1
            if not ok12:
                w12_conf[(w12["reference"], w12["prediction"])] += 1
            if not ok11 and ok12:
                fixed_count += 1
            elif ok11 and not ok12:
                regressed_count += 1
            elif ok11 and ok12:
                both_right += 1
            else:
                both_wrong += 1
            if w11["rule_prediction"] == w11["reference"] and not ok11:
                rule_right_w11_wrong_total += 1
                if ok12:
                    rule_right_w11_wrong_fixed += 1

        error_diff = {
            "week11_run": WEEK11_RUN_ID,
            "week12_best": best_id,
            "both_right": both_right,
            "fixed_in_week12": fixed_count,
            "regressed_in_week12": regressed_count,
            "both_wrong": both_wrong,
            "net_correct_gain": fixed_count - regressed_count,
            "rule_right_w11_wrong_total": rule_right_w11_wrong_total,
            "rule_right_w11_wrong_fixed": rule_right_w11_wrong_fixed,
            "w11_refugee_housing_preds": sum(
                1 for r in w11_rows if r["prediction"] == "amenity=refugee_housing"
            ),
            "w12_refugee_housing_preds": sum(
                1 for r in saved_rows if r["prediction"] == "amenity=refugee_housing"
            ),
            "top10_remaining_confused_pairs": [
                {"reference": a, "prediction": b, "count": c}
                for (a, b), c in w12_conf.most_common(10)
            ],
        }
        (run_dir / "error_diff.json").write_text(json.dumps(error_diff, indent=2), encoding="utf-8")

        best_metrics = {
            "best_id": best_id,
            "accuracy": best_record["accuracy"],
            "macro_f1": best_record["macro_f1"],
            "weighted_f1": best_record["weighted_f1"],
            "converged": best_record["converged"],
            "worst10": sorted(classes, key=lambda c: (report[c]["f1-score"], c))[:10],
            "per_class": {c: report[c] for c in classes},
        }
        (run_dir / "best_metrics.json").write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")

        w11_metrics = json.loads((ROOT / "runs/week11" / WEEK11_RUN_ID / "metrics.json").read_text(encoding="utf-8"))
        comparison = {
            "run_id": args.run_id,
            "baselines": {
                "keyword_rules": w11_metrics["rules"],
                "week11_logreg_balanced": {
                    **w11_metrics["model"],
                    "converged": w11_metrics["converged"],
                },
            },
            "experiments": results,
            "selected_best": best_record,
            "model_sha256": model_sha,
            "peak_task_ram_gib": round(peak_mem_box[0] / 1024**3, 3),
            "peak_temp_c": round(peak_temp_box[0], 1),
        }
        (run_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "best_experiment": best_record,
                    "classes": classes,
                    "input_hashes": hashes,
                    "model_sha256": model_sha,
                    "environment": env,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Final frozen hash re-verification
        assert {s: hashfile(ROOT / "training" / f"{s}.csv") for s in EXPECTED_HASHES} == hashes

        state.update(
            status="completed",
            best_id=best_id,
            model_sha256=model_sha,
            elapsed_seconds=round(time.time() - started_all, 2),
            peak_task_ram_gib=round(peak_mem_box[0] / 1024**3, 3),
            peak_temp_c=round(peak_temp_box[0], 1),
        )
        save_state()
        print("COMPLETED:", json.dumps(best_record, indent=2), flush=True)

    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        save_state()
        raise
    finally:
        stopped.set()
        watcher.join(5)


if __name__ == "__main__":
    main()
