# BASELINE SPEC — sklearn TF-IDF + logistic regression pilot (v1, 2026-09-26)

Implement this spec EXACTLY as `scripts/baseline_sklearn.py` (repo root for this
task = `/home/galih/Projects/SEM 7/Big Data/data/`). Dependencies allowed:
scikit-learn, scipy, numpy (install via pip if missing) + standard library.
Deterministic: every random knob fixed to 42.

## Inputs (FROZEN — never modify)
- `training/train.csv` — 247,710 rows, columns: name,label,key,value,osm_type,osm_id,lat,lon
- `training/val.csv` — 30,971 rows, same columns
- DO NOT touch `training/test.csv`. Test stays frozen for final reporting.
  This pilot trains on train, evaluates on val ONLY.

## Model (exact)
- Features: `TfidfVectorizer` on the `name` column only —
  analyzer="word", ngram_range=(1,2), lowercase=True, min_df=2,
  max_features=100000, sublinear_tf=True.
- Classifier: `LogisticRegression(multi_class="multinomial", solver="lbfgs",
  C=1.0, class_weight="balanced", max_iter=200, random_state=42)`.
- Pipeline: `make_pipeline(vectorizer, classifier)`. No other preprocessing.
  No hyperparameter search in this pilot (single config, honest floor).

## Outputs
1. `training/baseline_report.txt` — human-readable, must contain:
   - sklearn/scipy/numpy versions, train/val sizes, wall-clock train + predict time
   - val accuracy, macro-F1, macro-precision, macro-recall (4 decimals)
   - 15 lowest-F1 classes with support counts
   - 15 most-confused predicted/gold pairs (off-diagonal confusion counts)
   - top-10 TF-IDF feature names by idf_ spread is NOT needed; instead list
     top-5 positive-coefficient tokens for each of the 5 largest classes
2. `training/baseline_metrics.json` — machine-readable: versions, sizes,
   times, accuracy, macro_f1, macro_precision, macro_recall, n_classes.
3. Stdout progress lines: `[1/4] loaded ...`, `[2/4] vectorized ...`,
   `[3/4] trained ...`, `[4/4] val acc=... macroF1=...`.

## Rules
- Sparse matrices end-to-end; never densify.
- No writes outside `training/baseline_report.txt` and
  `training/baseline_metrics.json` (plus the script itself).
- Exit non-zero with a clear message if input hashes differ from:
  train=4eafe36375df60654bc14128b805e44de882dc45174074047978160683904a6a
  val=3b4faae7bf22114da9db725cf7efbd1371894c0f5e18ed4d8c81601d32977fa3
  (sha256 of the files; abort rather than train on wrong data).
