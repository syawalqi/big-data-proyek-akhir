# Big Data Analysis — Indonesia OpenStreetMap POI Pipeline & ML Classifier

End-to-end Big Data pipeline, machine learning classification models, evaluation runs, and interactive web dashboard built on Indonesia OpenStreetMap Point-of-Interest (POI) data.

## Repository Layout

- `scripts/` — Data extraction, OSM POI cleaning, Spark/HDFS preprocessing, and baseline/evaluation scripts.
- `training/` — Preprocessed train/validation/test splits used for model training and evaluation.
- `models/` — Trained serialized model artifacts (`week11` and `week12` runs).
- `runs/` — Evaluation metrics, predictions, confusion matrices, calibration/abstention plots, and model comparisons.
- `dashboard/` — Interactive Leaflet web map & local POI search/classification dashboard (`dashboard/server.py`).

## Quick Start

- Run the interactive dashboard: see `dashboard/README.md`.
- Raw OpenStreetMap `.pbf` dumps (`indonesia-latest.osm.pbf`), full raw CSV exports (`poi_*.csv`), and local Python virtual environments (`.venv-spark/`, `.venv-ml/`) are excluded via `.gitignore`.
