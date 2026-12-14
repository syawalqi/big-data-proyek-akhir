# CLEANING SPEC — POI training table (v1, 2026-09-26)

Implement this spec EXACTLY as `scripts/clean_poi.py`. Standard library only. Deterministic.

## Goal
Turn `data/poi_full.csv` (468,994 raw POI rows extracted from the OSM Indonesia extract)
into the frozen modeling table: `data/training/train.csv`, `val.csv`, `test.csv`
plus `data/training/cleaning_report.txt`.

## Input
- File: `data/poi_full.csv` (relative to project root `/home/galih/Projects/SEM 7/Big Data`)
- Columns: `osm_type,osm_id,name,key,value,lat,lon` (osm_id integer, lat/lon float, rest text)
- 468,994 data rows. Do NOT modify any input file.

## Pipeline — apply in this exact order

### Step 1 — Load and normalize
- Read with the `csv` module, utf-8.
- `name_clean` = collapse all whitespace runs to a single space, then strip. Keep original casing.
- A row is "nameless" if `name_clean` is empty. Parse lat/lon as float.

### Step 2 — Named vs nameless
- Nameless rows are excluded from everything downstream. Count them for the report.

### Step 3 — Dedup (named rows only)
- Duplicate key per row: `(name_clean.lower(), key, value)`.
- Two rows are duplicates iff same duplicate key AND distance ≤ 75.0 meters.
- Distance: equirectangular approximation — `dlat = (lat1-lat2)*111320`;
  `dlon = (lon1-lon2)*111320*cos(radians((lat1+lat2)/2))`; `dist = hypot(dlat, dlon)`.
- Implementation: bucket rows by `(dupkey, floor(lat/0.002), floor(lon/0.002))`
  (use `math.floor`, important for negative coordinates).
  Compare pairs within the same cell and against neighbor cells at offsets
  `(1,0), (0,1), (1,1), (-1,1)` only (75 m < 0.002° ≈ 222 m, so this covers all pairs
  without double counting).
- Union-find (disjoint set) over all candidate pairs to form clusters.
- Per cluster keep exactly ONE survivor: if the cluster contains any node, keep the node
  with the lowest osm_id; otherwise keep the way with the lowest osm_id. Drop the rest.
- Record: candidate pairs, clusters, rows removed.

### Step 4 — Label counts and filtering
- After dedup, count rows per `(key, value)`.
- Keep only classes with **≥ 200 rows**. All other rows are excluded; count them.
- Output label format: `key=value` (e.g. `amenity=restaurant`).

### Step 5 — Splits (stratified 80/10/10)
- For each label: take its rows sorted ascending by `(osm_id, osm_type)`,
  then `random.Random(42).shuffle(rows)`.
- `n_val = max(1, round(0.10 * n))`, `n_test = max(1, round(0.10 * n))`,
  train = the rest. (All classes have ≥200 rows, so sizes are safe.)
- No other randomness anywhere. Same input → byte-identical outputs.

### Step 6 — Outputs
- `data/training/train.csv`, `data/training/val.csv`, `data/training/test.csv`
  (create the directory). Columns, in this order:
  `name,label,key,value,osm_type,osm_id,lat,lon`
  where `name` = cleaned name, `lat`/`lon` written with 7 decimal places.
- `data/training/cleaning_report.txt` containing:
  - input rows; nameless rows; named rows
  - dedup: candidate pairs, clusters, rows removed
  - class filter: classes before, classes kept, rows dropped by filter
  - final rows; final class count
  - per-class counts sorted descending
  - per split: row count; and sha256 hex of each of the three CSVs
- Print a short summary to stdout at the end (same key numbers as the report).

## Constraints
- Python 3.10+, standard library ONLY (no pandas, numpy, or other third-party imports).
- Deterministic and idempotent: re-running overwrites outputs with identical bytes.
- Runs in under 5 minutes on a 7 GB RAM laptop; no need for parallelism.
- Exit with a non-zero code on any error; print traceback.
- When done, run the script once yourself (from the project root:
  `python3 scripts/clean_poi.py`) and report the final numbers.
