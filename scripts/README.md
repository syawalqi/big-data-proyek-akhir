# Scripts — Big Data POI pipeline (kept for auditability, guide E.1)

Every script used in this project is kept here, including superseded ones.
Order of use:

1. `export_poi_v1_nodes_only.py` — SUPERSEDED first exporter (nodes only, 250,800
   rows). Kept as record of the nodes-only mistake; do not rerun.
2. `export_poi_full.py` — ACTIVE exporter: nodes + ways (centroid), strict 8 POI
   keys, disk-backed location cache. Produced `../poi_full.csv` (468,994 rows,
   2026-09-26). Run log: `export_full_result.txt`.
3. `poi_forensics.py` — read-only analysis of `poi_full.csv` (label counts,
   name stats, duplicate estimates). Informed the cleaning design; writes nothing.
4. `clean_poi.py` — ACTIVE cleaner (built by opencode per `CLEANING_SPEC.md`):
   name filter → 75m dedup → 200-row class filter → stratified 80/10/10 splits
   (seed 42). Produced `../training/{train,val,test}.csv` + `cleaning_report.txt`
   (309,652 rows / 123 classes). Deterministic, byte-identical reruns (sha256).
5. `verify_cleaning.py` — independent Hermes check of the training tables
   (overlaps, remaining duplicates, class coverage). Read-only; writes nothing.
6. `baseline_sklearn.py` — sklearn TF-IDF + logistic-regression pilot (built by
   opencode per `BASELINE_SPEC.md`). STATUS 2026-09-27: segfaults in scipy's
   native L-BFGS-B on full config (see daily log); retry pending with capped
   features/threads. Test split untouched by design.

Specs (`CLEANING_SPEC.md`, `BASELINE_SPEC.md`) are the build contracts opencode
implemented from; kept so any reviewer can see exactly what was asked for.

## Week-9 final-project pipeline (2026-11-08)

This stage stores the real source and reproduces preparation; it never trains a model.
Praktikum commands are used as familiar references, while final-project artifacts stay separate.

- `run_week9.py`: logged, resource-monitored orchestration, real terminal screenshots,
  HDFS upload/hash/fsck verification, Spark jobs and cleanup. This first implementation
  deliberately uses required run ID from `WEEK9_RUN_ID`; a repeat must supply a new
  run ID via systemd-run --setenv=WEEK9_RUN_ID=..., preserving existing outputs.
- `spark_clean_poi.py`: HDFS CSV -> normalized names -> dedup -> category filtering ->
  deterministic split -> typed HDFS Parquet. Dedup runs within Spark name/category
  worker groups instead of collecting edges at the driver. A 100,000-row group guard
  bounds this alternative; the aggregate cgroup remains the enforced memory ceiling.
- `verify_week9.py`: independent full written-output comparison with frozen CSV records.
- `test_week9.py`: focused edge cases plus Python-worker/Parquet smoke checks.
- `spark-env.sh`: explicit environment, sourced for inspection.
- `hdfs_only.sh`: status and task-PID-directory stop; standalone start is intentionally
  rejected so starts cannot bypass bounded orchestration and ownership tracking.

Runtime: Java 11.0.32, Hadoop 3.4.1, Python 3.11.16, PySpark 3.5.7 (including its Py4J
requirement). The user-local virtual environment is `../.venv-spark/`. Installation
output is in `week9_logs/install.log`. The initial environment setup used Python's
`-m venv` and that environment's `pip install pyspark==3.5.7` before pipeline startup.

Run from a normal terminal only after the input/state review:

```bash
systemd-run --user --unit=bigdata-week9 --collect --wait --pipe \
  --setenv=WEEK9_RUN_ID=REPLACE_WITH_NEW_RUN_ID \
  -p MemoryHigh=2560M -p MemoryMax=3G -p MemorySwapMax=0 -p CPUQuota=100% \
  /home/galih/.local/bin/python3.11 \
  '/home/galih/Projects/SEM 7/Big Data/data/scripts/run_week9.py'
```

A visible Foot terminal with app ID `week9-evidence` must display the run console
log for genuine screenshots. The runner uses the available Wayland `hyprctl`/`grim`
tools to capture that terminal region; missing capture capability stops the run.
No screenshots are fabricated. Notes identify screenshots of saved summary output.

Read `week9_logs/run-20261108-d/notes.md`, `console.log`, the JSON manifests and
`resources.jsonl` for explanations and evidence. The checkpoint report will state the
actual final status. A successful KNN or WordCount practical is not evidence that
this final-project dataset has been processed.

### Explaining the design to the lecturer

HDFS manages files/blocks; Spark performs the transformation; Parquet stores typed
results. `hadoop fs -put/-ls/-cat` follows the practical's familiar storage workflow.
YARN schedules MapReduce in the practicals, but this run uses local Spark workers
and therefore starts only the HDFS storage services. This is one machine, not a
multi-machine deployment, and does not prove this dataset requires distributed computing.

Deduplication uses category tags to prepare examples; the later name-only model
must never receive those tags as input features. The threshold of 200 reproduces
the frozen experiment rather than proving it is an optimal scientific threshold.
Fixed seeds alone are insufficient: sort order, RNG implementation, rounding and
split assignment order all matter. Complete output comparisons provide evidence
that the tool change preserved the experiment. No model accuracy is measured here.

Hadoop JVM log options and Spark shell discovery mishandle spaces in paths here. A verified
symlink `~/.cache/bigdata-week9-data` points to the project data directory; runtime, Hadoop
log/PID and Spark-home paths use it without relocating or copying source data. Attempts
A and B retain the actual errors and screenshots.

## Organized documentation and Word/PDF export

Start at `../README.md`. Readable week-9 documents now live in `../docs/week9/`;
finished Word/PDF deliverables in `../deliverables/week9/`. The previous `WEEK9_*.md`
script-folder paths are compatibility symlinks. Audit logs and source data did not move.
`export_week9_documents.py` builds combined HTML from the explanatory notes and report;
its `--embed-docx` step embeds screenshots with their original aspect ratios.
See `../docs/week9/README.md` for the capped LibreOffice reproduction procedure.
