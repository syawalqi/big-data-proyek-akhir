#!/usr/bin/env python3
"""Build the human-readable checkpoint report from retained measured evidence."""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args()
 root=Path(__file__).resolve().parent; log=root/'week9_logs'/a.run_id
 status=json.loads((log/'status.json').read_text())
 samples=[json.loads(s) for s in (log/'resources.jsonl').read_text().splitlines()]
 summary=json.loads((log/'preprocessing_summary.json').read_text()) if (log/'preprocessing_summary.json').exists() else None
 verification=json.loads((log/'verification.json').read_text()) if (log/'verification.json').exists() else None
 manifest=json.loads((log/'input_manifest.json').read_text())
 text=f'''# Week-9 final-project evidence — v2.5

Run: `{a.run_id}`. Execution status: **{status['status']}**.

## Purpose and pipeline

This checkpoint covers HDFS storage and preprocessing. No model was trained and
no predictive accuracy was measured. Existing Geofabrik PBF and extracted POI CSV
were stored in HDFS; Spark reads the CSV, normalizes names, removes unnamed records,
deduplicates, filters rare categories, reproduces frozen splits and writes Parquet.
The independent verifier reads the persisted Parquet and compares all records.

HDFS is storage, Spark is processing, Parquet is a typed output format. Local Spark
does not require YARN. Familiar `hadoop fs` commands mirror the practical storage
workflow; the practical experiments remain separate from final-project evidence.

## Measured execution

- CPU limit: one core aggregate (`CPUQuota=100%`); Spark `local[1]`.
- RAM hard limit: 3 GiB aggregate, soft threshold 2.5 GiB; task swap disabled.
- Wall time: {status['elapsed_seconds']:.2f} seconds, including setup checks and teardown.
- Sampled maximum task cgroup memory: {max(s['task_bytes'] for s in samples)/1024**3:.3f} GiB.
- Highest sampled available-sensor temperature: {max(s['temperature_c'] for s in samples):.1f} C.
- Minimum host available RAM: {min(s['host_available_kib'] for s in samples)/1024**2:.3f} GiB.

Samples are taken every two seconds, so a sampled maximum can miss short peaks.
Cgroup memory includes charged file cache and native processes, not just Java heaps.
Host available-memory changes are not an exact attribution of RAM recovered.
The installer ran separately; its logs and the initial uncapped build interval are
explicitly documented in the run notes.

## Preprocessing results

```json
{json.dumps(summary,indent=2)}
```

Expected counts: 468,994 -> 339,290 -> 325,582 -> 309,652, with 123 categories.
Expected splits: train 247,710; validation 30,971; test 30,971.
The support threshold is applied after duplicate removal. OSM category tags are
reference labels, not manually audited ground truth. A fixed seed alone is not
enough: Python shuffle, initial sorting, rounding and assignment order are reproduced.

## Independent verification

```json
{json.dumps(verification,indent=2)}
```

The entity key includes both OSM type and ID. Verification compares membership,
name, label, key/value, split and coordinates formatted to seven decimal places.
All category-by-split counts must agree. Local input hashes must remain unchanged.
This checks experiment integrity, not performance on held-out predictions.

## Source and immutable input manifest

Source: OpenStreetMap contributors, Geofabrik Indonesia extract, September snapshot.
The regional extract also includes Timor-Leste; counts are not verified Indonesia-only.
The PBF is a source archive rather than 327 million independent place examples.
Source URL: https://download.geofabrik.de/asia/indonesia.html
License/attribution: https://www.openstreetmap.org/copyright

```json
{json.dumps(manifest,indent=2)}
```

## Evidence, explanations and failures

- [Explanatory notes and screenshots](../../scripts/week9_logs/{a.run_id}/notes.md)
- [Exact commands, output and exit status](../../scripts/week9_logs/{a.run_id}/console.log)
- [Resource samples](../../scripts/week9_logs/{a.run_id}/resources.jsonl)
- [Service launcher and final resource summary](../../scripts/week9_logs/{a.run_id}/launcher.log)

Attempts A/B exposed Hadoop/Spark shell path-with-spaces handling. Attempt C exposed
an early readiness check before the capped NameNode opened its RPC port. Logs and
screenshots are preserved. No recovery, formatting, input regeneration or increased
resource limits were used to bypass these issues. A no-space symlink points to the
same project data directory; bounded socket readiness now precedes safe-mode checks.

Deduplication runs spatial union-find within worker name/category groups rather than
collecting a national edge list at the driver. It has a 100,000-record group guard.
Full output equivalence, not merely matching aggregate counts, judges this deviation.

## Remaining work

Model training, Laya adaptation, abstention, context experiments, grouped-name robustness
and dashboard integration are later v2.5 work. The old baseline CSV parser remains
unsafe and the old cleaner has stale paths; neither was run or repaired here.
A broader file-format or geographic change requires a separately versioned dataset.

## Cleanup evidence (final console excerpt)

```text
{(log/'console.log').read_text()[-5000:]}
```
'''
 (root.parent/'docs/week9/WEEK9_EVIDENCE.md').write_text(text)
 print(root.parent/'docs/week9/WEEK9_EVIDENCE.md')
if __name__=='__main__':main()
