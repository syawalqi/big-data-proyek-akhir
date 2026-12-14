# Week-12 Model Improvement Scripts

- `run_experiments.py --run-id UNIQUE_ID`: Capped controlled experiment runner (Stages A–C + abstention + error diff). Refuses to run unless cgroup enforces 1 core (`CPUQuota=100%`), 3 GiB RAM (`MemoryMax=3G`), and 0 swap (`MemorySwapMax=0`). Verifies frozen CSV SHA-256 hashes before and after; never reads `test.csv` rows.
- `generate_charts.py --run-id UNIQUE_ID`: Generates 4 grayscale charts (`.png` + `.pdf`) strictly from persisted run JSON/NPY artifacts.
- `test_week12.py`: Unit tests for quoted CSV parsing, duplicate rejection, sqrt-dampened class weights, train-only `FeatureUnion` vocabulary boundary, and abstention curve arithmetic.
- `export_week12_documents.py`: Renders the combined Indonesian Plan + Results Markdown report to plain black-and-white HTML, `.docx` (with embedded aspect-ratio-fixed PNG charts), and `.pdf` via LibreOffice Writer.

## Example capped run command

```bash
systemd-run --user --scope \
  -p CPUQuota=100% -p MemoryHigh=2560M -p MemoryMax=3G -p MemorySwapMax=0 \
  env PYTHONPATH="$HOME/.local/lib/python3.14/site-packages" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-ml/bin/python scripts/week12/run_experiments.py --run-id run-YYYYMMDD-HHMMSS
```
