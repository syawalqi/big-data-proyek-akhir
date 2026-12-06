# Week-11 worker

Entry: run.py --run-id UNIQUE_ID [--resume]. Resume requires matching input/config/
source/artifact hashes. It never reruns a completed valid fit. Source snapshot and
state.json are saved per run. Training/test CSVs are never rewritten; test hash only.
Historical scripts are not imported or run. All outputs use runs/week11/ID,
models/week11/ID, deliverables/week11/ID. Use the documented capped user service;
plain invocation is not a substitute for service limits.

Python: .venv-ml/bin/python (3.14), PYTHONPATH=~/.local/lib/python3.14/site-packages
so compiled numpy/sklearn/scipy packages match the interpreter. Matplotlib dependencies
are isolated in .venv-ml; actual imported versions/BLAS locations are recorded.

State W11-03 records returning full fit and reload equality, not necessarily numerical
convergence. Warnings are saved. No test predictions or automatic retuning. Diagnostic
group metrics use all123labels; group class distributions differ and groups may overlap.
Full confusion.npy includes all123; the chart deliberately shows only selected12classes.

Safety: one aggregate core, MemoryHigh2560M/Max3G/no swap, native threads1, >=4GiB
available before fitting. No wall-clock cutoff. Temperature>=85C or availableRAM<1GiB
for three2-second samples requests stop. Kernel cgroup enforces hard memory ceiling.
The user service holds a temporary sleep inhibitor and does not change desktop config.
Do not manually rerun after OOM/crash/safety stop; inspect the saved result first.

Tests: test_pipeline.py exercises quoted/multiline names, duplicate rejection,
keyword/fallback behavior and train-only vocabulary. Runtime and plots record exact
configuration, library versions and command. The documentation/checklist reflects
results only after state/artifacts validate. Overnight screenshots can be made from
saved output after unlocking and must be labelled accordingly.
