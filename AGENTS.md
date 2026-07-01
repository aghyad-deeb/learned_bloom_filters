# AGENTS.md

## Cursor Cloud specific instructions

This repo is a **single Python research project** benchmarking **Learned Bloom Filters** for phishing-URL detection (char-level GRU classifier + overflow Bloom filter vs. a traditional Bloom filter). There is **no web server, API, database, or Docker** — it is a set of CLI scripts. "Running the app" means running the data → train → interactive/analyze pipeline.

### Environment
- Python 3.12 with a virtualenv at `./venv` (created/refreshed by the startup update script). Always run scripts with `./venv/bin/python`.
- The update script installs `requirements.txt` **minus** the macOS-only / GUI packages (`pyobjc-*`, `PyQt5*`, `PyQtWebEngine*`, `pandasgui`, `pynput`, `qtstylish`). None of those are imported by any script (verified) — they only exist because `requirements.txt` was a `pip freeze` on a Mac. Do not add them on Linux.
- Only these third-party packages are actually used by the code: `torch`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `xxhash`, `bitarray`, `ipython`. GPU is optional; every script falls back to CPU (pass `--cpu` where available).

### Data is external and NOT in the repo
- The real datasets come from IEEE DataPort + Mendeley and are **gitignored** (`*.csv`) and absent. `create_datasets.py` needs `raw_data/*.csv` that are not present, so it cannot run on a fresh checkout without those external files.
- `train_and_run.py` / `interactive.py` read `data/training_dataset_extended_balanced.csv` (columns `type` ∈ {benign,phishing}, `url`) and `data/negative_dataset.csv` (columns `url`, `type=benign`, `real_or_random`).
- To exercise the pipeline end-to-end without the external data, generate a small synthetic dataset in that exact schema under `data/`, then train and run inference. (This is demo-only; `data/` and `models/` are gitignored so nothing is committed.)

### Running the pipeline (from repo root)
- Train + build overflow filter (writes `models/run_<ts>_data<N>_emb<E>_hid<H>/`): `./venv/bin/python train_and_run.py --embedding_dim 8 --hidden_dim 4 --data_cap 6000`
- Batch inference / benchmark on a run: `./venv/bin/python interactive.py --run <run_dir_name> --batch --batch-size 128 --sample-size 500 --cpu` (writes `inference_outputs_cpu/batch_results_*.json` inside the run dir).
- Interactive `--interactive` mode drops into `IPython.embed()` and needs a TTY; avoid it in non-interactive contexts.
- Analysis/plots: `bash analyze.sh` (calls `analyze_results.py`), `analyze_model_sizes.py`, `build_overflow.py`, `run_batch_sizes.py`.

### Gotchas
- `interactive.py` rebuilds the vocab from the CSVs and **asserts** the vocab size matches the run's `hyperparams.json`. A saved run only loads against the *same* data it was trained on. The committed `old_models/` runs therefore cannot be loaded without their original (missing) data.
- The overflow Bloom filter is pickled as `__main__.BloomFilter`. Any loader script must do `from train_and_run import BloomFilter` (into its own namespace) before `pickle.load`, exactly like `interactive.py` does, or unpickling fails.
- `old_models/latest_run` is a broken absolute symlink (points at the original author's Mac path); it can make recursive tools (e.g. ripgrep) error. Ignore it.
- No lint config and no test suite exist in this repo (no ruff/flake8/black/pytest). "Testing" is manual via `interactive.py`.
