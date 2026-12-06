# DistFuse Repository Guide for Agents

This file defines mandatory repository conventions, layout rules, and reproducibility guards for all agents working in `/home/owner/Documents/DEV/cluster`.

## 1. Repository Layout

- `distfuse/` — Core Python package (`cluster/`, `distances/`, `features/`, `preprocessing/`, `datasets/`, `metrics.py`, `tests/`).
- `benchmarks/` — Standardized multi-method benchmarks: shared engine (`common/`), frozen protocol (`PROTOCOL.md`), locked environment snapshot (`env_versions.txt`), cached raw data (`data/`, gitignored), and individual benchmark directories.
- `experiments/` — Thematic studies grouped by topic (`autocalibration/`, `ablations/`, `mechanisms/`, `scalability/`), plus preserved v0.3–v0.4 presentation evidence (`synthetic/`, `benchmarks/`, `investigations/` — do not move or delete; `presentation/` and `distfuse/tests/test_stage1_auto.py` depend on them).
- `examples/` — Interactive package walkthrough (`demo.ipynb`).
- `docs/` — Theory notes, research surveys, `v0.5-roadmap.md`, and master plan (`arxiv-v1-plan.md`).
- `presentation/` — Slide deck (`DistFuse.pptx`), HTML/SVG sources, and `lint_slides.py`.
- `.agents/skills/experiment-layout/` — Repository standard (`SKILL.md`), README templates (`resources/`), and validator (`scripts/validate_experiments.py`).

## 2. Mandatory Experiment Layout & Validation

All agents creating, modifying, running, or reviewing any directory under `benchmarks/` or `experiments/` MUST follow `.agents/skills/experiment-layout/SKILL.md`:

- Place each experiment/benchmark in its own `snake_case` subdirectory (`<group>/<experiment_name>/`) containing:
  - `README.md` (required sections: `Цель и гипотеза`, `Данные и протокол`, `Ключевые результаты`, `Выводы и ограничения`, `Как воспроизвести`; see `resources/EXPERIMENT_README_TEMPLATE.md`)
  - `demo.ipynb` (must be executed with saved outputs and zero tracebacks before status becomes `done`, using repo-relative paths)
  - `run.py` (recommended; required for runs > 2 min)
  - `results/` (lightweight `metrics.json`, `summary.csv`, `figures/`)
- Never place loose `.ipynb` or working `.py` files directly in `benchmarks/`, `experiments/`, or group roots (except shared modules inside `benchmarks/common/`).
- Keep every group `README.md` (`benchmarks/`, `experiments/`, `experiments/<group>/`) updated with markdown links to every child `README.md` and `demo.ipynb`.
- Run the validator before handing off work and verify exit code `0` (`OK`):
  ```bash
  python3 .agents/skills/experiment-layout/scripts/validate_experiments.py <group_or_experiment_path>
  # Use --single when targeting a single leaf experiment directory
  ```

## 3. Strict `holdout3` Anti-Leakage Rule

- `benchmarks/PROTOCOL.md` freezes the exact `holdout3` dataset lists (UEA/UCR) and synthetic seeds (`202699001..202699005`).
- **NEVER** run code on, inspect metrics on, tune hyperparameters on, or select default modes (e.g., PLSCAN `distance` vs `size`) using any `holdout3` dataset or seed prior to Phase 4.
- `holdout3` is evaluated **once** in Phase 4 on the frozen default configuration (`v0.4.1-paper-freeze`), with all results reported verbatim without re-tuning.

## 4. Single-Threaded Execution (BLAS / OpenMP / Numba)

Always pin thread counts to `1` for reproducible benchmarks, timings, and tests (including the first code cell of `demo.ipynb`):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
```

If parallelizing across independent datasets or seeds, parallelize across processes at the outer dataset/run loop and keep inner BLAS/OpenMP/Numba single-threaded, documenting concurrency explicitly.

## 5. Python Environment & `scikit-learn==1.8.0`

- Always use `.venv/bin/python` and `.venv/bin/pytest`.
- **Preserve `scikit-learn==1.8.0`** in `.venv` (reference parity and Stage 1 behavior are validated against `1.8.0`; `pyproject.toml` keeps `scikit-learn>=1.3` for package compatibility).
- When installing dependencies into `.venv`, constrain `scikit-learn==1.8.0` (and keep `numpy`, `scipy`, `kymatio`, `fast-plscan` compatible), and install the local package in editable mode without overwriting pinned deps:
  ```bash
  .venv/bin/pip install --no-deps -e .
  ```

## 6. Programmatic Number Syncing

- Every numeric metric in experiment `README.md` files, group navigation tables, and `paper/` tables/text MUST be read programmatically from `results/*.json` or `results/*.csv` and match `demo.ipynb` cell outputs. Never copy or manually round numbers out of sync with `results/`.

## 7. Swarm Coordination & Plan Ownership

- **Coordinator-only plan edits:** Only the coordinator modifies `docs/arxiv-v1-plan.md` (status checkboxes, progress table, decision log). Workers must not edit `docs/arxiv-v1-plan.md` unless explicitly instructed by the coordinator.
- Stay strictly within your assigned file ownership; do not touch shared root/navigation files (`README.md`, `pyproject.toml`, `benchmarks/README.md`, `experiments/README.md`) unless assigned.

## 8. Standard Verification Commands

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/pytest distfuse/tests
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py <target>
python3 presentation/lint_slides.py
```
