# Reproducibility Guide (`REPRODUCE.md`)

End-to-end instructions to reproduce every benchmark, ablation, mechanism study, locked `holdout3` verification, programmatic audit (`paper/data/master_results.json`), LaTeX table, vector PDF figure, and compiled paper PDF for:

> **Maxim Kolodyazhny (2026).** *Three-Valued Clustering of Multivariate Time Series Panels with Background and Abstention: Benchmark Protocol, High-Dimensional Background Collapse, and DistFuse.* arXiv v1 preprint.

---

## 1. Provenance, Hardware & Execution Policy

| Item | Frozen Reference Specification |
|---|---|
| **Repository** | `https://github.com/xCthulhuFtagn/distfuse` |
| **Frozen Code & Protocol Tag** | `v0.4.1-paper-freeze` (commit `c384a42` / `c384a42168739b458ca439101b0c4fb00e9c8dc3`) |
| **Package Version** | `distfuse==0.4.1` (`scikit-learn==1.8.0`, `aeon==1.6.0`, `fast-plscan==0.2.1`, `kymatio==0.3.0`) |
| **Protocol Document** | [`benchmarks/PROTOCOL.md`](benchmarks/PROTOCOL.md) (`1.0-freeze`) |
| **Locked Environment Snapshot** | [`benchmarks/env_versions.txt`](benchmarks/env_versions.txt) (Python `3.13.3`, Linux x86\_64) |
| **Reference Workstation** | AMD Ryzen 7 7700 (8 physical cores / 16 SMT threads), 30 GiB RAM (+ 59 GiB swap), NVMe storage; GPU unused in Phases 1–4 |
| **Inner Thread Pinning** | `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` (+ `threadpoolctl.threadpool_limits(1)`) |
| **Outer Parallelism** | Independent `(dataset, seed)` jobs only (`--outer-workers` / `--workers`, default 4–6 on 8 cores) |
| **Two-Pass Timeout Policy** | Pass 1 fast cutoff `600 s` $\to$ Pass 2 retry `7,200 s` (2 h) for timeouts; symmetric `7,200 s` cap (`apply_timeout_cap`) across all Phase 3 & Phase 4 tables |
| **Audited Totals (12/12 studies)** | **13,466 / 13,608** `ok`, **142** `timeout` ($\le 7{,}200\text{ s}$), **0** `error`, **0** `holdout3` leaks |

### Strict `holdout3` Anti-Leakage Rule

Per [`benchmarks/PROTOCOL.md`](benchmarks/PROTOCOL.md) §1, the `holdout3` split (`UEA_HOLDOUT3` 6 datasets, `UCR_HOLDOUT3` 6 datasets, their disjoint donor pools, and synthetic seeds `202699001..202699005` / injection seeds `901..904`) is strictly isolated from Phases 2–3 and evaluated **once** on the frozen `v0.4.1-paper-freeze` configuration (`c384a42`) with zero re-tuning.

---

## 2. Environment Setup & Sanity Checks

Always export the single-threaded BLAS/OpenMP/Numba environment variables in every shell session before running Python:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
```

### 2.1 Clone and Create Virtual Environment

```bash
git clone https://github.com/xCthulhuFtagn/distfuse.git
cd distfuse

# For exact Phase 4 holdout3 code provenance, inspect/checkout tag v0.4.1-paper-freeze (commit c384a42):
# git checkout v0.4.1-paper-freeze

python3.13 -m venv .venv
.venv/bin/pip install --upgrade pip

# Option A (bit-exact paper environment): install locked versions + editable package without overwriting pins
.venv/bin/pip install -r benchmarks/env_versions.txt
.venv/bin/pip install --no-deps -e .

# Option B (clean fresh environment with bit-exact core reference pins):
# .venv/bin/pip install "numpy==2.4.6" "scipy==1.17.1" "pandas==3.0.3" "scikit-learn==1.8.0"
# .venv/bin/pip install -e ".[bench,test]"
# .venv/bin/pip install --no-deps -e .
```

> **Note on `numpy`/`numba` vs. `aeon`:** See the header comment in [`benchmarks/env_versions.txt`](benchmarks/env_versions.txt) — `numpy==2.4.6`, `numba==0.65.1`, and `scikit-learn==1.8.0` preserve exact floating-point parity for `test_fused_matrix_bits` and `test_equivalence.py`.

### 2.2 Verify Package & Bit-Exact Reference Tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/pytest distfuse/tests

# Optional slow HIST-2D (N=8800) bit-exact equivalence check:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    DISTFUSE_SLOW=1 .venv/bin/pytest distfuse/tests/test_equivalence.py
```

---

## 3. Reproducing All 12 Studies

All runners are resume-safe (per-task JSON caches are stored under `benchmarks/data/cache/` or `<study>/results/cache/`). Raw UEA/UCR datasets are downloaded automatically via `aeon.datasets.load_classification` into `benchmarks/data/` (gitignored). Adjust `--outer-workers` / `--workers` to match your core count while keeping inner threads pinned to `1`.

### 3.1 Phase 2 — Core Synthetic, Auto-Calibration, Ablations, Stress & Scalability (`dev` / `public` only)

```bash
# 2.1 Core Synthetic Benchmark (HIST-1D/2D/3D, D/N/T-sweep; 1,750/1,750 ok)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python benchmarks/synthetic_v04_core/run.py --outer-workers 4

# 2.2 Mechanism Stress Tests: 20:1 class imbalance, non-cyclic shifts, distractor curve (565/565 ok)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/mechanisms/stress_imbalance_and_shifts/run.py --outer-workers 4 --timeout-sec 600

# 2.3 Stage-1 Auto-Calibration: PLSCAN vs DBCV / DISCO / A5m + min_ms Audit (1,810/1,810 ok)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/autocalibration/plscan_vs_dbcv_disco/run.py --workers 4

# 2.4 Component, ECDF-Fusion, Stage-2 & Background-Rule Ablations (817/817 ok)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/ablations/component_and_fusion_ablation/run.py --workers 4

# 2.5 Risk-Coverage Curves & 3-Valued vs 2-Valued Abstention Value (896/896 ok)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/ablations/risk_coverage_abstention/run.py --workers 4

# 2.6 Single-Threaded Runtime/Memory Scalability & Approximate-ECDF Fidelity (52/54 ok, 2 KASBA timeouts)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/scalability/runtime_memory_and_approx_ecdf/run.py
```

### 3.2 Phase 3 — Public Real-Data Benchmarks & High-D Collapse (`Public` split only)

Each Phase 3 runner uses the two-pass timeout policy (Pass 1: `600 s`, Pass 2: `7,200 s` symmetric cap).

```bash
# 3.1 Public UEA Clean (14 Core + 4 Extreme; 309/354 ok, 45 timeout at 7,200s cap)
# Built-in Pass 1 (600s) + Pass 2 retry (7,200s):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python benchmarks/uea_clean/run.py --outer-workers 4 --timeout-sec 600 --retry-timeout-sec 7200

# 3.2 Public UEA + Background (Core-14, IAAFT / Singletons / OOD at 15/30/50%; 2,684/2,730 ok, 46 timeout)
# Built-in Pass 1 (600s) + Pass 2 retry (7,200s):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python benchmarks/uea_with_background/run.py --outer-workers 4 --timeout-sec 600 --pass2-timeout-sec 7200

# 3.3 Public UCR-34 Representative + tsml-eval Cross-Check (1,255/1,292 ok, 37 timeout)
# Built-in Pass 1 (600s) + Pass 2 retry (7,200s):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python benchmarks/ucr_representative/run.py --outer-workers 4 --pass1-timeout 600 --pass2-timeout 7200

# 3.4 High-D Background Collapse: Analytical, Synthetic & Real UEA/BDG2 Verification (504/504 ok)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/mechanisms/high_d_background_collapse_real/run.py --outer-workers 4 --timeout-sec 600

# 3.5 Real Applied Panels (S&P 500 N=331, BDG2 site N=1,256 / type N=374, 251 stocks in 1,256 buildings; 120/124 ok, 4 timeout at 7,200s cap)
# Pass 1 (600s fast cutoff):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python benchmarks/real_panels/run.py --outer-workers 4 --timeout-sec 600
# Pass 2 (7,200s symmetric retry for Pass-1 timeouts):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python benchmarks/real_panels/run.py --outer-workers 4 --timeout-sec 7200 --rerun-errors
```

### 3.3 Phase 4 — Single-Shot Locked `holdout3` Verification (`v0.4.1-paper-freeze`)

Run **strictly on the frozen configuration** (`v0.4.1-paper-freeze` = commit `c384a42`, no hyperparameter re-tuning):

```bash
# 4.1 Locked holdout3 Verification: 165 Synthetic + 6 UEA_HOLDOUT3 + 6 UCR_HOLDOUT3 (2,704/2,712 ok, 8 KASBA timeouts)
# Built-in Pass 1 (600s) + Pass 2 retry (7,200s) + symmetric 7,200s cap:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python experiments/autocalibration/holdout3_verification/run.py \
        --outer-workers 6 --pass1-timeout 600 --pass2-timeout 7200 --cap-timeout 7200
```

> **Runtime & budget note:** On an 8-core AMD Ryzen 7 7700 workstation (30 GiB RAM, 1 BLAS thread per worker), all `DistFuse` runs complete in seconds to minutes (e.g. `N=1,000` in `3.0 s`, `N=10,000` in `143 s`). Most wall-clock time in Phases 3–4 is spent in slow partition baselines (`KASBA`, `k-Shape`, `k-medoids-DTW/MSM`) during Pass-2 7,200 s retries; expect several hours to ~1 day total for a full from-scratch run across all 13,608 tasks.

---

## 4. Layout Validation, Full 12/12 Audit & Programmatic Paper Rebuild

All tables and figures in `paper/` are generated programmatically from `results/metrics.json` and `results/summary.csv` via `paper/data/master_results.json`.

### 4.1 Validate Repository Experiment Layout

```bash
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py benchmarks
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/autocalibration
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/ablations
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/mechanisms
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/scalability
```

Every command must exit `0` (`OK`).

### 4.2 Run the 12/12 Reproducibility Audit & Rebuild `paper/data/master_results.json`

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python paper/scripts/audit_numbers.py
```

This read-only auditor verifies all 12 studies (layout validators, executed `demo.ipynb` notebooks with zero tracebacks and single-threaded env pinning, strict `holdout3` anti-leakage, exact JSON/CSV consistency, symmetric `<= 7200.0 s` timeout cap, and SHA-256 provenance hashes) and writes canonical `paper/data/master_results.json` (expected: `mode == "complete_12_of_12"`, `n_errors == 0`, `holdout3_leakage_detected == false`).

### 4.3 Rebuild All 9 LaTeX Tables and 6 Vector PDF Figures

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/python paper/scripts/build_figures.py
```

Reads **exclusively** from `paper/data/master_results.json` and regenerates:
- **Tables (`paper/tables/*.tex`, 9 files):** `tab_synthetic_v04.tex`, `tab_autocal_selectors.tex`, `tab_ablations.tex`, `tab_uea_clean.tex`, `tab_uea_bg.tex`, `tab_ucr.tex`, `tab_real_panels.tex`, `tab_scalability.tex`, `tab_holdout3.tex`.
- **Figures (`paper/figures/*.pdf`, 6 files):** `fig1_pipeline.pdf`, `fig2_high_d_collapse.pdf`, `fig3_cd_diagrams.pdf`, `fig4_risk_coverage.pdf`, `fig5_stress_and_scaling.pdf`, `fig6_holdout3.pdf`.

### 4.4 Compile the LaTeX Manuscript (`paper/main.pdf`)

Requires a standard TeX Live / TinyTeX distribution with `pdflatex` and `bibtex`.

```bash
# Recommended (uses paper/Makefile, which handles TinyTeX PATH and pdflatex + bibtex + 2x pdflatex):
make -C paper

# Equivalent manual LaTeX build:
cd paper
mkdir -p build
pdflatex -interaction=nonstopmode -output-directory=build main.tex
BIBINPUTS=.: BSTINPUTS=.: bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf main.pdf
```

### 4.5 Optional: Re-Execute Companion Notebooks (`demo.ipynb`)

Every study ships an executed `demo.ipynb` that reads directly from `results/` without re-running expensive sweeps. To re-execute any notebook cleanly:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace <study_dir>/demo.ipynb
```

---

## 5. Study Manifest & Audited Run Counts

| Phase | Study Directory | Split | Completed / Total | Timeouts ($\le 7200\text{ s}$) | Errors |
|---|---|---|---:|---:|---:|
| 2.1 | [`benchmarks/synthetic_v04_core/`](benchmarks/synthetic_v04_core/README.md) | `dev` | 1,750 / 1,750 | 0 | 0 |
| 2.2 | [`experiments/mechanisms/stress_imbalance_and_shifts/`](experiments/mechanisms/stress_imbalance_and_shifts/README.md) | `dev` | 565 / 565 | 0 | 0 |
| 2.3 | [`experiments/autocalibration/plscan_vs_dbcv_disco/`](experiments/autocalibration/plscan_vs_dbcv_disco/README.md) | `dev` | 1,810 / 1,810 | 0 | 0 |
| 2.4 | [`experiments/ablations/component_and_fusion_ablation/`](experiments/ablations/component_and_fusion_ablation/README.md) | `mixed` (no `holdout3`) | 817 / 817 | 0 | 0 |
| 2.5 | [`experiments/ablations/risk_coverage_abstention/`](experiments/ablations/risk_coverage_abstention/README.md) | `mixed` (no `holdout3`) | 896 / 896 | 0 | 0 |
| 2.6 | [`experiments/scalability/runtime_memory_and_approx_ecdf/`](experiments/scalability/runtime_memory_and_approx_ecdf/README.md) | `dev` | 52 / 54 | 2 | 0 |
| 3.1 | [`benchmarks/uea_clean/`](benchmarks/uea_clean/README.md) | `public` | 309 / 354 | 45 | 0 |
| 3.2 | [`benchmarks/uea_with_background/`](benchmarks/uea_with_background/README.md) | `public` | 2,684 / 2,730 | 46 | 0 |
| 3.3 | [`benchmarks/ucr_representative/`](benchmarks/ucr_representative/README.md) | `public` | 1,255 / 1,292 | 37 | 0 |
| 3.4 | [`experiments/mechanisms/high_d_background_collapse_real/`](experiments/mechanisms/high_d_background_collapse_real/README.md) | `mixed` (no `holdout3`) | 504 / 504 | 0 | 0 |
| 3.5 | [`benchmarks/real_panels/`](benchmarks/real_panels/README.md) | `public` | 120 / 124 | 4 | 0 |
| 4.1 | [`experiments/autocalibration/holdout3_verification/`](experiments/autocalibration/holdout3_verification/README.md) | `holdout3` | 2,704 / 2,712 | 8 | 0 |
| **Total** | **12 / 12 studies** | — | **13,466 / 13,608** | **142** | **0** |
