# DistFuse

**Three-valued clustering of multivariate time series panels with explicit background separation and abstention, in `scikit-learn` style (`distfuse 0.4.1`).**

[Русская версия (`README.ru.md`)](README.ru.md) · [Package API & Guide (`distfuse/README.md`)](distfuse/README.md) · [Reproducibility Guide (`REPRODUCE.md`)](REPRODUCE.md) · [Benchmark Protocol (`benchmarks/PROTOCOL.md`)](benchmarks/PROTOCOL.md) · [Citation (`CITATION.cff`)](CITATION.cff)

---

## Overview

Each entity (e.g. a customer, sensor, building, or equity) is observed as a multivariate time series panel $X \in \mathbb{R}^{N \times T \times D}$ with $D \ge 1$ channels over $T$ timestamps. **DistFuse** partitions entities into behaviorally coherent clusters with scale invariance and temporal shift tolerance, while assigning every entity a **three-valued label**:

| Label | Meaning |
|---|---|
| `k >= 0` | **Cluster** — confidently assigned behavioral class |
| `-1` | **Background** — entity without coherent cluster behavior (noise / OOD / singleton) |
| `-2` | **Abstain** — not confirmed as background, yet insufficient consensus to assign a class |

### Architecture at a Glance

- **Stage 1 (ECDF-fused multi-view geometry + label-free PLSCAN):** Per channel, computes three complementary scale-invariant distances — positional Spearman rank correlation (`sp`), first-order wavelet scattering (`sc`, via `kymatio`), and Bandt–Pompe ordinal pattern frequencies (`ord`) — converts each pairwise matrix into uniform ECDF pair ranks, fuses them at weights `1 : 2 : 1` and averages across channels. Setting `min_cluster_size="auto", min_samples="auto"` selects Stage-1 density thresholds without labels directly on the mutual-reachability minimum spanning tree via **PLSCAN** (`persistence_measure="distance"` by default; conservative `"size"` option).
- **Stage 2 (Lag-tolerant refinement & abstention):** Inside each coarse Stage-1 group, computes median-denoised lag-tolerant Spearman distances (`lag="auto"` = $\max(1, \mathrm{round}(10\,T/500))$, or label-free per-group `lag="auto_tune"` via a single cumulative pass of shifted rank matrix products `r @ np.roll(r, ±s, axis=1).T`), runs a leaf-HDBSCAN plateau + permutation-null test, and assigns non-core points by core-neighbor voting (`conf=0.8`); ambiguous points receive `-2` (`source_="S3"`).
- **LR Per-Channel Unanimity Background Rule & `min_ms` Scaling:** Evaluates each channel independently to detect unanimous noise (`L`: assigned/abstain $\to -1$; `R`: fused-only noise not confirmed across channels $\to -2$). Under PLSCAN auto-calibration with $D \ge 2$ channels, per-view `min_samples` is floored at $\max(3, \min(10, \mathrm{round}(\log_2 \max(8, N))))$ (`distfuse/cluster/models.py`), counteracting high-dimensional background collapse ($p^D$ unanimity decay).
- **High-Cardinality Tuple Consensus (`DistLabelLagFuse`):** Runs Stage 1 + Stage 2 independently per view and assembles supported label tuples (`min_support=5`, `reject=1.0`) for regimes with many channels and hundreds of classes.

---

## Installation

Requires **Python >= 3.10**.

```bash
pip install .                 # core distfuse package (numpy, scipy, pandas, scikit-learn, kymatio, fast-plscan)
pip install -e ".[test]"      # editable install with pytest
pip install -e ".[bench,test]"  # full benchmark baselines (aeon, tslearn, pycatch22, igraph, matplotlib, jupyter)
```

> **Reproducibility note:** Reference SHA-256 label/matrix tests and paper benchmarks were produced with `scikit-learn==1.8.0`, `numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.0.3`, and single-threaded BLAS/OpenMP/Numba (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`). On other `scikit-learn` versions, Stage 1 falls back to public `HDBSCAN(metric="precomputed")` with a `RuntimeWarning`; newer `numpy`/`scipy`/`pandas` versions may differ by 1 ULP on bit-exact SHA-256 matrix tests. See [`REPRODUCE.md`](REPRODUCE.md) and [`benchmarks/env_versions.txt`](benchmarks/env_versions.txt) for exact environment pinning.

---

## Quickstart

```python
from distfuse import DistLagFuse, evaluate
from distfuse.datasets import make_scaling

X, y = make_scaling(2, "shared", 202609701, 40)  # (960, 500, 2): 20 classes + 160 background (-1)
est = DistLagFuse(min_cluster_size="auto", min_samples="auto").fit(X)
print(f"clusters={est.n_clusters_}, background={est.n_background_}, abstain={est.n_abstain_}")
metrics = evaluate(y, est.labels_)
print(f"ARI_all={metrics['ari_all']:.3f}, BG_F1={metrics['background_f1']:.3f}, leak={metrics['background_leak']:.3f}")
```

- For clean panels without background, pass `noise="assign", background_rule=None`.
- For full API documentation (custom distances, `ChannelDistance`, `lag="auto_tune"`, `DistLabelLagFuse`, `sklearn` pipelines, and feature extractors `DistanceFeatures` / `ScatteringFeatures` / `OrdinalFeatures`), see [`distfuse/README.md`](distfuse/README.md).
- Interactive walkthrough notebook: [`examples/demo.ipynb`](examples/demo.ipynb).

---

## Headline Benchmark Results (`v0.4.1-paper-freeze`)

All numbers below are programmatically synced from [`paper/data/master_results.json`](paper/data/master_results.json) (built by [`paper/scripts/audit_numbers.py`](paper/scripts/audit_numbers.py) across all 12 audited studies: **13,466 / 13,608** completed runs, **142** timeouts under the symmetric 7,200 s single-thread cap, **0** errors, **0** `holdout3` leaks; frozen code tag `v0.4.1-paper-freeze` = commit `c384a42`).

| Benchmark / Study | Scope & Regime | DistFuse (`v0.4.1` Frozen Default) | Key Comparators & Findings |
|---|---|---|---|
| **Synthetic Core** ([`synthetic_v04_core`](benchmarks/synthetic_v04_core/README.md)) | 25 configs × 2 regimes × 5 dev seeds (`1,750/1,750` ok) | Clean ARI<sub>strict</sub>: **`0.990 ± 0.166`**<br>+16.7% Random BG ARI<sub>all</sub>: **`0.948 ± 0.246`** (BG F<sub>1</sub> `0.897`) | Outperforms no-shift Stage 2 (`0.861` clean / `0.807` +BG), `k-means`, and `catch22+PLSCAN`. |
| **Stage-1 Auto-Calibration** ([`plscan_vs_dbcv_disco`](experiments/autocalibration/plscan_vs_dbcv_disco/README.md)) | 190 `dev` datasets (Tier-1); 95 BG datasets (`min_ms` audit) | Primary ARI: **`0.949 ± 0.809`** (mean **`0.705`**, cat. fail **`0.5%`**, `0.46 s`/panel) | Matches `A5m` (`0.948`, `3.61 s`) at **`7.9×`** lower selector overhead; `min_ms` scaling boosts BG F<sub>1</sub> `0.632 → 0.889` and cuts leak `0.200 → 0.062`. |
| **UEA + Background** ([`uea_with_background`](benchmarks/uea_with_background/README.md)) | Core-14 multivariate UEA, unknown-<i>k</i> (`2,684/2,730` ok) | **#1** +30% IAAFT (`ARI_all = 0.304`, F* `0.405`, rank **`2.29`**)<br>**#1** +30% Singletons (`ARI_all = 0.408`, F* `0.450`, 7m rank **`2.50`**)<br>**#1** +50% IAAFT (`ARI_all = 0.319`, rank **`1.58`**) | On +30% OOD donor classes, `kNN + Leiden` leads ARI<sub>all</sub> (`0.322` vs `0.232`, leak `0.965`), while DistLagFuse leads Outlier F* (`0.317`). |
| **UEA Clean** ([`uea_clean`](benchmarks/uea_clean/README.md)) | 18 Public UEA (14 Core + 4 Extreme), unknown-<i>k</i> (`309/354` ok) | `17/18` ok; Core-14 ARI<sub>strict</sub>: `0.306 ± 0.610` (`size`: `0.409 ± 0.472`); scale stress Δ<sub>med</sub> = `0.000` | Fast 7-method intersection (<i>N</i> = 17): `kNN + Leiden` #1 (`1.94`), DistLagFuse (`size` / `dist`) #2/#3 (`3.62` / `3.76`), ahead of `Scattering+PLSCAN` (`3.94`) & `k-means` (`4.47`). |
| **UCR-34 Representative** ([`ucr_representative`](benchmarks/ucr_representative/README.md)) | 34 univariate UCR datasets, unknown-<i>k</i> (`1,255/1,292` ok) | **#1** Clean inter. rank **`2.67`** (`0.217`, `size` `0.245`)<br>**#1** +30% IAAFT rank **`2.30`** (`0.151`, F* `0.272`)<br>**#1** +30% OOD rank **`3.04`** | Outperforms `k-Shape`, `KASBA`, `catch22+PLSCAN`, and `k-means` in unknown-<i>k</i> ranks; oracle-<i>k</i> baselines match published `tsml-eval` at Pearson <i>r</i> = `0.953–0.989`. |
| **Real Panels & Contamination** ([`real_panels`](benchmarks/real_panels/README.md)) | S&P 500 GICS (<i>N</i> = 331), BDG2 site (<i>N</i> = 1,256), BDG2 type (<i>N</i> = 374) + 251 stocks in 1,256 buildings | S&P 500 daily mkt-rem (`DistLagFuse-Sp`): **`0.530`** unknown-<i>k</i><br>251 stocks in 1,256 buildings: **`0 / 251`** mixed clusters (`For.→Host = 0`, `Host→For. = 0`) | `k-means` (`0.495`) and `k-Shape` (`0.210`) mix **`251 / 251`** stocks into building clusters (`Mixed Strict = 251`); `KASBA` times out at 7,200 s. |
| **Locked Single-Shot `holdout3`** ([`holdout3_verification`](experiments/autocalibration/holdout3_verification/README.md)) | Unseen 165 Synth + 6 UEA + 6 UCR panels (`v0.4.1-paper-freeze` / `c384a42`, `2,704/2,712` ok, 0 re-tuning) | **#1** Synth `holdout3` (7m rank **`2.99`**, <i>p</i> = 6.3×10<sup>−102</sup>, ARI **`0.947`**)<br>**#1** `UEA_HOLDOUT3` +30% BG (rank **`3.58`**, <i>p</i> = 1.4×10<sup>−7</sup>)<br>**#1** Combined 12 unseen real (rank **`3.90`**, <i>p</i> = 1.15×10<sup>−4</sup>)<br>Scale stress max\|Δ\| = `0.0089` (vs `KASBA` `0.7965`) | Paired `min_ms` audit (<i>D</i> ≥ 2, <i>n</i> = 75): BG F<sub>1</sub> **`0.904`** vs `0.667` (`74/1/0`, <i>p</i> = 7.7×10<sup>−14</sup>); <i>D</i> ≥ 8: **`0.710`** vs `0.105` (`20/0/0`).<br>*Honest boundary on univariate `UCR_HOLDOUT3` (<i>D</i> = 1, +30% BG):* `DistLagFuse (DISCO+LR)` leads (`rank 3.72`, `0.151`) over frozen `PLSCAN(dist)+LR` (`rank 5.14`, `0.080`, <i>p</i> = `0.0146`). |
| **Scalability & Approx. ECDF** ([`runtime_memory_and_approx_ecdf`](experiments/scalability/runtime_memory_and_approx_ecdf/README.md)) | 1 CPU thread, <i>N</i> ∈ [200, 20,000], <i>T</i> ∈ [100, 2,000], <i>D</i> ∈ [1, 32] | <i>T</i><sub>wall</sub> ∝ <i>N</i><sup>1.36</sup>, <i>T</i><sup>0.42</sup>, <i>D</i><sup>0.95</sup>; RAM ∝ <i>N</i><sup>0.78</sup><br><i>N</i> = 1k: `3.02 s` (`341 MB`); <i>N</i> = 10k: `143.1 s` (`3.50 GB`); <i>N</i> = 20k: `612.0 s` (`6.58 GB`) | Sampled `float32` ECDF (<i>N</i> > 10,000) matches exact `float64` ECDF at `ARI = 0.996–0.999`, max\|Δ<i>D</i>\| ≤ `0.0004`, saving `1.30 GB` RAM at <i>N</i> = 10k. |

---

## Repository Structure

```text
distfuse/
├── README.md                  # this English overview
├── README.ru.md               # Russian overview
├── REPRODUCE.md               # end-to-end single-threaded reproduction guide
├── CITATION.cff               # citation metadata (CFF 1.2.0)
├── LICENSE                    # MIT License
├── pyproject.toml             # distfuse 0.4.1 package & optional dependency specs
├── distfuse/                  # core Python package (cluster, distances, features, preprocessing, metrics, datasets, tests)
│   ├── README.md              # English package API reference & user guide
│   └── README.ru.md           # Russian package API reference & user guide
├── examples/
│   └── demo.ipynb             # interactive walkthrough notebook
├── benchmarks/                # standardized multi-method benchmarks (arXiv v1)
│   ├── PROTOCOL.md            # frozen benchmark protocol (v1.0-freeze, splits, holdout3 anti-leakage)
│   ├── env_versions.txt       # exact locked Python environment snapshot
│   ├── common/                # shared loaders, background injectors, baselines, runner & stats
│   ├── synthetic_v04_core/    # Phase 2.1 core synthetic benchmark
│   ├── uea_clean/             # Phase 3.1 Public UEA clean benchmark
│   ├── uea_with_background/   # Phase 3.2 Public UEA + background (IAAFT / Singletons / OOD)
│   ├── ucr_representative/    # Phase 3.3 Public UCR-34 benchmark + tsml-eval cross-check
│   └── real_panels/           # Phase 3.5 S&P 500, BDG2, and stocks-in-buildings stress test
├── experiments/               # thematic studies & preserved presentation evidence
│   ├── autocalibration/       # Phase 2.3 PLSCAN vs DBCV/DISCO/A5m & Phase 4.1 locked holdout3 verification
│   ├── ablations/             # Phase 2.4 component/fusion ablations & Phase 2.5 risk–coverage curves
│   ├── mechanisms/            # Phase 2.2 imbalance/shift/distractor stress & Phase 3.4 high-D background collapse
│   ├── scalability/           # Phase 2.6 runtime/RAM scaling & approximate ECDF fidelity
│   ├── synthetic/             # preserved v0.3–v0.4 presentation notebooks & reference JSON
│   ├── benchmarks/            # preserved early public benchmark notebooks
│   └── investigations/        # preserved focused diagnostic investigations
├── paper/                     # arXiv v1 manuscript sources, audit scripts, master_results.json, tables & figures
├── presentation/              # 30-slide deck (DistFuse.pptx), HTML/SVG sources, and slide linter
└── docs/                      # theory notes, research surveys, v0.5 roadmap & master plan
```

---

## Verification Commands

```bash
# Package unit, API, auto-calibration, and bit-exact equivalence tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    pytest distfuse/tests

# Full 12-study reproducibility audit & master_results.json validation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    python paper/scripts/audit_numbers.py
```

For full reproduction of every study, table, figure, and the LaTeX manuscript, see [`REPRODUCE.md`](REPRODUCE.md).

---

## License

Released under the [MIT License](LICENSE).

---

## Citation

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff). To cite the paper and software:

```bibtex
@misc{kolodyazhny2026distfuse,
  author       = {Maxim Kolodyazhny},
  title        = {DistFuse: Three-Valued Clustering of Multivariate Time Series Panels with Background and Abstention},
  year         = {2026},
  note         = {arXiv v1 preprint; software distfuse v0.4.1, frozen tag v0.4.1-paper-freeze (commit c384a42)},
  howpublished = {\url{https://github.com/xCthulhuFtagn/distfuse}}
}
```
