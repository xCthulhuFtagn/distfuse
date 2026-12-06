# `distfuse` — Package Documentation

`scikit-learn`-style clustering, pairwise distances, and feature extractors for multivariate time series panels with explicit background separation and abstention (**version `0.4.1`**).

[Русская версия (`distfuse/README.ru.md`)](README.ru.md) · [Repository Overview (`README.md`)](../README.md) · [Reproducibility Guide (`REPRODUCE.md`)](../REPRODUCE.md)

---

Every entity (customer, building, sensor, company) is described by one or more time series channels. `distfuse` partitions entities into classes of similar temporal shape while explicitly separating entities that belong to no coherent class. Every entity receives a **three-valued label**:

| Label | Meaning |
|---|---|
| `k >= 0` | Assigned cluster |
| `-1` | **Background** — entity without coherent cluster behavior |
| `-2` | **Abstain ("do not know")** — not confirmed as background, yet insufficient consensus to assign a cluster |

```python
from distfuse import DistLagFuse, evaluate
from distfuse.datasets import make_scaling

X, y = make_scaling(2, "shared", 202609701, 40)  # (960, 500, 2): 20 classes x 40 + 160 background (-1)
est = DistLagFuse(min_cluster_size="auto", min_samples="auto").fit(X)
print(est.n_clusters_, est.n_background_, est.n_abstain_)
print(evaluate(y, est.labels_))
```

## Contents

1. [When to Use DistFuse](#1-when-to-use-distfuse)
2. [How the Method Works](#2-how-the-method-works)
3. [Installation, Submodules & Three-Valued Metrics](#3-installation-submodules--three-valued-metrics)
4. [Data Formats & Preprocessing](#4-data-formats--preprocessing)
5. [Distances API](#5-distances-api)
6. [Clusterers: Parameters & Fitted Attributes](#6-clusterers-parameters--fitted-attributes)
7. [`scikit-learn` Pipelines, `GridSearchCV` & `DistanceMatrices`](#7-scikit-learn-pipelines-gridsearchcv--distancematrices)
8. [Feature Extractors for Supervised / Standard Models](#8-feature-extractors-for-supervised--standard-models)
9. [Tuning & Stage-1 Auto-Calibration (`PLSCAN` + `min_ms`)](#9-tuning--stage-1-auto-calibration-plscan--min_ms)
10. [Tests, Version History & Caveats](#10-tests-version-history--caveats)

---

## 1. When to Use DistFuse

**Target problem:** Panels of $N$ entities observed over $T$ timestamps and $D$ channels ($T \approx 50\text{--}2000$), where entity scales vary by orders of magnitude, the number of clusters $K$ is unknown, same-shape series may be shifted in time, and a substantial fraction of entities is background noise without coherent cluster membership.

| Requirement | Mechanism in `distfuse` |
|---|---|
| Scale invariance (shape matters, not amplitude) | Per-series percentile scaling + `log1p`, rank correlation, normalized scattering/ordinal embeddings, and ECDF pair ranks |
| Tolerance to temporal shifts / phase jitter | Lag-tolerant Spearman in Stage 2 (`lag="auto"` or label-free `lag="auto_tune"`; optionally also in Stage 1) |
| Unknown $K$ and explicit background separation | Density-based HDBSCAN + label-free PLSCAN persistence auto-calibration; background is density noise |
| Signal visible in only a subset of channels | Per-view LR unanimity rule and `DistLabelLagFuse` inspect every channel independently |
| Honest abstention over forced misassignment | Label `-2` when an entity is not background but lacks core voting consensus |

### Choosing a Configuration

| Scenario | Recommended Configuration |
|---|---|
| General-purpose panel with unknown $K$ and potential background (frozen paper default) | `DistLagFuse(min_cluster_size="auto", min_samples="auto")` |
| Fixed synthetic defaults (bit-exact `0.3.0` / `0.4.0` compatibility) | `DistLagFuse()` (`min_cluster_size=30, min_samples=10, background_rule="LR"`) |
| Conservative auto-calibration against over-fragmentation | `DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="size")` |
| Clean panel with no background (every entity needs a cluster) | `DistLagFuse(min_cluster_size="auto", min_samples="auto", background_rule=None, noise="assign")` |
| Synchronization / returns (e.g. financial sectors) | `DistLagFuse(distance=FusedDistance(weights={"sc": 0, "ord": 0}), stage2=SpearmanDistance(lag="auto", denoise_window=1, preprocess=None), min_cluster_size="auto", min_samples="auto")` |
| Unknown temporal shift scale inside Stage-1 groups | `DistLagFuse(min_cluster_size="auto", min_samples="auto", stage2=SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None))` |
| Many channels & hundreds of combinatorial classes (`HIST-3D`) | `DistLabelLagFuse(min_cluster_size="auto", min_samples="auto")` |
| Explicit `-1` background required rather than `-2` abstention | `DistLagFuse(..., background_rule="L")` |

---

## 2. How the Method Works

```text
Panel X: (N, T, D)
 │
 ├─ Stage 1   Per channel: Spearman (sp), 1st-order Scattering (sc), Ordinal patterns (ord)
 │            → ECDF pair ranks → weighted channel mix (1 : 2 : 1) → channel average → fused N×N matrix
 │            → HDBSCAN (eom), optionally auto-calibrated via PLSCAN → coarse groups + noise (S1)
 │
 ├─ Stage 2   Inside each coarse group: median filter (window=7) + lag-tolerant Spearman (±L)
 │            → leaf-HDBSCAN grid plateau (ARI >= 0.8) → permutation-null gate → k-nearest core voting (conf=0.8)
 │            → refined classes (k >= 0) + abstention (-2, source S3)
 │
 └─ BG Rule   Per-view Stage-1 HDBSCAN/PLSCAN (with min_ms floor for D >= 2 under PLSCAN)
              → unanimous noise across all views → forced to background -1 (rule L, source N1)
              → fused-only noise NOT confirmed as unanimous noise → converted to abstain -2 (rule R, source N2)
```

### 2.1 Stage 1 Components (Three Views of Each Channel)

| Key | Class | Definition | Captures | Blind To |
|---|---|---|---|---|
| `sp` | `SpearmanDistance()` | $(1 - \rho)/2$, where $\rho$ is Spearman rank correlation | Positional shape alignment; invariant to scale and strictly monotone transforms | Phase/time shifts (unless `lag` is set) |
| `sc` | `ScatteringDistance()` | First-order wavelet scattering (`kymatio`, $J = \min(7, \lfloor \log_2 T \rfloor - 1)$, $Q=4$), time-averaged, `log1p`, per-order z-normalized across the panel; cosine distance $1 - \cos$ | Multi-scale oscillatory / spectral texture | Exact timing of events (time-averaged) |
| `ord` | `OrdinalDistance()` | Square-root frequencies of the 6 length-3 Bandt–Pompe ordinal patterns $(x[t], x[t+\tau], x[t+2\tau])$ at lags $\tau \in (1, 4, 16)$; cosine distance $1 - \cos$ | Local monotonicity, turning points, structural signal vs. noise | Amplitude and level |

**Preprocessing** (`preprocess="log"` by default for `SpearmanDistance` and `ScatteringDistance`): divides each series by $|q_{80}|$ (or $|\max|$ if $\max \le 0$; zeros replaced by $10^{-8}$), then applies $\log(1 + v - \min(v) + 10^{-8})$. This removes scale and compresses spikes. `OrdinalDistance` uses raw series because ordinal patterns are already invariant to strictly increasing transforms. `preprocess="legacy"` preserves the signed divisor from historical notebooks solely for bit-exact equivalence tests.

### 2.2 ECDF Pair-Rank Fusion

Because `sp` $\in [0, 1]$, `sc` $\in [0, 2]$, and `ord` $\in [0, 1]$ have incompatible distributions, each component matrix is converted to **ECDF pair ranks**: each off-diagonal pairwise distance is replaced by its average rank among all $m = N(N-1)/2$ pairs divided by $m + 1$ (non-finite distances from constant series are placed farthest). Every component is then uniformly distributed on $(0, 1)$, making the fusion weights `sp : sc : ord = 1 : 2 : 1` directly meaningful.

- For $N \le$ `exact_max_n` (`10000`), pair ranks are computed **exactly** in `float64`.
- For $N >$ `exact_max_n`, ECDF knots are estimated from a random sample of 4,000,000 pairs (`seed=12345`) and interpolated in `float32`.
- Large $N \times N$ matrices are stored on disk via `np.memmap` in a temporary scratch directory (`scratch_dir`) and processed in row blocks.

### 2.3 Stage 1: HDBSCAN & PLSCAN Persistence Auto-Calibration

Stage 1 clusters the fused $N \times N$ matrix with HDBSCAN (`stage1_method="eom"` by default; `"leaf"` supported). Fixed defaults are `min_cluster_size=30, min_samples=10`. Passing `min_cluster_size="auto", min_samples="auto"` enables **PLSCAN** (*Persistent Multiscale Density-based Clustering*, Bot, McInnes, Aerts, 2025; package `fast-plscan>=0.2`) directly over the mutual-reachability minimum spanning tree:

- **`persistence_measure="distance"` (default):** measures cluster persistence by distance-span across the linkage tree (treats small and large dense modes equally; `min_samples=3` on the fused matrix).
- **`persistence_measure="size"` (option, or shorthand `min_cluster_size="size", min_samples="size"`):** weights persistence by cluster size (conservative against fragmentation; `min_samples=5` on the fused matrix).
- **`"a5m"`:** legacy Round-2 plateau + permutation-null selector retained for backward compatibility.

On `scikit-learn==1.8.0`, Stage 1 uses disk-backed mutual reachability and internal sklearn tree extraction (matching reference tests bit-for-bit). On other `scikit-learn` versions, it falls back to in-memory `HDBSCAN(metric="precomputed", copy=True)` with a `RuntimeWarning`.

### 2.4 Stage 2: Lag-Tolerant Refinement & `lag="auto_tune"`

Inside each Stage-1 group of size $n \ge 12$ (groups with $n < 12$ stay a single cluster; each group $i$ uses a dedicated RNG `default_rng(100000 + i)`):

1. Computes pairwise distances on raw group series (default `stage2=None` $\equiv$ `SpearmanDistance(lag="auto", denoise_window=7, preprocess=None)` averaged across channels without ECDF). Default cyclic shift tolerance is $L = \max(1, \operatorname{round}(10 \cdot T / 500))$ ($10$ at $T=500$, $40$ at $T=2000$).
2. **Label-free shift selection (`lag="auto_tune"`):** when `stage2=SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=(0, 3, 10, 25))`, candidate lags are scaled proportionally to $T / 500$ and evaluated in a **single cumulative pass** via shifted-rank matrix products `r @ np.roll(r, ±s, axis=1).T` for $s = 0 \dots \max(L)$ (`SpearmanDistance.cumulative_pairwise`). The best candidate lag for each group is chosen without labels by maximizing `silhouette_core * core_frac * log2(K)`.
3. Sweeps a geometric grid of up to 7 `min_cluster_size` values (5 when $n > 3000$) from $\max(5, n // 100)$ to $\max(6, n // 3)$ with `min_samples = max(3, round(log2(n)))` and HDBSCAN `"leaf"`, picking the midpoint of the longest plateau with adjacent core-ARI $\ge 0.8$.
4. **Permutation-null gate:** shuffles upper-triangle distances 9 times (5 when $n > 3000$). The split is accepted only if it yields $\ge 2$ clusters and a higher core fraction than the maximum across shuffled matrices with $\ge 2$ clusters; otherwise the group remains intact.
5. **Core voting & abstention:** non-core entities vote using their $k \in \{5, 10, 15, 25, 40\}$ nearest core neighbors ($k$ tuned by holding out 20% of cores; defaults to $k=15$ if fewer than 25 cores). An entity receives the winning cluster if its vote share is $\ge \text{conf}$ (`0.8`); otherwise it abstains (`-2`, `source_="S3"`).
6. Groups larger than `stage2_max_group=8000` are split on an 8,000-entity subsample and the remainder is labeled by core voting.

### 2.5 Background Unanimity Rule (`"LR"`) & Per-View `min_ms` Scaling

Averaging distances across $D$ channels can pull background entities into fused clusters (high-dimensional background collapse) or make a single-channel signal look noisy in the fused average. The background rule runs Stage 1 independently on each view (channel by default) and flags an entity as **unanimous noise** iff it is noise in **every** view:

| `background_rule` | Effect | Alters cluster assignments? |
|---|---|---|
| `"L"` | Unanimous noise assigned to a class or abstention becomes background `-1` (`source_="N1"`) | Yes |
| `"R"` | Fused Stage-1 noise **not** confirmed as unanimous noise becomes abstain `-2` (`source_="N2"`) | No (`-1 -> -2` only) |
| `"LR"` (default) | Both `L` and `R` | Yes |
| `None` | Disabled (per-view matrices are not built) | — |

**Per-view `min_ms` scaling (`distfuse/cluster/models.py`):** Under PLSCAN auto-calibration (`min_cluster_size="auto"` etc.), if `background_min_cluster_size`/`background_min_samples` are left at `(30, 10)`, `(None, None)`, or `"auto"`, each view runs independent PLSCAN with the same `persistence_measure`. For $D \ge 2$ views, each view enforces a lower floor on `min_samples`:

$$\text{min\_ms}(N, D) = \begin{cases} \text{None}, & D \le 1, \\ \max\!\bigl(3,\; \min(10,\; \operatorname{round}(\log_2 \max(8, N)))\bigr), & D \ge 2. \end{cases}$$

This compensates for the exponential $p^D$ decay in per-channel noise unanimity as $D$ grows. Per-view diagnostics are stored in `est.background_auto_`.

### 2.6 Rejection Sources (`source_`), `partition_`, `noise="assign"` & `DistLabelLagFuse`

Every unassigned entity records its exact reason in `est.source_` (`""` for assigned entities):

| `source_` | Cause | `labels_` |
|---|---|---|
| `S1` | Stage-1 noise on fused matrix | `-1` |
| `S3` | Stage-2 non-core entity below `conf` vote threshold | `-2` |
| `N1` | Rule `L`: unanimous noise across all views | `-1` |
| `N2` | Rule `R`: fused noise not confirmed as unanimous across views | `-2` |
| `C1` | `DistLabelLagFuse`: Stage-1 noise in every view | `-1` |
| `CX` | `DistLabelLagFuse`: unsupported tuple or repair cost $> \text{reject}$ | `-2` |

- `partition_` stores the same clustering with all unassigned entities collapsed to `-1`.
- `noise="assign"` (requires `background_rule=None`) assigns every unassigned entity to the majority class among its 15 nearest labeled entities in the Stage-1 matrix (recommended for clean panels without background).
- `DistLabelLagFuse` runs full Stage 1 + Stage 2 per view independently, collects supported label tuples (`count >= min_support=5`), and repairs rare tuples with at least one view label to the nearest supported tuple by minimizing view mismatches and normalized cluster distance (rejecting if repair cost $> \text{reject}=1.0$, unless `noise="assign"`).

---

## 3. Installation, Submodules & Three-Valued Metrics

```bash
pip install .                 # core package
pip install -e ".[test]"      # with pytest
pip install -e ".[bench,test]"  # with benchmark baselines & notebooks
```

**Core dependencies (`pyproject.toml`):** Python `>=3.10`, `numpy>=1.26`, `scipy>=1.11`, `pandas>=2.1`, `scikit-learn>=1.3`, `kymatio>=0.3`, `threadpoolctl>=3.1`, `fast-plscan>=0.2`. Bit-exact SHA-256 reference tests are validated on `scikit-learn==1.8.0`, `numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.0.3`.

### Submodules

| Module | Exports |
|---|---|
| `distfuse.preprocessing` | `PanelPreprocessor`, `SeriesTransformer`, `PanelToWide`, `to_wide`, `from_wide`, `aggregate_panel`, `check_panel` |
| `distfuse.distances` | `SpearmanDistance`, `ScatteringDistance`, `OrdinalDistance`, `BaseDistance`, `FusedDistance`, `default_components`, `DEFAULT_WEIGHTS`, `ChannelDistance`, `channel_selector`, `DistanceMatrices`, `PanelDistances` |
| `distfuse.cluster` | `DistLagFuse`, `DistLabelLagFuse`, `BaseDistFuse`, `variant_name` |
| `distfuse.features` | `DistanceFeatures`, `ScatteringFeatures`, `OrdinalFeatures` |
| `distfuse.metrics` | `evaluate`, `encode_labels`, `ari_all`, `ari_signal`, `ari_strict`, `pair_f1`, `background_f1` |
| `distfuse.datasets` | `make_hist`, `make_scaling`, `synthetic` |

Top-level imports (`from distfuse import DistLagFuse, DistLabelLagFuse, FusedDistance, evaluate, ...`) re-export the main classes and functions; individual metrics, `DEFAULT_WEIGHTS`, and dataset generators are imported from their submodules.

### Three-Valued Metrics (`distfuse.metrics.evaluate`)

`evaluate(y, labels, mask=None)` takes ground-truth labels `y` (`>= 0` signal classes, `-1` true background) and predicted three-valued `labels` (`>= 0`, `-1`, `-2`):

| Key | Definition |
|---|---|
| `ari_all` | Primary metric with background: ARI over all entities where every true background (`y < 0`) and every unassigned prediction (`labels < 0`) is placed in its own singleton cluster (lumping background into one cluster is penalized) |
| `ari_strict` | Classical ARI where all unassigned predictions (`labels < 0`) are merged into a single `-1` cluster (primary metric on clean panels) |
| `ari_signal` | Singletonized ARI restricted to true signal entities (`y >= 0`); `None` if no background in `y` |
| `pair_f1` | Pairwise F1 over all entities (unassigned entities form no pairs; leaked background forms false-positive pairs) |
| `coverage` | Fraction of true signals assigned to a cluster (`labels[y >= 0] >= 0`) |
| `background_f1` | F1 of explicit background claims (`labels == -1`) against true background (`y < 0`); abstention `-2` is **not** a background claim (`None` if no background) |
| `background_leak` | Fraction of true background erroneously assigned to clusters (`labels[y < 0] >= 0`; `None` if no background) |
| `n_clusters`, `background_share`, `abstain_share`, `n` | Non-empty cluster count, share of `-1`, share of `-2`, and evaluated entity count |

For string or missing metadata labels, use `codes, mask = encode_labels(values)` (missing values become `mask=False`, not background).

---

## 4. Data Formats & Preprocessing

### 4.1 Accepted Inputs

Clusterers and feature extractors accept:
- NumPy `ndarray` of shape `(n_objects, n_timestamps, n_channels)` (or `(n_objects, n_timestamps)` treated as 1 channel), converted to `float32`.
- Wide `pandas.DataFrame` where **all** columns follow `"<channel>__<period>"` (split on the last `__`; channels ordered by first appearance; identical periods across channels). A `DataFrame` without `__` is read as a single channel `(n_objects, n_timestamps, 1)`. Mixing both formats raises `ValueError`.
- `PanelDistances` (precomputed matrices, only with `distance="precomputed"`).

`NaN` and `inf` raise an error. Minimum series length is the maximum across active components: `8` for `SpearmanDistance` and `ScatteringDistance`, and `2 * max(lags) + 2` for `OrdinalDistance` (**`34`** for default `lags=(1, 4, 16)`).

### 4.2 Wide Tables & Event Aggregation

```python
from distfuse import PanelPreprocessor, PanelToWide, SeriesTransformer, aggregate_panel, from_wide, to_wide
from distfuse.datasets import make_scaling

X, y = make_scaling(2, "shared", 202609701, 40)
wide = to_wide(X, channels=["ch_a", "ch_b"])
X_back, ch_names, periods = from_wide(wide)
wide_t = SeriesTransformer({"ch_a": "log1p", "ch_b": "diff"}).fit_transform(wide)
coarse = aggregate_panel(X, 30)  # block sums of 30 steps
```

- **`PanelPreprocessor(entity="entity", time="time", values="value", freq="D", agg="sum", start=None, end=None, max_length=None, fill_value=0.0, drop_constant="any", min_active=None, output="panel")`** converts long event tables into aligned panels or `"wide"` DataFrames (`freq`: `"h"`, `"D"`, `"B"`, `"W"`, `"M"`, `"Q"`; `agg`: `"sum"`, `"mean"`, `"last"`, `"first"`, `"max"`, `"min"`, `"count"`, or per-channel dict; `fill_value`: scalar, `"ffill"`, or per-channel dict). Fitted attributes: `periods_`, `entities_`, `dropped_`.
- **`SeriesTransformer(method)`** supports `None`, `"log1p"`, `"znorm"`, `"diff"`, `"logdiff"`, `"log1pdiff"` (scalar, list by channel index, or dict by channel name/index). Note: DistFuse already removes scale internally; `"diff"`/`"logdiff"` changes the task from levels to increments (and drops the first timestamp across all channels to preserve alignment).

---

## 5. Distances API

```python
from distfuse import DistLagFuse
from distfuse.distances import (
    BaseDistance, ChannelDistance, FusedDistance, OrdinalDistance,
    ScatteringDistance, SpearmanDistance, channel_selector, default_components,
)

# 1. Default 1:2:1 mix on every channel
DistLagFuse()

# 2. Single component on every channel
DistLagFuse(distance=SpearmanDistance(lag=5))

# 3. Custom weights or disabled component (prefer weight=0 over dropping for legacy parity)
DistLagFuse(distance=FusedDistance(default_components(), weights={"sp": 2, "ord": 0}))

# 4. Per-channel / per-view distance specification (ColumnTransformer-style)
dist = ChannelDistance(
    [
        ("signals", FusedDistance(default_components()), ["ch_a", "ch_b"]),
        ("level", SpearmanDistance(lag=5), ["level"]),
    ],
    weights={"ch_a": 1.0, "ch_b": 1.0, "level": 0.5},
)
```

### Component Signatures

- **`SpearmanDistance(lag=None, *, denoise_window=1, preprocess="log", candidate_lags=(0, 3, 10, 25))`**
  - `lag=None`: standard zero-lag Spearman.
  - `lag >= 0` (`int`): cyclic shift-tolerant kernel (`lag=0` uses the shift kernel with normalized ranks and $\rho=0$ on constant series; `lag=True` raises `ValueError`).
  - `lag="auto"`: $\max(1, \operatorname{round}(10 \cdot T / 500))$.
  - `lag="auto_tune"`: Stage-2 label-free lag selection over `candidate_lags` (scaled by $T / 500$) via single-pass `cumulative_pairwise(X)` (`r @ np.roll(r, ±s, axis=1).T`).
  - `resolved_lag(T)` returns the integer shift tolerance for length `T`.
- **`ScatteringDistance(*, preprocess="log", J=None, Q=4)`** — `J=None` resolves to $\min(7, \lfloor \log_2 T \rfloor - 1)$; `embed(X)` returns z-normalized scattering features.
- **`OrdinalDistance(lags=(1, 4, 16), *, flat_bin=False)`** — `flat_bin=True` routes completely flat triples `[a, a, a]` into a 7th bin instead of the ascending pattern `p0` (useful for sparse/zero-inflated counters; explicit opt-in because ECDF ranks shift globally).
- **`FusedDistance(components=None, *, weights=None, sample_size=2000, random_state=0)`** — `default_components()` = `[("sp", SpearmanDistance()), ("sc", ScatteringDistance()), ("ord", OrdinalDistance())]`, `DEFAULT_WEIGHTS = {"sp": 1, "sc": 2, "ord": 1}`. Pass explicit `default_components()` to expose nested `set_params` keys (`sp__lag`, `sc="drop"`).
- **`ChannelDistance(channels=None, *, weights=None, remainder="error", normalize="auto")`** — weights are per channel, views are per entry; supports channel names/indices, slices, boolean masks, `channel_selector(pattern, exclude=...)`, or callables.
- **Custom distances:** subclass `BaseDistance`, implement `pairwise(self, X, Y=None)` on single-channel `(n, T)` arrays (and optionally `fit` and `min_length()`).
- **Stage-1 shift recipe:** pass `distance=FusedDistance([("sp", SpearmanDistance(lag="auto")), ("sc", ScatteringDistance()), ("ord", OrdinalDistance())])` with `background_distance=FusedDistance()` to keep per-view background checks unshifted.

---

## 6. Clusterers: Parameters & Fitted Attributes

### 6.1 `DistLagFuse`

```python
DistLagFuse(
    *,
    distance=None,
    stage2=None,
    background_rule="LR",
    background_distance=None,
    min_cluster_size=30,
    min_samples=10,
    background_min_cluster_size=30,
    background_min_samples=10,
    persistence_measure="distance",
    stage1_method="eom",
    conf=0.8,
    noise="background",
    exact_max_n=10000,
    stage2_max_group=8000,
    blas_threads=1,
    scratch_dir=None,
    verbose=False,
)
```

| Parameter | Default | Description |
|---|---|---|
| `distance` | `None` | Stage-1 distance (`None` $\to$ `FusedDistance()` per channel), `BaseDistance`, `FusedDistance`, `ChannelDistance`, or `"precomputed"` (`PanelDistances`). |
| `stage2` | `None` | Stage-2 per-group distance (`None` $\to$ `SpearmanDistance(lag="auto", denoise_window=7, preprocess=None)` averaged over channels). Cannot be `"precomputed"`. |
| `background_rule` | `"LR"` | `"LR"`, `"L"`, `"R"`, or `None` (must be `None` when `noise="assign"`). |
| `background_distance` | `None` | Optional alternate views for the background rule (cannot be used with `background_rule=None` or `distance="precomputed"`). |
| `min_cluster_size`, `min_samples` | `30, 10` | Stage-1 HDBSCAN thresholds, or matching auto-mode pair `("auto", "auto")`, `("distance", "distance")`, `("size", "size")`, `("a5m", "a5m")`. |
| `background_min_cluster_size`, `background_min_samples` | `30, 10` | Per-view background rule thresholds. Under PLSCAN Stage-1 mode, leaving `(30, 10)`, `(None, None)`, or `"auto"` triggers independent per-view PLSCAN with `min_ms` scaling for $D \ge 2$. |
| `persistence_measure` | `"distance"` | PLSCAN persistence objective: `"distance"` (default) or `"size"`. |
| `stage1_method` | `"eom"` | HDBSCAN cluster selection method: `"eom"` or `"leaf"`. |
| `conf` | `0.8` | Minimum core-neighbor vote share in Stage 2; lower share yields abstention (`-2`). |
| `noise` | `"background"` | `"background"` (three-valued output) or `"assign"` (assign unassigned entities via 15-NN majority in Stage-1 matrix; requires `background_rule=None`). |
| `exact_max_n` | `10000` | Exact `float64` ECDF up to `exact_max_n`; sampled 4M-pair `float32` ECDF above. |
| `stage2_max_group` | `8000` | Subsample cap for huge Stage-1 groups (remainder assigned by core voting). |
| `blas_threads` | `1` | Thread cap inside `fit` via `threadpoolctl` (`None` disables capping; reference hashes use `1`). |
| `scratch_dir` | `None` | Directory for temporary `np.memmap` $N \times N$ matrices (approx. $64\,N^2$ bytes peak). |
| `verbose` | `False` | Print cluster/background/abstain counts and stage timings after `fit`. |

### 6.2 `DistLabelLagFuse`

```python
DistLabelLagFuse(
    *,
    distance=None,
    stage2=None,
    min_cluster_size=30,
    min_samples=10,
    persistence_measure="distance",
    min_support=5,
    reject=1.0,
    stage1_method="eom",
    conf=0.8,
    noise="background",
    exact_max_n=10000,
    stage2_max_group=8000,
    blas_threads=1,
    scratch_dir=None,
    verbose=False,
)
```

Runs full Stage 1 + Stage 2 per view independently (`min_cluster_size="auto", min_samples="auto"` calibrates each view independently), retains label tuples supported by at least `min_support` entities, and repairs rare tuples up to normalized cost `reject` (ignored when `noise="assign"`). Neither clusterer implements `predict` (transductive clustering); for out-of-sample scoring, use feature extractors in Section 8.

### 6.3 Key Fitted Attributes

| Attribute | `DistLagFuse` | `DistLabelLagFuse` | Description |
|---|---|---|---|
| `labels_` | Yes | Yes | Three-valued labels (`k >= 0`, `-1` background, `-2` abstain) |
| `partition_` | Yes | Yes | Same clusters with all unassigned collapsed to `-1` |
| `source_` | Yes | Yes | Rejection provenance (`""`, `S1`, `S3`, `N1`, `N2`, `C1`, `CX`) |
| `stage1_labels_`, `max_group_` | Yes | — | Coarse Stage-1 labels and largest group size |
| `view_names_`, `view_stage1_labels_` | Yes | Yes | View names and `(n, n_views)` Stage-1 labels per view |
| `view_labels_`, `tuples_` | — | Yes | Per-view final labels and `(n_clusters, n_views)` supported tuples |
| `n_clusters_`, `n_background_`, `n_abstain_` | Yes | Yes | Counts of clusters, `-1`, and `-2` |
| `min_cluster_size_`, `min_samples_` | `int` | `ndarray (n_views,)` | Resolved Stage-1 thresholds |
| `background_min_cluster_size_`, `background_min_samples_` | `int` or `None` | — | Resolved background-rule thresholds (median across views under per-view PLSCAN) |
| `stage1_auto_` | `dict` or `None` | `list[dict]` or `None` | Auto-calibration diagnostics |
| `background_auto_` | `list[dict]` or `None` | — | Per-view PLSCAN diagnostics for background rule |
| `timings_`, `variant_name_` | Yes | Yes | Stage wall-time breakdown (seconds) and canonical variant descriptor |

---

## 7. `scikit-learn` Pipelines, `GridSearchCV` & `DistanceMatrices`

Both clusterers follow `BaseEstimator` + `ClusterMixin` (`get_params` / `set_params` / `fit_predict`). For transductive `GridSearchCV`, evaluate on the same rows (`cv=[(idx, idx)], refit=False`) using `evaluate(y, est[-1].labels_)["ari_all"]`.

When sweeping Stage-1 thresholds, `background_rule`, `conf`, `noise`, or `stage2`, compute Stage-1 distance matrices **once** via `DistanceMatrices` and reuse the `PanelDistances` context manager:

```python
from distfuse import DistLabelLagFuse, DistLagFuse, evaluate
from distfuse.datasets import make_scaling
from distfuse.distances import DistanceMatrices

X, y = make_scaling(2, "shared", 202609701, 40)
with DistanceMatrices(views=True).fit_transform(X) as m:
    dlf = DistLabelLagFuse(distance="precomputed", min_cluster_size="auto", min_samples="auto").fit(m)
    for pm in ("distance", "size"):
        est = DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure=pm,
        ).fit(m)
        print(pm, est.n_clusters_, round(evaluate(y, est.labels_)["ari_all"], 3))
```

`DistanceMatrices(distance=None, *, background_distance=None, fused=True, views=False, exact_max_n=10000, blas_threads=1, scratch_dir=None)` supports `Pipeline(memory=...)` caching and releases scratch memmaps on `close()` / context exit.

---

## 8. Feature Extractors for Supervised / Standard Models

Unlike the transductive clusterers, `distfuse.features` provides inductive `fit` / `transform` transformers compatible with `ColumnTransformer`, `cross_val_score`, `GridSearchCV`, and `.set_output(transform="pandas")` (they never use `y`):

| Class | Learned in `fit` | Output of `transform` |
|---|---|---|
| `ScatteringFeatures(*, preprocess="log", J=None, Q=4)` | Per-coefficient mean & std | Multi-scale z-normalized wavelet scattering features (`<ch>_sc0_0`, `<ch>_sc1_<i>`) |
| `OrdinalFeatures(lags=(1, 4, 16), *, flat_bin=False)` | Valid lags for series length `T` | Unit-norm square-root Bandt–Pompe frequencies (`<ch>_ord_l<tau>_p<0..5>`) |
| `DistanceFeatures(distance=None, *, references=32, sample_size=2000, random_state=0)` | Distance state, ECDF rank knots, and reference series | ECDF-ranked distances in $(0, 1)$ to each reference (`ref<i>`, `class<k>`, or custom names) |

`references` in `DistanceFeatures` accepts:
- `int` (default `32`): nested PAM-BUILD medoids of the training sample;
- a clusterer instance (e.g. `DistLagFuse(...)`): fits on training rows and uses each discovered cluster's medoid (`class<k>`);
- a `DataFrame`, `dict[str, ndarray]`, or `ndarray` of explicit prototype entities or synthetic reference shapes.

> **Caveat:** `transform` currently requires at least 2 rows (duplicate a single row if scoring one entity), and expects identical series length `T` and column order as `fit`.

---

## 9. Tuning & Stage-1 Auto-Calibration (`PLSCAN` + `min_ms`)

Recommended tuning order:

1. **Grid & window (`PanelPreprocessor`):** choose `freq` and horizon matching the domain signal.
2. **Levels vs. increments & component mix:** use `FusedDistance()` (`1:2:1`) for shape clustering; switch to `FusedDistance(weights={"sc": 0, "ord": 0})` + `stage2=SpearmanDistance(lag="auto", denoise_window=1, preprocess=None)` for pure co-movement / return panels (e.g., S&P 500 sectors). Check per-channel agreement via `est.view_stage1_labels_` and drop pure distractor channels from both Stage 1 and Stage 2.
3. **Stage-1 thresholds:** start with label-free `min_cluster_size="auto", min_samples="auto"` (`persistence_measure="distance"`). In the `dev` auto-calibration study (`plscan_vs_dbcv_disco`, 190 datasets), `PLSCAN(dist) + min_ms` achieved median Primary ARI `0.949` (`0.5%` catastrophic failure rate) in `0.46 s` median selector time (`7.9×` faster than `A5m`), and `min_ms` per-view scaling raised median BG F$_1$ from `0.632` to `0.889` while reducing leak from `0.200` to `0.062`. Use `persistence_measure="size"` when preferring conservative cluster granularity.
4. **Background vs. clean regime:** keep `background_rule="LR", noise="background"` whenever background entities may exist; use `background_rule=None, noise="assign"` on guaranteed clean panels.
5. **Stage-2 shift tolerance:** default `lag="auto"` works across broad horizons; pass `stage2=SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None)` when shift magnitude is unknown (single-pass cumulative rank-roll products, no FFT approximation). Reduce `denoise_window` if sparse series become constant after median filtering.
6. **Resources:** `exact_max_n` (`10000`), `stage2_max_group` (`8000`), `blas_threads` (`1`), and `scratch_dir`.

---

## 10. Tests, Version History & Caveats

### Running the Test Suite

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    pytest distfuse/tests

# Include slow HIST-2D (N=8800) bit-exact equivalence check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    DISTFUSE_SLOW=1 pytest distfuse/tests/test_equivalence.py
```

The test suite covers API/sklearn compliance (`test_api.py`), channels (`test_channels.py`), distances & caching (`test_distances.py`), feature extractors (`test_features.py`), preprocessing (`test_preprocessing.py`), PLSCAN / `a5m` / `auto_tune` (`test_stage1_auto.py`), `0.2.0` compatibility (`test_v020.py`), and bit-exact SHA-256 label parity against original notebooks (`test_equivalence.py`).

### Version Highlights (`0.4.1` / `0.4.0` / `0.3.0`)

- **`0.4.1` (frozen tag `v0.4.1-paper-freeze` = commit `c384a42`):** arXiv v1 release freeze with standardized benchmark/protocol support (`[project.optional-dependencies].bench`), verified PLSCAN distance default + per-view `min_ms` scaling + Stage-2 `lag="auto_tune"`.
- **`0.4.0`:** introduced PLSCAN persistence Stage-1 auto-calibration (`fast-plscan>=0.2`), `persistence_measure="distance"|"size"`, independent per-view PLSCAN with `min_ms = max(3, min(10, round(log2(max(8, N)))))` for $D \ge 2$, and single-pass `SpearmanDistance(lag="auto_tune")` (`cumulative_pairwise`). Default fixed `30/10` + `lag="auto"` behavior remains bit-exact with `0.3.0`.
- **`0.3.0`:** modularized `scikit-learn` API (`FusedDistance`, `ChannelDistance`, `DistanceMatrices`, `PanelDistances`, wide `"channel__period"` DataFrames, `DistanceFeatures`/`ScatteringFeatures`/`OrdinalFeatures`, `OrdinalDistance(flat_bin=True)`).

### Known Limitations & Caveats

- **Package defaults vs. legacy notebooks:** `DistLagFuse()` uses `preprocess="log"` and `background_rule="LR"`; bit-exact legacy notebook parity requires `preprocess="legacy"`, `scikit-learn==1.8.0`, and `blas_threads=1` (details in [`distfuse/README.md`](README.md#10-воспроизведение-исходных-методов)).
- **Background thresholds do not follow numeric `min_*`:** passing numeric `min_cluster_size=15, min_samples=5` keeps `background_min_cluster_size=30, background_min_samples=10` unless explicitly set to `None` or matching values (whereas PLSCAN `"auto"` automatically applies per-view PLSCAN with `min_ms` scaling).
- **`lag=0` vs. `lag=None`:** `None` runs standard Spearman; `0` runs the shift kernel (with $\rho=0$ for constant series).
- **Cyclic shift assumption:** lag-tolerant Spearman wraps series cyclically (`np.roll`); on strong monotonic trends, wrap-around boundary mismatch grows linearly with $s/T$.
- **Univariate ($D=1$) + background boundary:** on `UCR_HOLDOUT3` ($D=1$, +30% BG), `DISCO+LR` outperformed frozen `PLSCAN(dist)+LR` (see [`README.md`](../README.md) and `experiments/autocalibration/holdout3_verification/`).
- **Constant / sparse series:** remove constant channels beforehand via `PanelPreprocessor(drop_constant="any")`; for sparse series with isolated spikes, reduce `denoise_window` in `stage2` and test `OrdinalDistance(flat_bin=True)`.
- **Scratch disk:** Stage-1 $N \times N$ memmaps require roughly $64\,N^2$ bytes ($\approx 6.4\text{ GB}$ at $N=10{,}000$); point `scratch_dir` to fast local storage with sufficient free space.
