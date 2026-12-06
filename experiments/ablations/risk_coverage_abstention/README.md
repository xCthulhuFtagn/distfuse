# Кривые риск–покрытие, воздержание бейзлайнов и 3-значная декомпозиция (`risk_coverage_abstention`)

| Поле | Значение |
|---|---|
| **Статус** | `done` |
| **Дата** | `2026-11-21` |
| **Версия `distfuse`** | `0.4.1` |
| **Сплит / утечка** | `dev` (`SYNTH_DEV_SEEDS`) + `public` (`UEA + 30% OOD`, `INJECTION_SEEDS_PUBLIC`); `holdout3` не использовался |
| **Связанный шаг плана** | `docs/arxiv-v1-plan.md` → Шаг `2.5` |
| **Демо-ноутбук** | [`demo.ipynb`](demo.ipynb) |
| **Скрипт полного прогона** | [`run.py`](run.py) |
| **Время расчёта** | `~110.9 с` (`outer_workers=4`, `BLAS/OMP/Numba=1`) |

---

## 1. Цель и гипотеза

Эксперимент исследует селективное качество (`risk–coverage`) трёхзначного выхода `DistFuse` (`k >= 0` — класс, `-1` — фон, `-2` — воздержание) в сравнении с селективным воздержанием бейзлайнов и проверяет вклад разделения `-1` vs `-2` через диагностику `est.source_`.

**Гипотезы:**
1. Замороженный дефолт `DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="distance")` при варьировании порога `conf` достигает существенно более низкого `AURC` (риск `1 - ARI_signal_assigned` / `1 - Pair-F1_assigned` по покрытию), чем `kmeans_znorm` (отсечение по квантилям уверенности) и `catch22_hdbscan` (порог по `probabilities_`).
2. Разделение `-1` (`S1`/`N1`/`C1`) и `-2` (`S3`/`N2`/`CX`) защищает чистоту назначенных кластеров: принудительное назначение `-2` в ближайший кластер снижает `ARI_signal_assigned` и увеличивает утечку фона (`background_leak`), тогда как сохранение `-2` (или слияние `-2 -> -1`) удерживает точность разбиения.

---

## 2. Данные и протокол

- **Данные:**
  - **Синтетика с фоном (`SYNTH_DEV_SEEDS = 202611001..202611005`):** `HIST-1D`, `scaling_2_shared` (`make_scaling(2, "shared", seed, 40)`), `scaling_8_shared` (`make_scaling(8, "shared", seed, 40)`), `imbalance_20_1` (10 классов `[10..200]` + 20% фона, `D=2, T=500`, `PROTOCOL.md` §5.2).
  - **4 публичных набора UEA + 30% OOD-фона (`INJECTION_SEEDS_PUBLIC = [101, 202, 303]`):** `BasicMotions`, `Libras`, `Handwriting`, `ArticularyWordRecognition`.
  - Итого: `32` пары `(dataset, seed)`, `896` строк развёртки по порогам.
- **Сравниваемые методы (все в режиме `unknown_k`, без использования меток):**
  - `DistLagFuse`: `min_cluster_size="auto"`, `min_samples="auto"`, `persistence_measure="distance"`, `background_rule="LR"`, `noise="background"`, развёртка `conf in {0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}`.
  - `DistLabelLagFuse`: `min_cluster_size="auto"`, `min_samples="auto"`, `persistence_measure="distance"`, `min_support=5`, `conf=0.8`, `noise="background"`, развёртка `reject in {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}`.
  - `kmeans_znorm` (`unknown_k`): квантили воздержания по `confidence_scores` в `{0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5}`.
  - `catch22_hdbscan` (`noise_mode="background"`): пороги `probabilities_ < tau` в `{0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99}`.
- **Метрики:** `ARI_signal_assigned` (ARI на `y >= 0 & labels >= 0`), `Pair-F1_assigned` (`pair_f1` на `labels >= 0`), `ari_all`, `coverage`, `background_f1`, `background_leak`, `abstain_share`, нормированный `AURC_norm` на интервале `[cov_min, cov_max]`.
- **Декомпозиция 3-значного vs 2-значного выхода:** сравнение на дефолтах (`DistLagFuse conf=0.8`, `DistLabelLagFuse reject=1.0`) исходного `3valued` (`k/-1/-2`), `2valued_merge_bg` (`-2 -> -1`) и `2valued_assign_abstain` (`-2 -> nearest k`).

---

## 3. Ключевые результаты

### 3.1. AURC / Selective AUC по сплитам (медиана по датасетам; ниже = лучше)

Источник: [`results/metrics.json`](results/metrics.json), [`results/aurc_summary.csv`](results/aurc_summary.csv), [`results/figures/risk_coverage_synthetic.png`](results/figures/risk_coverage_synthetic.png), [`results/figures/risk_coverage_uea.png`](results/figures/risk_coverage_uea.png).

| Сплит | Метод | `AURC_norm (1 - ARI_sig_ass)` | `AURC_norm (1 - Pair-F1_ass)` | Интервал покрытия `[cov_min, cov_max]` |
|---|---|---:|---:|---:|
| `synthetic` | `distlagfuse` | **0.0004** | 0.0106 | `[0.9986, 0.9994]` |
| `synthetic` | `distlabellagfuse` | 0.0039 | **0.0032** | `[0.9614, 0.9994]` |
| `synthetic` | `kmeans_znorm` | 0.3147 | 0.3163 | `[0.5950, 1.0000]` |
| `synthetic` | `catch22_hdbscan` | 0.7007 | 0.6404 | `[0.1569, 0.7094]` |
| `uea_bg` | `distlagfuse` | **0.2257** | **0.7483** | `[0.7778, 0.8041]` |
| `uea_bg` | `kmeans_znorm` | 0.6472 | 0.7824 | `[0.3944, 1.0000]` |
| `uea_bg` | `catch22_hdbscan` | 0.7470 | 0.8039 | `[0.2358, 0.7562]` |
| `uea_bg` | `distlabellagfuse` | 0.8620 | 0.8230 | `[0.5452, 0.9090]` |

### 3.2. 3-значный выход (`k / -1 / -2`) vs схлопнутый 2-значный

Источник: [`results/three_vs_two.csv`](results/three_vs_two.csv), [`results/figures/three_vs_two_valued.png`](results/figures/three_vs_two_valued.png).

| Сплит | Метод | Вариант | `background_f1` | `ari_signal_assigned` | `ari_all` | `background_leak` | `coverage` |
|---|---|---|---:|---:|---:|---:|---:|
| `synthetic` | `distlagfuse` | `3valued` | 0.9004 | 0.9996 | 0.9903 | 0.0923 | 0.9994 |
| `synthetic` | `distlagfuse` | `2valued_merge_bg` | **0.9296** | 0.9996 | 0.9903 | 0.0923 | 0.9994 |
| `synthetic` | `distlagfuse` | `2valued_assign_abstain` | 0.9004 | 0.9996 | 0.9741 | 0.1720 | 1.0000 |
| `synthetic` | `distlabellagfuse` | `3valued` | 0.7442 | 0.9958 | 0.9880 | 0.0000 | 0.9889 |
| `synthetic` | `distlabellagfuse` | `2valued_merge_bg` | **0.9766** | 0.9958 | 0.9880 | 0.0000 | 0.9889 |
| `synthetic` | `distlabellagfuse` | `2valued_assign_abstain` | 0.7442 | 0.9929 | 0.8986 | 0.3979 | 1.0000 |
| `uea_bg` | `distlagfuse` | `3valued` | 0.0353 | **0.7888** | 0.2002 | **0.9310** | 0.7597 |
| `uea_bg` | `distlagfuse` | `2valued_merge_bg` | **0.0945** | **0.7888** | 0.2002 | **0.9310** | 0.7597 |
| `uea_bg` | `distlagfuse` | `2valued_assign_abstain` | 0.0353 | 0.6774 | 0.2344 | 0.9789 | 0.9319 |
| `uea_bg` | `distlabellagfuse` | `3valued` | 0.0160 | **0.3793** | 0.0592 | **0.9370** | 0.5201 |
| `uea_bg` | `distlabellagfuse` | `2valued_merge_bg` | **0.0394** | **0.3793** | 0.0592 | **0.9370** | 0.5201 |
| `uea_bg` | `distlabellagfuse` | `2valued_assign_abstain` | 0.0160 | 0.0314 | 0.0423 | 0.9919 | 1.0000 |

### 3.3. Декомпозиция источников отказа `est.source_`

Источник: [`results/source_decomposition.csv`](results/source_decomposition.csv), [`results/figures/source_decomposition.png`](results/figures/source_decomposition.png).

- **`synthetic` (`DistLagFuse`):** `N1` — 748 объектов (746 истинного фона, всего **2** сигнала; точность 99.7%), `S1` — 4767 (4327 фона, 440 сигнала), `S3` — 187 (125 фона, 62 сигнала), `N2` — 145 (141 фона, 4 сигнала).
- **`synthetic` (`DistLabelLagFuse`):** `C1` — 4668 (4228 фона, 440 сигнала), `CX` — 1568 (1414 фона, 154 сигнала).
- **`uea_bg` (`DistLagFuse`):** `N1` — 102 (26 фона, 76 сигнала), `S1` — 146 (22 фона, 124 сигнала), `N2` — 414 (16 фона, **398** сигнала), `S3` — 342 (98 фона, 244 сигнала).
- **`uea_bg` (`DistLabelLagFuse`):** `C1` — 141 (41 фона, 100 сигнала), `CX` — 2319 (161 фона, **2158** сигнала).

---

## 4. Выводы и ограничения

**Что подтвердилось:**
- `DistLagFuse` с замороженным PLSCAN-дефолтом даёт минимальный риск по покрытию среди всех методов: `AURC_norm (1 - ARI_signal_assigned) = 0.0004` на синтетике (против `0.3147` у `kmeans_znorm` и `0.7007` у `catch22_hdbscan`) и `0.2257` на `UEA + 30% OOD` (против `0.6472` у `kmeans_znorm` и `0.7470` у `catch22_hdbscan`).
- Принудительное назначение воздержавшихся объектов `-2` в ближайший кластер (`2valued_assign_abstain`) резко ухудшает чистоту на `UEA + OOD`: `ARI_signal_assigned` падает с `0.7888` до `0.6774` у `DistLagFuse` и с `0.3793` до `0.0314` у `DistLabelLagFuse`, а `background_leak` растёт до `0.9789` и `0.9919`.
- На синтетике отказ `N1` почти безошибочен (99.7% истинный фон), а слияние `-2 -> -1` (`2valued_merge_bg`) повышает `background_f1` с `0.9004` до `0.9296` (`DistLagFuse`) и с `0.7442` до `0.9766` (`DistLabelLagFuse`) без потери `ARI_signal_assigned`.

**Где метод просел / что не сработало (честно):**
- На `UEA + 30% OOD` значительная часть OOD-фона (z-нормированного под сигналы) не отсекается в `-1` (`background_f1 = 0.0353` у `DistLagFuse` 3-valued, `background_leak = 0.9310`), а воздержание `-2` (`N2`/`S3`/`CX`) захватывает много сложных сигнальных рядов (`N2`: 398/414, `CX`: 2158/2319).
- У `DistLagFuse` кривая по `conf` занимает узкий диапазон покрытия (`[0.9986, 0.9994]` на синтетике и `[0.7778, 0.8041]` на `UEA`), поскольку основная фильтрация шума происходит ещё на stage 1 (`S1`/`N1`/`N2`), а `conf` регулирует только дораздачу stage 2.

**Ограничения эксперимента:**
- Охвачены 4 синтетических сценария (`SYNTH_DEV_SEEDS`) и 4 публичных набора UEA; `holdout3` не затрагивался.

---

## 5. Как воспроизвести

```bash
# Полный прогон (пишет артефакты в results/)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/ablations/risk_coverage_abstention/run.py --workers 4

# Пересборка и проверка демо-ноутбука
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace experiments/ablations/risk_coverage_abstention/demo.ipynb
```
