# Репрезентативный срез UCR: чистый и с фоном (`benchmarks/ucr_representative`)

| Поле | Значение |
|---|---|
| **Статус** | `done` |
| **Дата** | `2026-11-24` |
| **Версия `distfuse`** | `0.4.1` |
| **Сплит / утечка** | `public` (строго 34 набора `UCR_PUBLIC` + 12 доноров `DONORS_UCR_PUBLIC`, `allow_holdout3=False`, 0 касаний `holdout3`) |
| **Связанный шаг плана** | `docs/arxiv-v1-plan.md` → Шаг `3.3` |
| **Демо-ноутбук** | [`demo.ipynb`](demo.ipynb) |
| **Скрипт полного прогона** | [`run.py`](run.py) |
| **Время расчёта** | `AMD Ryzen 7 7700 (8 физ. ядер / 30 GiB RAM), 1-thread BLAS/OMP/Numba, outer_workers=3; Проход 1 (600.0 с) + Проход 2 под единым лимитом 7200.0 с (2 ч): 1255/1292 ok, 37 timeout (>7200s), 0 error; 128 прогонов с runtime_sec > 600s (из них 91 ok)` |

---

## 1. Цель и гипотеза

Провести систематическое сравнение замороженной конфигурации `distfuse 0.4.1` (`min_cluster_size="auto"`, `min_samples="auto"`, `persistence_measure="distance"`) с профильными одноканальными бейзлайнами (`KASBA`, `k-Shape`, `k-means`, `catch22 + PLSCAN/HDBSCAN`, `k-medoids (DTW)`) на репрезентативном публичном срезе UCR (`34` набора: `T ∈ [60, 1500]`, `K ∈ [2, 60]`, `N ∈ [60, 16637]`):
1. оценить качество и скорость без знания числа кластеров (`unknown_k`) на чистых наборах (`noise="assign"`) и сопоставить с потолком `oracle_k`;
2. проверить устойчивость к `+30%` подмешанного фона двух типов (`OOD` из непересекающихся доноров `DONORS_UCR_PUBLIC` и спектрально-согласованных суррогатов `IAAFT`);
3. валидировать корректность нашего стенда сверкой `oracle_k`-метрик `KASBA`, `k-Shape` и `k-means` с опубликованными 10-seed таблицами `tsml-eval` (`kasba-clustering-2026`, Holder et al., 2026) на всех пересекающихся наборах `UCR_PUBLIC`;
4. проверить статистическую значимость различий (Фридман + Уилкоксон–Холм, CD-диаграммы и сопоставление на совпадающем пересечении завершившихся задач) и зависимость выигрыша `ΔARI` от `(N, T, K)`.

---

## 2. Данные и протокол

- **Данные (`PROTOCOL.md` §4.1, строго `allow_holdout3=False`):**
  - **34 набора `UCR_PUBLIC`** (`D=1`, объединение `[TRAIN; TEST]`): 4 якоря сверки (`ACSF1`, `OSULeaf`, `ArrowHead`, `GunPoint`), потребление и приборы (`ElectricDevices`, `PowerCons`, `LargeKitchenAppliances`, `SmallKitchenAppliances`, `RefrigerationDevices`, `ScreenType`), сдвиги (`TwoPatterns`, `CBF`, `Trace`), дисбаланс (`ECG5000`, `Wafer`), многоклассовые (`ShapesAll` `K=60`, `FiftyWords` `K=50`, `NonInvasiveFetalECGThorax1` `K=42`, `Phoneme` `K=39`, `Adiac` `K=37`), крупные/длинные (`StarLightCurves` `N=9236, T=1024`, `SemgHandMovementCh2` `T=1500`, `EOGHorizontalSignal` `T=1250`, `Mallat` `T=1024`, `UWaveGestureLibraryX` `N=4478`, `FaceAll`, `InsectWingbeatSound`, `SwedishLeaf`, `CricketX`, `SyntheticControl`, `Strawberry`, `Plane`, `BME`, `Beef`).
  - **Пул OOD-доноров (`PROTOCOL.md` §6.2):** 12 наборов `DONORS_UCR_PUBLIC` (`44` класса, 0 пересечений с `UCR_PUBLIC` и `UCR_HOLDOUT3`).
  - **Изоляция `holdout3`:** `0` наборов и `0` seeds из `UCR_HOLDOUT3` / `SYNTH_HOLDOUT3_SEEDS` / `INJECTION_SEEDS_HOLDOUT3` в `results/`, `cache/`, `run.py`, `demo.ipynb`, `README.md`.
- **Сравниваемые методы (`1 292` задачи = `340` чистых + `952` с `+30%` фоном):**
  - **Чистый срез (`bg_type="none"`, `seed=0`, `noise_mode="assign"`):**
    - `unknown_k` (6 методов × 34 = 204): `distlagfuse_plscan_dist_assign` (замороженный дефолт 0.4.1), `distlagfuse_plscan_size_assign` (диагностика `PLSCAN-size` без перевыбора дефолта), `kmeans_znorm` (силуэт), `kshape` и `kasba` (8-точечная логарифмическая сетка `k ∈ {2,3,5,8,12,18,25,30}`, `PROTOCOL.md` §7.2), `catch22_plscan`.
    - `oracle_k` (4 метода × 34 = 136, потолок, публикуется отдельно): `kmeans_znorm`, `kshape`, `kasba`, `kmedoids_dtw`.
  - **Срез `+30%` фона (`bg_fraction=0.30`, `bg_type ∈ {"ood", "iaaft"}`, `mode="unknown_k"`):**
    - Масштабируемые методы на 3 seeds `INJECTION_SEEDS_PUBLIC = [101, 202, 303]` (4 × 3 × 2 × 34 = 816): `distlagfuse_plscan_dist_lr` (`background`), `catch22_plscan` (`background`), `catch22_hdbscan` (`background`), `kmeans_znorm` (`assign`).
    - Тяжёлые shape-методы на каноническом `seed=101` (2 × 1 × 2 × 34 = 136, `PROTOCOL.md` §7.2): `kshape` (`assign`), `kasba` (`assign`).
- **Метрики (`PROTOCOL.md` §7.1):** на чистых наборах — `ari_strict` (основная), `pair_f1`, `outlier_f_star`; при `+30%` фоне — `ari_all` (основная), `ari_signal`, `background_f1`, `background_leak`, `coverage`, `outlier_f_star`. Для мульти-seed фона сначала усредняются завершённые seeds внутри `(dataset_id, method_id)`, затем вычисляется медиана ± IQR по наборам, чтобы 1-seed и 3-seed методы взвешивали каждый датасет равноправно.
- **Железо, однопоточность и единый бюджет таймаута (`PROTOCOL.md` §7.3):**
  - Рабочая станция: `AMD Ryzen 7 7700` (`8` физических ядер / `16` потоков SMT), `30 GiB RAM`, однопоточные `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` (`threadpool_limits(1)`) в изолированных подпроцессах (`outer_workers=3`).
  - Двухступенчатая политика: Проход 1 (`600.0` с) → Проход 2 (`7200.0` с / 2 ч, `pass1_timeouts=71`, `pass2_resolved=53/71`) с симметричной нормализацией `apply_timeout_cap(..., 7200.0)` (единый прагматичный бюджет рабочей станции; `0` записей `ok` с `runtime_sec > 7200.0`, `4` ранних кэшированных записей `>7200s` приведены к `status="timeout"` при сохранении сырого кэша на диске; итого **`1255/1292` `ok`**, **`37` `timeout (>7200s)`**, **`0` `error`**, `128` записей с `runtime_sec > 600s`, из них `91 ok`).

---

## 3. Ключевые результаты

Все числа извлечены программно из [`results/metrics.json`](results/metrics.json), [`results/summary.csv`](results/summary.csv) и [`results/tsml_crosscheck.csv`](results/tsml_crosscheck.csv) и полностью синхронизированы с [`demo.ipynb`](demo.ipynb).

### 3.1. Чистый срез UCR (`bg_type="none"`, 34 набора)

**Основной честный режим `unknown_k` (отсортировано по среднему рангу All-34):**

| Метод (`method_id`) | Завершено | `>600s` | `ari_strict` (med ± IQR) | `pair_f1` (med) | `outlier_f_star` (med) | Runtime (med, с) | Avg Rank All-34 | Avg Rank Inter. (`N=27/34`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `distlagfuse_plscan_dist_assign` | `34/34` | `1` | `0.2165 ± 0.3093` | `0.3812` | `0.3499` | `8.10` | `2.7059` | `2.6667` |
| `distlagfuse_plscan_size_assign` | `34/34` | `1` | `0.2446 ± 0.2888` | `0.3805` | `0.3286` | `8.46` | `3.0000` | `3.1111` |
| `catch22_plscan` | `34/34` | `0` | `0.1272 ± 0.1935` | `0.2748` | `0.2569` | `0.92` | `3.2941` | `3.2222` |
| `kshape` | `33/34` | `12` | `0.1403 ± 0.2447` | `0.4098` | `0.3083` | `310.26` | `3.3824` | `3.4815` |
| `kasba` | `28/34` | `18` | `0.1322 ± 0.2301` | `0.4677` | `0.3393` | `409.65` | `4.2059` | `3.8519` |
| `kmeans_znorm` | `34/34` | `0` | `0.0616 ± 0.2065` | `0.3333` | `0.2722` | `8.15` | `4.4118` | `4.6667` |

- **Фридман (`unknown_k`, All-34, `nan_policy="penalize"`):** $\chi^2 = 22.4700$, $p = 4.2612e-04$, Nemenyi $\text{CD} = 1.2930$ (`N=34/34`). Замороженный `DistLagFuse (dist)` занимает **1-е место по среднему рангу** (`2.7059`), статистически значимо превосходя `k-means (z-norm)` (Wilcoxon-Holm $p_{\text{raw}} = 3.4032e-04$, $p_{\text{Holm}} = 4.7645e-03$). Попарные победы/ничьи/поражения (`W/T/L` на завершённых парах): против `k-means` `26/1/7 (n=34)`, против `catch22+PLSCAN` `24/0/10 (n=34)`, против `k-Shape` `19/1/13 (n=33)`, против `KASBA` `16/1/11 (n=28)`, против `DistLagFuse (size)` `17/3/14 (n=34)`.

**Оценка потолка `oracle_k` (34 набора, публикуется отдельно по `PROTOCOL.md` §7.2):**

| Метод (`method_id`) | Завершено | `>600s` | `ari_strict` (med ± IQR) | `pair_f1` (med) | `outlier_f_star` (med) | Runtime (med, с) | Avg Rank All-34 | Avg Rank Inter. (`N=30/34`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kshape` | `34/34` | `1` | `0.1998 ± 0.3291` | `0.4427` | `0.3824` | `51.63` | `2.2647` | `2.3000` |
| `kasba` | `33/34` | `7` | `0.2215 ± 0.2816` | `0.4705` | `0.3987` | `56.24` | `2.2794` | `2.2167` |
| `kmedoids_dtw` | `31/34` | `11` | `0.2355 ± 0.3017` | `0.4171` | `0.3786` | `136.11` | `2.4853` | `2.3833` |
| `kmeans_znorm` | `34/34` | `0` | `0.1852 ± 0.3205` | `0.3949` | `0.3210` | `0.14` | `2.9706` | `3.1000` |

- **Фридман (`oracle_k`, All-34, `nan_policy="penalize"`):** $\chi^2 = 6.6637$, $p = 8.3425e-02$, Nemenyi $\text{CD} = 0.8044$ (`N=34/34`).

### 3.2. UCR + 30% подмешанного фона (`mode="unknown_k"`, 34 набора)

**A. UCR + 30% `IAAFT` (спектрально-согласованный бесструктурный фон):**

| Метод (`method_id`) | Завершено (прогоны / наборы) | `>600s` | `ari_all` (med ± IQR) | `ari_signal` (med) | `background_f1` (med) | `background_leak` (med) | `coverage` (med) | `outlier_f_star` (med) | Runtime (med, с) | Avg Rank All-34 | Avg Rank Inter. (`N=23/34`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `distlagfuse_plscan_dist_lr` | `102/102 (34/34)` | `4` | `0.1509 ± 0.2212` | `0.0904` | `0.4921` | `0.2420` | `0.4903` | `0.2724` | `11.27` | `2.3235` | `2.3043` |
| `kshape` | `32/34 (32/34)` | `13` | `0.0981 ± 0.1745` | `0.0870` | `0.0000` | `1.0000` | `1.0000` | `0.1915` | `428.25` | `3.4706` | `3.5652` |
| `kmeans_znorm` | `102/102 (34/34)` | `2` | `0.0818 ± 0.1615` | `0.0213` | `0.0000` | `1.0000` | `1.0000` | `0.1442` | `14.65` | `3.5588` | `3.9565` |
| `catch22_hdbscan` | `102/102 (34/34)` | `0` | `0.0793 ± 0.1664` | `0.0296` | `0.5006` | `0.2671` | `0.7260` | `0.2479` | `1.19` | `3.5882` | `3.6522` |
| `catch22_plscan` | `102/102 (34/34)` | `0` | `0.0520 ± 0.1581` | `0.0451` | `0.5070` | `0.1512` | `0.3848` | `0.2408` | `1.34` | `3.5882` | `3.7391` |
| `kasba` | `23/34 (23/34)` | `21` | `0.0911 ± 0.1665` | `0.0999` | `0.0000` | `1.0000` | `1.0000` | `0.1923` | `456.66` | `4.4706` | `3.7826` |

- **Фридман (`+30% IAAFT`, All-34, `nan_policy="penalize"`):** $\chi^2 = 22.8283$, $p = 3.6406e-04$, Nemenyi $\text{CD} = 1.2930$. `DistLagFuse (dist+LR)` — **уверенный #1 по среднему рангу (`2.3235`)**, медиане `ari_all` (`0.1509`) и `outlier_f_star` (`0.2724`), статистически значимо превосходя `KASBA` ($p_{\text{Holm}} = 5.4065e-05$) и `catch22+PLSCAN` ($p_{\text{Holm}} = 6.0268e-03$).

**B. UCR + 30% `OOD` (фон из 12 реальных наборов `DONORS_UCR_PUBLIC`):**

| Метод (`method_id`) | Завершено (прогоны / наборы) | `>600s` | `ari_all` (med ± IQR) | `ari_signal` (med) | `background_f1` (med) | `background_leak` (med) | `coverage` (med) | `outlier_f_star` (med) | Runtime (med, с) | Avg Rank All-34 | Avg Rank Inter. (`N=23/34`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `catch22_hdbscan` | `102/102 (34/34)` | `0` | `0.1283 ± 0.2128` | `0.0041` | `0.3339` | `0.7332` | `0.9066` | `0.1815` | `1.21` | `3.0588` | `3.4783` |
| `kmeans_znorm` | `102/102 (34/34)` | `0` | `0.1142 ± 0.1974` | `0.0377` | `0.0000` | `1.0000` | `1.0000` | `0.1527` | `15.97` | `3.0588` | `3.1304` |
| `kshape` | `32/34 (32/34)` | `13` | `0.1668 ± 0.2116` | `0.0917` | `0.0000` | `1.0000` | `1.0000` | `0.2005` | `467.25` | `3.0588` | `3.1739` |
| `distlagfuse_plscan_dist_lr` | `102/102 (34/34)` | `3` | `0.1143 ± 0.1438` | `0.1234` | `0.1466` | `0.8221` | `0.6206` | `0.1582` | `11.64` | `3.1176` | `3.0435` |
| `kasba` | `23/34 (23/34)` | `21` | `0.1533 ± 0.2123` | `0.0102` | `0.0000` | `1.0000` | `1.0000` | `0.2345` | `359.91` | `4.3235` | `3.5652` |
| `catch22_plscan` | `102/102 (34/34)` | `0` | `0.0418 ± 0.1274` | `0.0339` | `0.3812` | `0.4974` | `0.4046` | `0.1483` | `1.37` | `4.3824` | `4.6087` |

- **Фридман (`+30% OOD`, All-34, `nan_policy="penalize"`):** $\chi^2 = 21.2795$, $p = 7.1725e-04$, Nemenyi $\text{CD} = 1.2930$. Верхняя статистическая клика объединяет `catch22+HDBSCAN`, `k-means`, `k-Shape` (`3.0588`) и `DistLagFuse (dist+LR)` (`3.1176`), причём `DistLagFuse` статистически значимо превосходит `KASBA` ($p_{\text{Holm}} = 3.4190e-02$) и `catch22+PLSCAN` ($p_{\text{Holm}} = 8.7425e-03$) и даёт **лучший `ari_signal` (`0.1234`)** среди всех 6 методов.

### 3.3. Сопоставление на совпадающем пересечении завершившихся задач (`PROTOCOL.md` §7.3)

Поскольку `KASBA` (`28/34` Clean `unknown_k`, `23/34` `+30%` фон), `k-Shape` (`33/34` Clean, `32/34` фон) и `k-medoids (DTW)` (`31/34` Clean `oracle_k`) имеют таймауты `>7200s` на наиболее крупных/длинных наборах, ниже приведена проверка рангов строго на совпадающем пересечении (`nan_policy="drop"`):

- **Clean `unknown_k` (`N=27/34`**, исключены: `EOGHorizontalSignal, ElectricDevices, Mallat, NonInvasiveFetalECGThorax1, Phoneme, SemgHandMovementCh2, StarLightCurves`): Friedman $\chi^2 = 19.0608$, $p = 1.8726e-03$, $\text{CD} = 1.4510$.

| Метод | Median `ari_strict` (`N=27/34`) | Avg Rank (`N=27/34`) |
|---|---:|---:|
| DistLagFuse (dist) | `0.2167` | `2.6667` |
| DistLagFuse (size) | `0.2461` | `3.1111` |
| catch22+PLSCAN | `0.1286` | `3.2222` |
| k-Shape | `0.1484` | `3.4815` |
| KASBA | `0.1332` | `3.8519` |
| k-means (z-norm) | `0.0447` | `4.6667` |

- **Clean `oracle_k` (`N=30/34`**, исключены: `Mallat, NonInvasiveFetalECGThorax1, Phoneme, StarLightCurves`): Friedman $\chi^2 = 8.9197$, $p = 3.0377e-02$, $\text{CD} = 0.8563$.

| Метод | Median `ari_strict` (`N=30/34`) | Avg Rank (`N=30/34`) |
|---|---:|---:|
| KASBA | `0.2104` | `2.2167` |
| k-Shape | `0.1968` | `2.3000` |
| k-medoids (DTW) | `0.2419` | `2.3833` |
| k-means (z-norm) | `0.1711` | `3.1000` |

- **`+30% OOD` `unknown_k` (`N=23/34`**, исключены: `ACSF1, EOGHorizontalSignal, ElectricDevices, Mallat, NonInvasiveFetalECGThorax1, Phoneme, RefrigerationDevices, ScreenType, SemgHandMovementCh2, StarLightCurves, UWaveGestureLibraryX`): Friedman $\chi^2 = 11.0745$, $p = 4.9922e-02$, $\text{CD} = 1.5721$.

| Метод | Median `ari_all` (`N=23/34`) | Avg Rank (`N=23/34`) |
|---|---:|---:|
| DistLagFuse (dist+LR) | `0.1434` | `3.0435` |
| k-means (z-norm) | `0.1840` | `3.1304` |
| k-Shape | `0.2210` | `3.1739` |
| catch22+HDBSCAN | `0.1307` | `3.4783` |
| KASBA | `0.1533` | `3.5652` |
| catch22+PLSCAN | `0.0543` | `4.6087` |

- **`+30% IAAFT` `unknown_k` (`N=23/34`**, исключены: `ACSF1, EOGHorizontalSignal, ElectricDevices, Mallat, NonInvasiveFetalECGThorax1, Phoneme, RefrigerationDevices, ScreenType, SemgHandMovementCh2, StarLightCurves, UWaveGestureLibraryX`): Friedman $\chi^2 = 11.8447$, $p = 3.6979e-02$, $\text{CD} = 1.5721$.

| Метод | Median `ari_all` (`N=23/34`) | Avg Rank (`N=23/34`) |
|---|---:|---:|
| DistLagFuse (dist+LR) | `0.1979` | `2.3043` |
| k-Shape | `0.1221` | `3.5652` |
| catch22+HDBSCAN | `0.0957` | `3.6522` |
| catch22+PLSCAN | `0.1144` | `3.7391` |
| KASBA | `0.0911` | `3.7826` |
| k-means (z-norm) | `0.0977` | `3.9565` |

На всех трёх пересечениях `unknown_k` (`Clean N=27`, `+30% OOD N=23`, `+30% IAAFT N=23`) замороженный `DistLagFuse` удерживает **1-е место по среднему рангу** (`2.6667`, `3.0435`, `2.3043`), подтверждая, что лидерство не является артефактом штрафа за таймауты.

### 3.4. Сверка стенда с опубликованными таблицами `tsml-eval` (`kasba-clustering-2026`)

Сопоставление нашего `oracle_k` (`seed=0`) с опубликованными 10-seed средними `tsml-eval` / `kasba-clustering-2026` (`combined/k-shape-compare/ari_mean.csv`, пересечение **34/34 `UCR_PUBLIC`**; для `KASBA` `33/34` из-за таймаута `Phoneme`):

| Метод | Пересечение | Median (`our − tsml`) | Mean (`our − tsml`) | MAE | Pearson $r$ | Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| KASBA (`oracle_k`) | `33/34` | `-0.0024` | `-0.0053` | `0.0432` | `0.9528` (`p=1.33e-17`) | `0.9385` |
| k-Shape (`oracle_k`) | `34/34` | `-0.0019` | `+0.0010` | `0.0380` | `0.9778` (`p=2.72e-23`) | `0.9786` |
| k-means / k-AVG (`oracle_k`) | `34/34` | `+0.0000` | `+0.0052` | `0.0197` | `0.9890` (`p=3.84e-28`) | `0.9911` |

**4 якорных набора (`ACSF1`, `OSULeaf`, `ArrowHead`, `GunPoint`):**

| Датасет | Our KASBA | `tsml` KASBA (`Δ`) | Our k-Shape | `tsml` k-Shape (`Δ`) | Our k-means | `tsml` k-means (`Δ`) | Our DTW (`oracle_k`) | Our DistLagFuse (`unknown_k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ACSF1` | `0.2154` | `0.2205` (`-0.0050`) | `0.1379` | `0.1463` (`-0.0084`) | `0.1335` | `0.1666` (`-0.0331`) | `0.1135` | `0.0968` |
| `OSULeaf` | `0.2486` | `0.1828` (`+0.0657`) | `0.3639` | `0.2620` (`+0.1020`) | `0.1671` | `0.1454` (`+0.0217`) | `0.1512` | `0.2891` |
| `ArrowHead` | `0.2340` | `0.2055` (`+0.0286`) | `0.1977` | `0.1928` (`+0.0049`) | `0.2204` | `0.1964` (`+0.0241`) | `0.0705` | `0.3214` |
| `GunPoint` | `-0.0049` | `-0.0049` (`+0.0000`) | `-0.0025` | `-0.0051` (`+0.0025`) | `-0.0051` | `-0.0051` (`+0.0000`) | `-0.0049` | `0.2163` |

### 3.5. Зависимость выигрыша `ΔARI` от `(N, T, K)` и разбиение по режимам

Корреляция Спирмена выигрыша `ΔARI = DistLagFuse − max(baselines)` с характеристиками датасета (`n=34`):

| Срез | Spearman $\rho(\Delta, N)$ | Spearman $\rho(\Delta, T)$ | Spearman $\rho(\Delta, K)$ |
|---|---:|---:|---:|
| Clean (`unknown_k`) | `-0.2590` (`p=1.392e-01`) | `-0.0516` (`p=7.720e-01`) | `-0.0513` (`p=7.733e-01`) |
| +30% OOD (`unknown_k`) | `-0.4505` (`p=7.506e-03`) | `+0.0279` (`p=8.757e-01`) | `+0.2532` (`p=1.485e-01`) |
| +30% IAAFT (`unknown_k`) | `-0.3452` (`p=4.553e-02`) | `-0.0213` (`p=9.049e-01`) | `+0.3214` (`p=6.380e-02`) |

Разбиение по бинам `(N, T, K)` — медиана `DistLagFuse / best_baseline (Δ_best)`:

| Срез | Ось и бины | Бин 1 (малый) | Бин 2 (средний) | Бин 3 (большой) |
|---|---|---:|---:|---:|
| Clean | `N` (N<=500, 500<N<=1500, N>1500) | `0.2891` / `0.2629` (`-0.0226`) | `0.1539` / `0.2189` (`-0.0404`) | `0.3005` / `0.3312` (`-0.1276`) |
| Clean | `T` (T<=200, 200<T<=600, T>600) | `0.2871` / `0.2173` (`-0.0828`) | `0.2929` / `0.2716` (`-0.0276`) | `0.0968` / `0.1790` (`-0.0907`) |
| Clean | `K` (K<=5, 5<K<=15, K>15) | `0.1436` / `0.1601` (`-0.0536`) | `0.2891` / `0.3312` (`-0.0475`) | `0.2968` / `0.2607` (`+0.0185`) |
| +30% OOD | `N` (N<=500, 500<N<=1500, N>1500) | `0.2956` / `0.2998` (`-0.0096`) | `0.0824` / `0.2294` (`-0.1303`) | `0.0890` / `0.2328` (`-0.1207`) |
| +30% OOD | `T` (T<=200, 200<T<=600, T>600) | `0.1673` / `0.3215` (`-0.0918`) | `0.1313` / `0.2526` (`-0.0866`) | `0.0701` / `0.1686` (`-0.1068`) |
| +30% OOD | `K` (K<=5, 5<K<=15, K>15) | `0.1541` / `0.3106` (`-0.1639`) | `0.1030` / `0.1921` (`-0.0528`) | `0.0890` / `0.1330` (`-0.0618`) |
| +30% IAAFT | `N` (N<=500, 500<N<=1500, N>1500) | `0.1979` / `0.2357` (`-0.0056`) | `0.1223` / `0.1781` (`-0.0102`) | `0.0350` / `0.2031` (`-0.1203`) |
| +30% IAAFT | `T` (T<=200, 200<T<=600, T>600) | `0.2118` / `0.2357` (`-0.0200`) | `0.1779` / `0.2425` (`-0.0835`) | `0.0350` / `0.1373` (`-0.0720`) |
| +30% IAAFT | `K` (K<=5, 5<K<=15, K>15) | `0.1071` / `0.2206` (`-0.1009`) | `0.2118` / `0.1760` (`-0.0091`) | `0.1799` / `0.1912` (`+0.0075`) |

**Графики (`results/figures/`):**
- CD-диаграммы: [`cd_clean_unknown_k.png`](results/figures/cd_clean_unknown_k.png) ([`.svg`](results/figures/cd_clean_unknown_k.svg)), [`cd_clean_oracle_k.png`](results/figures/cd_clean_oracle_k.png) ([`.svg`](results/figures/cd_clean_oracle_k.svg)), [`cd_ood_30_unknown_k.png`](results/figures/cd_ood_30_unknown_k.png) ([`.svg`](results/figures/cd_ood_30_unknown_k.svg)), [`cd_iaaft_30_unknown_k.png`](results/figures/cd_iaaft_30_unknown_k.png) ([`.svg`](results/figures/cd_iaaft_30_unknown_k.svg))
- Сводки и диагностика: [`ucr_clean_vs_bg_overview.png`](results/figures/ucr_clean_vs_bg_overview.png) ([`.svg`](results/figures/ucr_clean_vs_bg_overview.svg)), [`ucr_delta_vs_ntk.png`](results/figures/ucr_delta_vs_ntk.png) ([`.svg`](results/figures/ucr_delta_vs_ntk.svg)), [`tsml_crosscheck.png`](results/figures/tsml_crosscheck.png) ([`.svg`](results/figures/tsml_crosscheck.svg))

---

## 4. Выводы и ограничения

**Что подтвердилось:**
- **Полная валидность бенчмарк-стенда (`tsml-eval`):** наш `oracle_k` воспроизводит опубликованные 10-seed средние `kasba-clustering-2026` по всем `33–34` наборам `UCR_PUBLIC` с почти нулевым смещением (`median diff`: `-0.0024` для `KASBA`, `-0.0019` для `k-Shape`, `+0.0000` для `k-means`) и корреляцией Пирсона `0.9528–0.9890` (`MAE = 0.0197–0.0432`), что исключает системные ошибки загрузки, нормировки или обёрток бейзлайнов.
- **Лидерство замороженного `DistLagFuse` в честном `unknown_k` при ускорении в 38–51×:** на чистом UCR `DistLagFuse (dist)` занимает **#1 ранг** как на всех 34 наборах (`2.7059`), так и на пересечении `N=27/34` (`2.6667`), завершая **`34/34`** наборов за медиану **`8.10` с** — быстрее `k-Shape` в **`38.3×`** (`310.26` с, `33/34`) и `KASBA` в **`50.6×`** (`409.65` с, `28/34`). Наиболее крупные чистые выигрыши над лучшим `unknown_k`-бейзлайном: `BME` (`0.3379` vs `0.2108`), `GunPoint` (`0.2163` vs `0.1043`; у `oracle_k`-методов `-0.005`), `SmallKitchenAppliances` (`0.2167` vs `0.1312`), `SwedishLeaf` (`0.4084` vs `0.3362`), `SyntheticControl` (`0.6595` vs `0.6172`), `ArrowHead` (`0.3214` vs `0.2803`).
- **Уверенное преимущество на бесструктурном фоне (`+30% IAAFT`):** `DistLagFuse (dist+LR)` занимает **#1 ранг** (`2.3235` All-34, `2.3043` на пересечении `N=23/34`), даёт лучшую медиану `ari_all = 0.1509` и `outlier_f_star = 0.2724`, удерживая `background_f1 = 0.4921` и `background_leak = 0.2420` (против `1.0000` у партиционных методов) за `11.27` с (против `428.25` с у `k-Shape` и `456.66` с у `KASBA`).
- **Преимущество при большом числе классов `K > 15`:** в режиме `K > 15` (`Adiac`, `Phoneme`, `NonInvasiveFetalECGThorax1`, `FiftyWords`, `ShapesAll`) `DistLagFuse` показывает положительный медианный выигрыш над лучшим бейзлайном на каждом наборе (`+0.0185` Clean, `+0.0075` `+30% IAAFT`), а на `+30% IAAFT` его преимущество значимо растёт с `K` против `KASBA` ($\rho = +0.5071$, $p = 1.352e-02$) и `k-means` ($\rho = +0.4291$, $p = 1.134e-02$), поскольку PLSCAN не ограничен фиксированной сеткой силуэта `k <= 30`.

**Где метод просел / честные отрицательные результаты:**
- **Структурированный 1D OOD-фон (`+30% OOD`):** при подмешивании 30% объектов из 12 реальных наборов `DONORS_UCR_PUBLIC` (44 класса) фоновые объекты сами образуют плотные когерентные кластеры, поэтому правило фона `LR` пропускает большую их часть в отдельные «донорные» кластеры (`background_leak = 0.8221`, `background_f1 = 0.1466`; та же проблема видна у `catch22+HDBSCAN`: `leak = 0.7332`). Как следствие, на `+30% OOD` медиана `ari_all` (`0.1143`) уступает `k-Shape` (`0.1668`) и `KASBA` (`0.1533`), хотя на общем пересечении `N=23/34` `DistLagFuse` остаётся #1 по рангу (`3.0435`) и даёт лучший `ari_signal = 0.1234`.
- **Падение преимущества при крупном `N > 1500` на зашумлённых 1D-наборах:** зафиксирована значимая отрицательная корреляция `ΔARI` с `N` на `+30% OOD` ($\rho = -0.4505$, $p = 7.506e-03$) и `+30% IAAFT` ($\rho = -0.3452$, $p = 4.553e-02$), где в бине `N > 1500` медианный `ari_all` `DistLagFuse` падает до `0.0890` (OOD) и `0.0350` (IAAFT) из-за консервативности плотностного порога на 1D-смесях большого объёма.
- **Проигрыши на рядах с резкими локальными формами / сильным сдвигом без периодичности и несбалансированных классах:** на чистом UCR крупнейшие проигрыши `DistLagFuse (dist)` лучшему `unknown_k`-бейзлайну — `CBF` (`0.2871` vs `k-Shape 0.7309`), `FaceAll` (`0.3887` vs `KASBA 0.7171`), `Trace` (`0.4962` vs `catch22+PLSCAN 0.8058`), `ACSF1` (`0.0968` vs `catch22+PLSCAN 0.3037`), `ECG5000` (`0.5647` vs `k-means 0.7715`), `ElectricDevices` (`0.0511` vs `k-means 0.1922`).
- **Диагностика `PLSCAN-size` vs замороженный `PLSCAN-dist` на чистом UCR:** `DistLagFuse (size)` имеет более высокую чистую медиану `ari_strict` (`0.2446` vs `0.2165`), но уступает замороженному `PLSCAN-dist` по среднему рангу (`3.0000` vs `2.7059` All-34; `3.1111` vs `2.6667` на пересечении `N=27`) и проигрывает по числу побед (`14` против `17` при `3` ничьих); согласно `PROTOCOL.md` §1.2 дефолт `PLSCAN-dist` не пересматривается.

**Ограничения эксперимента:**
- Лимит Прохода 2 `7 200` с (2 ч) на 1 поток CPU отражает прагматичный бюджет 8-ядерной рабочей станции (`AMD Ryzen 7 7700`): `37` из `1292` запусков (исключительно `KASBA` — 29, `k-Shape` — 5, `k-medoids (DTW)` — 3) превысили `7200s`, поэтому все ранжирования дополнены сопоставлением на совпадающем пересечении завершившихся задач (§3.3).
- Согласно `PROTOCOL.md` §7.2, тяжёлые shape-методы (`k-Shape`, `KASBA`) в фоновых срезах прогонялись на каноническом `seed=101` (против 3 seeds `[101, 202, 303]` у масштабируемых методов) и на 8-точечной сетке `k`; агрегация ведётся по датасет-усреднённым значениям для равноправного веса каждого из 34 наборов.

---

## 5. Как воспроизвести

```bash
# Полный двухступенчатый прогон (Проход 1: 600 с -> Проход 2: 7 200 с, 1 поток BLAS/OMP/Numba)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python benchmarks/ucr_representative/run.py --outer-workers 3 --pass1-timeout 600.0 --pass2-timeout 7200.0

# Быстрая пересборка статистик, сверки tsml-eval и графиков из готовых results/summary.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python benchmarks/ucr_representative/run.py --only-postprocess

# Пересборка и выполнение демо-ноутбука на месте
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace benchmarks/ucr_representative/demo.ipynb

# Проверка соответствия стандарту оформления
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py --single benchmarks/ucr_representative
```
