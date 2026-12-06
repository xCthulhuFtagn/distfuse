# Чистый многомерный архив UEA без фона (`benchmarks/uea_clean`)

| Поле | Значение |
|---|---|
| **Статус** | `done` |
| **Дата** | `2026-11-24` |
| **Версия `distfuse`** | `0.4.1` |
| **Сплит / утечка** | `public` (строго вне `holdout3`, `allow_holdout3=False`) |
| **Связанный шаг плана** | `docs/arxiv-v1-plan.md` → Шаг `3.1` |
| **Демо-ноутбук** | [`demo.ipynb`](demo.ipynb) |
| **Скрипт полного прогона** | [`run.py`](run.py) |
| **Время расчёта** | `AMD Ryzen 7 7700 (8 физ. ядер / 30 GiB RAM), 1-thread BLAS/OMP/Numba, outer_workers=2; Проход 1 (600.0 с) + Проход 2 под единым лимитом 7200.0 с (2 ч): 309/354 ok, 45 timeout (>7200s), 0 error; 92 прогонов с runtime_sec > 600s (из них 47 ok)` |

---

## 1. Цель и гипотеза

Оценить замороженную конфигурацию `distfuse 0.4.1` (`min_cluster_size="auto"`, `min_samples="auto"`, `persistence_measure="distance"`, `noise="assign"`) на полном публичном многомерном архиве UEA **без подмешанного фона** (`bg_type="none"`, `18` наборов: `14 Core` + `4 Extreme`) против партиционных, признаковых и графовых бейзлайнов в двух симметричных режимах (`unknown_k` и потолок `oracle_k`), а также проверить:
1. влияние лаговой абляции Stage 2 (`lag=None` vs `lag="auto"` vs `lag="auto_tune"`) на реальных многомерных рядах;
2. робастность к стресс-тесту масштаба ($10^{U[-2, 2]}$ по объектам, `SCALE_SEED_PUBLIC=404`);
3. статистическую значимость различий по критерию Фридмана с пост-хоком Уилкоксона–Холма (CD-диаграммы) и честным сопоставлением на совпадающем пересечении завершившихся задач (`PROTOCOL.md` §7.3).

---

## 2. Данные и протокол

- **Данные (`PROTOCOL.md` §3.2, строго `allow_holdout3=False`):**
  - **14 Core Public UEA:** `BasicMotions`, `Libras`, `Handwriting`, `UWaveGestureLibrary`, `EthanolConcentration`, `Cricket`, `SelfRegulationSCP1`, `SelfRegulationSCP2`, `ArticularyWordRecognition`, `PhonemeSpectra`, `NATOPS`, `MotorImagery`, `CharacterTrajectories` (`_eq`), `SpokenArabicDigits` (`_eq`).
  - **4 Extreme Public UEA:** `FaceDetection` (`N=9414, D=144`), `PEMS-SF` (`N=440, D=963`), `DuckDuckGeese` (`N=100, D=1345`), `EigenWorms` (`N=259, T=17984, D=6`). Все 18 наборов запускаются в исходном разрешении без прореживания.
  - **Изоляция `holdout3`:** 0 пересечений с `UEA_HOLDOUT3` / `UCR_HOLDOUT3`, единственный seed данных `seed=0` (плюс `SCALE_SEED_PUBLIC=404` для стресса масштаба).
- **Сравниваемые методы (`354` задачи = `180 unknown_k` + `90 oracle_k` + `28` лаг-абляция + `56` стресс масштаба):**
  - **`unknown_k` (10 методов, основной честный режим без знания `K`):** `distlagfuse_plscan_dist_assign` (замороженный дефолт 0.4.1), `distlagfuse_plscan_size_assign` (диагностика `PLSCAN-size` без перевыбора дефолта), `distlabellagfuse_plscan_dist_assign`, `kmeans_znorm` (силуэт по сетке `k`), `kshape` и `kasba` (8-точечная логарифмическая сетка `k ∈ {2,3,5,8,12,18,25,30}`, `PROTOCOL.md` §7.2), `catch22_plscan`, `scattering_plscan`, `snf_cluster` (SNF по поканальным матрицам DistFuse + PLSCAN), `knn_leiden` (kNN-граф по слитой матрице DistFuse + Leiden).
  - **`oracle_k` (5 методов, оценка потолка при известном `K_true`):** `kmeans_znorm`, `kshape`, `kasba`, `kmedoids_dtw`, `kmedoids_msm`.
  - **Stage 2 лаг-абляция (14 Core):** `SpearmanDistance(lag=None)` vs `lag="auto"` vs `lag="auto_tune"` (`candidate_lags=(0, 3, 10, 25)`).
  - **Стресс масштаба (14 Core, `seed=404`):** `distlagfuse_plscan_dist_assign`, `kmeans_znorm`, `kshape`, `catch22_plscan`.
- **Метрики:** основная метрика без фона — `ari_strict` (`PROTOCOL.md` §7.1), вспомогательные — `pair_f1`, `runtime_sec`, `peak_ram_mb`; агрегация — медиана ± IQR.
- **Железо, однопоточность и единый бюджет таймаута (`PROTOCOL.md` §7.3):**
  - Рабочая станция: `AMD Ryzen 7 7700` (8 физических ядер / 16 потоков SMT), `30 GiB RAM`, однопоточные `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` (`threadpool_limits(1)`) в изолированных подпроцессах (`outer_workers=2`).
  - Двухступенчатая политика: Проход 1 (`600.0` с) → Проход 2 (`7200.0` с / 2 ч) с симметричной нормализацией `apply_timeout_cap(..., 7200.0)` (единый прагматичный бюджет рабочей станции; `0` записей с `runtime_sec > 7200.0`, все `45` таймаутов зафиксированы явно как `status="timeout"`, `runtime_sec=7200.0`).

---

## 3. Ключевые результаты

Все числа извлечены программно из [`results/metrics.json`](results/metrics.json), [`results/summary.csv`](results/summary.csv) и [`results/stats_summary.json`](results/stats_summary.json) и синхронизированы с [`demo.ipynb`](demo.ipynb) (`309/354 ok`, `45 timeout > 7200s`, `0 error`, `92` прогонов с `runtime_sec > 600s`, из них `47 ok`).

### 3.1. Основной режим `unknown_k` (18 Public UEA: 14 Core + 4 Extreme)

| Метод (`method_id`) | Завершено (All / Core) | `>600s` | Core ARI (med ± IQR) | Core Pair F1 (med) | Core Runtime (med, с) | All-ok ARI (med) | Avg Rank All-18 (ARI) | Avg Rank All-18 (Pair F1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `knn_leiden` | `17/18` / `14/14` | `3` | `0.4825 ± 0.6942` | `0.5326` | `12.26` | `0.4216` | `2.6111` | `3.8889` |
| `distlagfuse_plscan_size_assign` | `17/18` / `14/14` | `3` | `0.4086 ± 0.4718` | `0.5332` | `13.01` | `0.2506` | `4.5833` | `4.2500` |
| `snf_cluster` | `15/18` / `12/14` | `5` | `0.4213 ± 0.6747` | `0.5805` | `15.47` | `0.3302` | `4.6389` | `4.3056` |
| `scattering_plscan` | `18/18` / `14/14` | `2` | `0.2160 ± 0.4214` | `0.4405` | `5.86` | `0.2160` | `4.6944` | `4.9167` |
| `distlagfuse_plscan_dist_assign` | `17/18` / `14/14` | `3` | `0.3059 ± 0.6098` | `0.5228` | `12.91` | `0.1987` | `4.8056` | `4.3056` |
| `kmeans_znorm` | `18/18` / `14/14` | `3` | `0.2807 ± 0.4806` | `0.5057` | `10.44` | `0.2265` | `5.3889` | `5.0556` |
| `catch22_plscan` | `18/18` / `14/14` | `0` | `0.1317 ± 0.4900` | `0.4441` | `1.93` | `0.1213` | `5.9722` | `5.1667` |
| `distlabellagfuse_plscan_dist_assign` | `17/18` / `14/14` | `3` | `0.0331 ± 0.3440` | `0.1712` | `15.94` | `0.0248` | `6.5556` | `7.4722` |
| `kasba` | `7/18` / `7/14` | `15` | `0.5382 ± 0.3041` | `0.5828` | `746.42` | `0.5382` | `7.8611` | `7.8611` |
| `kshape` | `10/18` / `10/14` | `11` | `0.3568 ± 0.1939` | `0.4732` | `325.43` | `0.3568` | `7.8889` | `7.7778` |

- **Тест Фридмана (All 18, `nan_policy="penalize"`):**
  - `ari_strict`: $\chi^2 = 47.6739$, $p = 2.9386e-07$, Nemenyi $\text{CD} = 3.1928$ (`N=18/18`).
  - `pair_f1`: $\chi^2 = 44.8882$, $p = 9.6763e-07$, Nemenyi $\text{CD} = 3.1928$ (`N=18/18`).
- На 4 наборах `Extreme` все варианты `DistFuse` и `knn_leiden` успешно отработали на `3/4` (`PEMS-SF`, `DuckDuckGeese`, `EigenWorms`), упёршись в лимит `7200s` лишь на `FaceDetection` (`N=9414, D=144`); при этом `kshape` и `kasba` в `unknown_k` не завершились ни на одном из 4 `Extreme`-наборов (`0/4`).

### 3.2. Оценка потолка `oracle_k` (18 Public UEA)

| Метод (`method_id`) | Завершено (All / Core) | `>600s` | Core ARI (med ± IQR) | Core Pair F1 (med) | Core Runtime (med, с) | All-ok ARI (med) | Avg Rank All-18 | Avg Rank Core-inter (`N=8/14`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kmedoids_dtw` | `14/18` / `12/14` | `8` | `0.5634 ± 0.5622` | `0.6847` | `94.74` | `0.4058` | `2.2778` | `1.2500` |
| `kmeans_znorm` | `18/18` / `14/14` | `0` | `0.2985 ± 0.5875` | `0.5124` | `0.36` | `0.1979` | `2.8889` | `3.7500` |
| `kasba` | `16/18` / `13/14` | `7` | `0.3583 ± 0.3505` | `0.5265` | `97.01` | `0.2876` | `3.0000` | `3.8750` |
| `kmedoids_msm` | `9/18` / `8/14` | `11` | `0.7088 ± 0.4572` | `0.7387` | `98.97` | `0.6038` | `3.3056` | `2.1250` |
| `kshape` | `15/18` / `13/14` | `6` | `0.3425 ± 0.3494` | `0.4677` | `45.89` | `0.3041` | `3.5278` | `4.0000` |

- **Тест Фридмана (`oracle_k`, `ari_strict`):** All 18 (`penalize`): $\chi^2 = 6.9674$, $p = 1.3762e-01$, $\text{CD} = 1.4377$; Core 14 пересечение (`drop`, `N=8/14`): $\chi^2 = 19.7000$, $p = 5.7231e-04$, $\text{CD} = 2.1565$.

### 3.3. Сопоставление на совпадающем пересечении завершившихся задач (`PROTOCOL.md` §7.3)

Поскольку `kasba` (`7/18`) и `kshape` (`10/18`) в `unknown_k` завершаются только на более лёгких наборах, ниже приведены три честных пересечения (`nan_policy="drop"`):

**A. Пересечение всех 10 методов `unknown_k` (`N=7/18`: `BasicMotions, Libras, Handwriting, UWaveGestureLibrary, ArticularyWordRecognition, NATOPS, CharacterTrajectories`):**  
Friedman $\chi^2 = 33.1431$, $p = 1.2610e-04$, Nemenyi $\text{CD} = 5.1199$ (`N=7/14` Core).

| Метод (`method_id`) | Median ARI (`N=7/18`) | Avg Rank (`N=7/14` Core inter.) |
|---|---:|---:|
| `knn_leiden` | `0.5942` | `1.7143` |
| `snf_cluster` | `0.5519` | `3.1429` |
| `distlagfuse_plscan_dist_assign` | `0.5239` | `3.6429` |
| `distlagfuse_plscan_size_assign` | `0.4953` | `4.1429` |
| `kasba` | `0.5382` | `5.5714` |
| `scattering_plscan` | `0.3302` | `6.6429` |
| `kmeans_znorm` | `0.2876` | `7.1429` |
| `distlabellagfuse_plscan_dist_assign` | `0.3303` | `7.5714` |
| `kshape` | `0.3229` | `7.5714` |
| `catch22_plscan` | `0.4020` | `7.8571` |

**B. Пересечение 7 методов `unknown_k`, завершивших все `14/14` Core (`N=17/18`, все наборы кроме `FaceDetection`):**  
Friedman $\chi^2 = 26.7756$, $p = 1.5952e-04$, Nemenyi $\text{CD} = 2.1846$.

| Метод (`method_id`) | Median ARI (`N=17/18`) | Avg Rank (`N=17/18`) |
|---|---:|---:|
| `knn_leiden` | `0.4216` | `1.9412` |
| `distlagfuse_plscan_size_assign` | `0.2506` | `3.6176` |
| `distlagfuse_plscan_dist_assign` | `0.1987` | `3.7647` |
| `scattering_plscan` | `0.2234` | `3.9412` |
| `kmeans_znorm` | `0.2483` | `4.4706` |
| `catch22_plscan` | `0.1230` | `4.9118` |
| `distlabellagfuse_plscan_dist_assign` | `0.0248` | `5.3529` |

**C. Пересечение всех 5 методов `oracle_k` (`N=9/18`: `BasicMotions, Libras, Handwriting, UWaveGestureLibrary, Cricket, ArticularyWordRecognition, NATOPS, CharacterTrajectories, DuckDuckGeese`):**

| Метод (`method_id`) | Median ARI (`N=9/18`) | Avg Rank Core-inter (`N=8/14`) |
|---|---:|---:|
| `kmedoids_dtw` | `0.7377` | `1.2500` |
| `kmedoids_msm` | `0.6038` | `2.1250` |
| `kasba` | `0.4163` | `3.8750` |
| `kshape` | `0.3665` | `4.0000` |
| `kmeans_znorm` | `0.3104` | `3.7500` |

### 3.4. Абляция Stage 2 по лагу (14 Core Public UEA)

| Вариант Stage 2 | `method_id` | Core ARI (med ± IQR) | Core Runtime (med, с) |
|---|---|---:|---:|
| `lag=None` | `distlagfuse_plscan_dist_assign_noshift` | `0.3298 ± 0.6598` | `13.18` |
| `lag="auto"` | `distlagfuse_plscan_dist_assign` | `0.3059 ± 0.6098` | `12.91` |
| `lag="auto_tune"` | `distlagfuse_plscan_dist_assign_autotune` | `0.2967 ± 0.6621` | `14.49` |

- `lag="auto"` vs `lag=None`: Wilcoxon $p = 0.4328$, `median_diff = -0.0001`, `mean_diff = -0.0070`, `W/T/L = 4/2/8`.
- `lag="auto_tune"` vs `lag=None`: Wilcoxon $p = 0.2604$, `median_diff = -0.0000`, `mean_diff = -0.0056`, `W/T/L = 2/5/7`.
- `lag="auto_tune"` vs `lag="auto"`: Wilcoxon $p = 1.0000$, `median_diff = +0.0000`, `mean_diff = +0.0013`, `W/T/L = 6/3/5`.

### 3.5. Стресс-тест масштаба (`apply_scale_stress`, $10^{U[-2, 2]}$, `seed=404`, 14 Core Public UEA)

| Метод (`method_id`) | Unscaled ok | Stressed ok | Paired | Unscaled ARI (med) | Stressed ARI (med) | Median Δ (paired) | Max |Δ| (paired) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `distlagfuse_plscan_dist_assign` | `14/14` | `14/14` | `14/14` | `0.3059` | `0.3385` | `+0.0000` | `0.0652` |
| `kmeans_znorm` | `14/14` | `14/14` | `14/14` | `0.2807` | `0.2807` | `+0.0000` | `0.0000` |
| `kshape` | `10/14` | `13/14` | `10/14` | `0.3568` | `0.3189` | `+0.0000` | `0.0000` |
| `catch22_plscan` | `14/14` | `14/14` | `14/14` | `0.1317` | `0.1314` | `+0.0000` | `0.0308` |

> *Примечание по `kshape`:* разница медиан (`0.3568` → `0.3189`) объясняется исключительно тем, что в режиме `scale_stress=True` под лимит `7200s` дополнительно успели завершиться 3 трудных низко-ARI набора (`EthanolConcentration`, `SelfRegulationSCP2`, `PhonemeSpectra`), не уложившиеся без масштабирования; на всех `10/14` парных наборах инвариантность `kshape` точная (`max |Δ| = 0.0000`).

**Графики (`results/figures/`):**
- CD-диаграммы: [`cd_uea_clean_unknown_k_ari.png`](results/figures/cd_uea_clean_unknown_k_ari.png) ([`.svg`](results/figures/cd_uea_clean_unknown_k_ari.svg)), [`cd_uea_clean_unknown_k_pairf1.png`](results/figures/cd_uea_clean_unknown_k_pairf1.png), [`cd_uea_clean_oracle_k_ari.png`](results/figures/cd_uea_clean_oracle_k_ari.png)
- Абляция лага и стресс масштаба: [`uea_clean_stage2_lag_ablation.png`](results/figures/uea_clean_stage2_lag_ablation.png), [`uea_clean_scale_stress.png`](results/figures/uea_clean_scale_stress.png)

---

## 4. Выводы и ограничения

**Что подтвердилось:**
- **Сильная комбинация качества, полноты и скорости в `unknown_k`:** на общем пересечении всех 10 методов (`N=7/18`) замороженный `DistLagFuse (PLSCAN-dist)` занимает **3-е место по рангу** (`3.6429`, медиана `0.5239`), опережая `KASBA` (`5.5714`), `k-means` (`7.1429`) и `k-Shape` (`7.5714`), при этом работает быстрее `KASBA` в **`57.8×`** (`12.91` с против `746.42` с) и `k-Shape` в **`25.2×`** (`325.43` с) и завершает **`17/18`** наборов против `7/18` у `KASBA` и `10/18` у `k-Shape`.
- **Сила на HAR/MOTION и длинных многомерных рядах:** без знания `K` `DistLagFuse (PLSCAN-dist)` достигает `BasicMotions = 0.966` (выше `oracle_k` `kmedoids_dtw = 0.690` и `kmedoids_msm = 0.934`), `ArticularyWordRecognition = 0.886`, `Cricket = 0.867`, `Libras = 0.524` (выше `oracle_k` `kmedoids_dtw = 0.375`), а на сверхдлинном `EigenWorms` (`T=17984`) даёт `0.294` при `0.003` у `oracle_k` `kmeans_znorm` и таймаутах остальных `oracle_k`-методов.
- **Масштабная устойчивость:** `kmeans_znorm` (`14/14`) и `kshape` (`10/10` парных) строго масштаб-инвариантны (`max |Δ| = 0.0000`); `DistLagFuse` показывает `median Δ = 0.0000` (10/14 наборов совпадают точно, ещё 2 в пределах `1e-4`), а два дискретных переключения ветки PLSCAN из-за `float32`-округления на `Handwriting` (`0.0272 → 0.0904`) и `SelfRegulationSCP1` (`0.1739 → 0.2390`) не ухудшили, а повысили медиану (`0.3059 → 0.3385`). У `catch22_plscan` зафиксирован сдвиг на `Libras` (`0.4020 → 0.3712`).

**Где метод просел / честные отрицательные результаты:**
- **Лидерство `kNN + Leiden` на чистом UEA без фона:** на чистых наборах без фонового шума `knn_leiden` (построенный поверх той же слитой матрицы расстояний DistFuse) занимает 1-е место по среднему рангу (`2.6111` на All-18, `1.7143` на пересечении `N=7`, `1.9412` на `N=17`), так как модулярностная кластеризация на kNN-графе не несёт консервативности плотностного порога, нужной при наличии фона (где `knn_leiden` проигрывает в задаче `3.2`).
- **`PLSCAN-dist` vs `PLSCAN-size` без фона:** диагностический `PLSCAN-size` опережает замороженный `PLSCAN-dist` по Core-медиане (`0.4086` vs `0.3059`) и рангу All-18 (`4.5833` vs `4.8056`), в первую очередь за счёт `SpokenArabicDigits` (`0.404` vs `0.030`); обратная картина на `BasicMotions` (`0.966` vs `0.666`), `Cricket` (`0.867` vs `0.489`) и на 7-наборном пересечении (ранг `3.6429` vs `4.1429`). Согласно `PROTOCOL.md` §1.2, дефолт `PLSCAN-dist` (выбранный на `dev` в `2.3`) не пересматривается.
- **`DistLabelLagFuse` на чистом многоканальном UEA:** консервативное поканальное согласование меток даёт просадку до Core-медианы `0.0331` (ранг `6.5556`), вырождаясь при большом `D` (`NATOPS`, `SpokenArabicDigits`, `PEMS-SF`, `DuckDuckGeese`), что согласуется с механизмом `p^D` из `3.4`.
- **Stage 2 лаг-абляция на выровненных рядах UEA:** статистически значимого выигрыша от `lag="auto"` или `lag="auto_tune"` над `lag=None` на чистом UEA нет ($p \ge 0.26$). На `CharacterTrajectories` фиксированный `lag="auto"` проседает (`0.7250 → 0.6476`), тогда как `lag="auto_tune"` полностью восстанавливает качество (`0.7292`), увеличивая медианное время в `1.12×` (`14.49` с против `12.91` с).
- **Потолок масштабирования `O(N² D)`:** на `FaceDetection` (`N=9414, D=144`) все `O(N²)`-методы поверх поканальных матриц DistFuse (`DistLagFuse`, `DistLabelLagFuse`, `SNF`, `kNN+Leiden`) превысили `7200s`. Кроме того, на трудных EEG/спектроскопических наборах (`EthanolConcentration`, `SelfRegulationSCP2`, `MotorImagery`, `PhonemeSpectra`) все сравниваемые методы (включая `oracle_k`) дают ARI вблизи `0.00`.

**Ограничения эксперимента:**
- Бенчмарк оценивает исключительно чистые выборки без фонового шума (`bg_type="none"`, `noise="assign"`); ключевой сценарий статьи (3-значная кластеризация с фоном) исследуется отдельно в `benchmarks/uea_with_background/` (`3.2`).
- Единый однопоточный бюджет `7200s` (2 ч) обусловлен ресурсами 8-ядерной рабочей станции и приводит к неполной собираемости тяжёлых shape-бейзлайнов (`KASBA 7/18`, `k-Shape 10/18`, `kmedoids_msm 9/18`); для исключения смещения отбора все ключевые выводы продублированы на совпадающих пересечениях (`§3.3`).

---

## 5. Как воспроизвести

```bash
# Полный двухступенчатый прогон (пишет артефакты в benchmarks/uea_clean/results/)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python benchmarks/uea_clean/run.py --outer-workers 2 --timeout-sec 600.0 --retry-timeout-sec 7200.0

# Пересборка и проверка демо-ноутбука
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace benchmarks/uea_clean/demo.ipynb

# Валидация структуры и выполненных выводов
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py --single benchmarks/uea_clean
```
