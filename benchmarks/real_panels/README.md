# Реальные прикладные панели: S&P 500, BDG2 и опциональные источники

| Поле | Значение |
|---|---|
| **Статус** | `done` |
| **Дата** | `2026-11-23` |
| **Версия `distfuse`** | `0.4.1` |
| **Сплит / утечка** | `public` (строго вне `holdout3`) |
| **Связанный шаг плана** | `docs/arxiv-v1-plan.md` → Шаг `3.5` |
| **Демо-ноутбук** | [`demo.ipynb`](demo.ipynb) |
| **Скрипт полного прогона** | [`run.py`](run.py) |
| **Время расчёта** | `Проход 1 (~52 мин, outer_workers=4, timeout=600с: 110/124 ok) + Проход 2 (outer_workers=2, единый лимит timeout=7200с: 120/124 ok, 4 timeout > 7200с; 12 прогонов с runtime_sec > 600с, из них 8 ok)` |

---

## 1. Цель и гипотеза

Проверить замороженную конфигурацию `distfuse 0.4.1` (`min_cluster_size="auto"`, `min_samples="auto"`, `persistence_measure="distance"`) и полный набор бейзлайнов на реальных панельных временных рядах вне архивов UCR/UEA:
1. **S&P 500 и секторы GICS:** проверить, насколько удаление общего рыночного фактора и переход к чистому Spearman-расстоянию (`weights={"sc": 0, "ord": 0}`) раскрывают отраслевую структуру на дневной и недельной сетках.
2. **Building Data Genome 2 (`BDG2`):** оценить поведение методов на трёх разнородных задачах — (a) синхронная классификация площадки (`site_id`), (b) двухканальный тип здания (`electricity` + `chilledwater`), (c) отделение чужеродных рядов (251 акция S&P 500, подмешанная к 1 256 зданиям).
3. **Опциональные панели (`Berka`, `Rossmann`, `Low Carbon London`):** зафиксировать статус открытой доступности без обхода ограничений доступа.

---

## 2. Данные и протокол

- **Данные (кэш `experiments/benchmarks/data/` через `benchmarks/common/datasets.py`):**
  - `S&P 500`: 331 компания, 11 секторов GICS; дневные (`sp500_daily_raw`, `sp500_daily_market_removed`, `T=1303, D=1`) и недельные (`sp500_weekly_raw`, `sp500_weekly_market_removed`, `T=261, D=1`) лог-доходности. Удаление рынка: $r_i^{\text{mr}} = r_i - \hat{\beta}_i m$, где $m$ — средняя доходность по рынку, $\hat{\beta}_i$ — МНК-наклон.
  - `BDG2` (площадка): `electricity`, `N=1256`, `K=16` площадок, дневная (`T=731, D=1`) и недельная (`T=105, D=1`) сетки.
  - `BDG2` (тип здания, 2 счётчика): `electricity + chilledwater` (`bdg2_2meter_type_daily`, `N=374, T=731, D=2, K=12`) и одноканальный контроль `bdg2_1meter_elec_type_daily` (`D=1`).
  - `BDG2` + акции (`bdg2_stocks_injected_daily`): `1256` зданий (`y >= 0`) + `251` акция S&P 500 (`y = -1`, `seed=0`, `bg_fraction_target=0.166556`, `T=731, D=1`).
- **Сравниваемые методы:** `DistLagFuse` (`1:2:1` и Spearman-only `sc=0, ord=0`; `plscan_dist` и диагностический `plscan_size`), `DistLabelLagFuse` (`plscan_dist`), `catch22_hdbscan`, `catch22_plscan`, `scattering_plscan`, `snf_cluster`, `knn_leiden`, а также `kmeans_znorm`, `kshape`, `kasba` в режимах `unknown_k` (силуэт) и `oracle_k`.
- **Метрики:** `ari_strict` (для чистых задач с `noise="assign"`), `ari_all`, `background_f1`, `background_leak`, `outlier_f_star` и метрики смешения по большинству в кластере (`foreign_in_host`, `host_in_foreign`, `foreign_unassigned`) из [`results/stocks_in_buildings_mixing.csv`](results/stocks_in_buildings_mixing.csv).
- **Изоляция и лимиты:** однопоточный BLAS/OpenMP/Numba (`1`), двухступенчатая политика таймаутов (`PROTOCOL.md` §7.3): Проход 1 (`outer_workers=4`, `timeout_sec=600.0`, `110/124 ok`, `14 timeout`) и Проход 2 под единым лимитом **`7200.0` с (2 ч)** (`outer_workers=2`, `apply_timeout_cap(..., 7200.0)`: **`120/124 ok`**, `4 timeout > 7200s` для `kasba unknown_k` на `sp500_daily_raw`, `sp500_daily_market_removed`, `bdg2_site_daily` и `bdg2_stocks_injected_daily`; всего `12` прогонов с `runtime_sec > 600`, из них `8 ok`). Прогон `bdg2_stocks_injected_daily` (`kasba`, `unknown_k`) выполнен на обновлённой 8-точечной сетке `unknown_k` (`PROTOCOL.md` §7.2).

---

## 3. Ключевые результаты

Все числа взяты из [`results/summary.csv`](results/summary.csv), [`results/metrics.json`](results/metrics.json) и [`results/stocks_in_buildings_mixing.csv`](results/stocks_in_buildings_mixing.csv) (`120/124` `ok`, `4` `timeout > 7200s`, `12` прогонов с `runtime_sec > 600`, из них `8 ok`).

### 3.1. S&P 500 и секторы GICS (`ari_strict`, `noise="assign"`; жирным выделен максимум среди `unknown_k`)

| Метод | Режим | Daily Raw | Daily Market-Removed | Weekly Raw | Weekly Market-Removed |
|---|---|---:|---:|---:|---:|
| `distlagfuse_sp_plscan_dist_nobg` (Spearman) | `unknown_k` | **0.2854** | 0.5298 | **0.2663** | **0.4296** |
| `distlagfuse_sp_plscan_size_nobg` (diag.) | `unknown_k` | 0.2090 | **0.5612** | 0.0877 | 0.2789 |
| `distlagfuse_plscan_dist_nobg` (`1:2:1`) | `unknown_k` | 0.0594 | 0.0624 | 0.0686 | 0.0470 |
| `distlagfuse_plscan_size_nobg` (`1:2:1`, diag.) | `unknown_k` | 0.0582 | 0.0592 | 0.0542 | 0.0444 |
| `kmeans_znorm` | `unknown_k` | 0.0889 | 0.4954 | 0.0894 | 0.3848 |
| `knn_leiden` | `unknown_k` | 0.1589 | 0.1696 | 0.2055 | 0.1471 |
| `snf_cluster` | `unknown_k` | 0.0872 | 0.0165 | 0.0840 | 0.0465 |
| `scattering_plscan` | `unknown_k` | 0.0104 | 0.0202 | 0.0267 | 0.0255 |
| `catch22_plscan` | `unknown_k` | 0.0029 | 0.0197 | 0.0000 | 0.0014 |
| `kshape` | `unknown_k` | 0.0949 | 0.2104 | 0.0936 | 0.2619 |
| `kasba` | `unknown_k` | `timeout (>7200s)` | `timeout (>7200s)` | 0.1680 | 0.1919 |
| `kmeans_znorm` (потолок) | `oracle_k` | 0.4720 | 0.5864 | 0.4141 | 0.4437 |
| `kshape` (потолок) | `oracle_k` | 0.1676 | 0.1574 | 0.4197 | 0.2245 |
| `kasba` (потолок) | `oracle_k` | 0.1281 | 0.1034 | 0.2278 | 0.3588 |

### 3.2. BDG2: площадка (`K=16`) и тип здания по 2 счётчикам (`D=2, K=12`; жирным — максимум `unknown_k`)

| Метод | Режим | Site Daily | Site Weekly | Type 1-Meter (`D=1`) | Type 2-Meter (`D=2`) |
|---|---|---:|---:|---:|---:|
| `distlagfuse_sp_plscan_dist_nobg` | `unknown_k` | 0.2984 | 0.2221 | — | — |
| `distlagfuse_sp_plscan_size_nobg` (diag.) | `unknown_k` | 0.2175 | 0.1819 | — | — |
| `distlagfuse_plscan_dist_nobg` | `unknown_k` | 0.2210 | 0.1919 | 0.1149 | 0.0913 |
| `distlagfuse_plscan_size_nobg` (diag.) | `unknown_k` | 0.2424 | 0.1992 | **0.1417** | -0.0138 |
| `distlabellagfuse_plscan_dist` | `unknown_k` | — | — | 0.1149 | 0.0554 |
| `snf_cluster` | `unknown_k` | 0.2551 | 0.2032 | 0.0805 | **0.0990** |
| `knn_leiden` | `unknown_k` | 0.2448 | **0.2422** | 0.0777 | 0.0846 |
| `catch22_plscan` | `unknown_k` | 0.1311 | 0.1929 | 0.0226 | 0.0688 |
| `scattering_plscan` | `unknown_k` | 0.1945 | 0.1671 | 0.0531 | 0.0265 |
| `kmeans_znorm` | `unknown_k` | **0.3368** | 0.1998 | 0.0714 | 0.0602 |
| `kshape` | `unknown_k` | 0.1793 | 0.1952 | 0.0752 | 0.0633 |
| `kasba` | `unknown_k` | `timeout (>7200s)` | -0.0000 | -0.0051 | 0.0090 |
| `kmeans_znorm` (потолок) | `oracle_k` | 0.3279 | 0.2929 | 0.0674 | 0.0602 |
| `kshape` (потолок) | `oracle_k` | 0.3364 | 0.2572 | 0.0736 | 0.0895 |
| `kasba` (потолок) | `oracle_k` | 0.0075 | 0.0153 | 0.0052 | 0.0173 |

### 3.3. Отделение чужих рядов: 251 акция S&P 500 среди 1 256 зданий BDG2

| Метод | Режим | `ari_all` | `background_f1` | `outlier_f_star` | `foreign_in_host` | `host_in_foreign` | `foreign_unassigned` |
|---|---|---:|---:|---:|---:|---:|---:|
| `distlagfuse_plscan_dist_lr` | `unknown_k` | 0.0470 | 0.1133 | 0.1020 | **0** | **0** | 57 |
| `distlagfuse_plscan_size_lr` (diag.) | `unknown_k` | 0.0415 | 0.0195 | 0.0905 | **0** | **0** | 21 |
| `distlabellagfuse_plscan_dist` | `unknown_k` | 0.0470 | 0.1133 | 0.1020 | **0** | **0** | 57 |
| `snf_cluster` | `unknown_k` | 0.0102 | 0.2131 | 0.0840 | **0** | **0** | 119 |
| `catch22_hdbscan` | `unknown_k` | **0.1518** | **0.5280** | **0.2898** | **0** | 4 | 226 |
| `catch22_plscan` | `unknown_k` | 0.0206 | 0.2435 | 0.1129 | **0** | 13 | 165 |
| `scattering_plscan` | `unknown_k` | 0.0056 | 0.1688 | 0.0827 | **0** | 1 | 105 |
| `knn_leiden` | `unknown_k` | 0.0716 | 0.0585 | 0.1336 | **0** | 2 | 10 |
| `kmeans_znorm` | `unknown_k` | 0.0441 | 0.0000 | 0.1213 | 39 | 55 | 0 |
| `kshape` | `unknown_k` | 0.0810 | 0.0000 | 0.1810 | 78 | 53 | 0 |
| `kasba` | `unknown_k` | `timeout (>7200s)` | — | — | — | — | — |
| `kmeans_znorm` | `oracle_k` | 0.0548 | 0.0000 | 0.1166 | 34 | 59 | 0 |
| `kshape` | `oracle_k` | 0.0661 | 0.0000 | 0.1200 | 80 | 47 | 0 |
| `kasba` | `oracle_k` | -0.0207 | 0.0000 | 0.2111 | 251 | 0 | 0 |

### 3.4. Опциональные панели (`check_optional_panel`)

| Панель | Статус | Причина |
|---|---|---|
| `Berka` | `unavailable` | Требуется внешний доступ к БД / Kaggle-зеркалу; нет локального кэша |
| `Rossmann` | `unavailable` | Нет локальной копии; внешний GitHub/Kaggle-источник не кэширован |
| `Low Carbon London` | `unavailable` | Архив London Datastore требует внешнего скачивания; нет локального кэша |

Графики: [`results/figures/sp500_sectors.png`](results/figures/sp500_sectors.png), [`results/figures/bdg2_site_and_type.png`](results/figures/bdg2_site_and_type.png), [`results/figures/stocks_in_buildings.png`](results/figures/stocks_in_buildings.png).

---

## 4. Выводы и ограничения

**Что подтвердилось:**
- После удаления рыночного фактора Spearman-вариант `DistLagFuse` (`plscan_dist`, `sc=0, ord=0`) достигает `0.5298` (день) и `0.4296` (неделя) на секторах GICS, обходя все `unknown_k`-бейзлайны, включая `kmeans_znorm` (`0.4954` / `0.3848`).
- При инъекции 251 акции в BDG2 `DistLagFuse` и `DistLabelLagFuse` дают **нулевое смешение** (`foreign_in_host=0`, `host_in_foreign=0`, `foreign_in_any_mixed_strict=0`), тогда как `kmeans_znorm`, `kshape` и `kasba` смешивают 34–251 акций со зданиями.

**Отрицательные результаты (честно):**
- **Доминирование общего фактора на сырых доходностях S&P 500:** стандартная смесь `1:2:1` даёт лишь `0.0594` (день) / `0.0686` (неделя), так как каналы `scattering` и `ordinal` реагируют на обще-рыночную волатильность.
- **Синхронная кластеризация площадки BDG2:** `kmeans_znorm` (`0.3368` `unknown_k` на дневной сетке) превосходит `DistLagFuse` (`0.2210` для `1:2:1`, `0.2984` для Spearman-only), так как метка `site_id` определяется синхронностью расписаний и погоды.
- **Неинформативный второй канал (`chilledwater`) для типа здания BDG2:** добавление второго счётчика снижает ARI `DistLagFuse` с `0.1149` (`D=1`) до `0.0913` (`D=2`), а `DistLabelLagFuse` — с `0.1149` до `0.0554`.
- **Низкий `ari_all` при отделении акций (`0.0470` против `0.1518` у `catch22_hdbscan`):** `DistLagFuse` объединяет 194 акции в чистые «акционные» кластеры (и 57 в `-1`), что идеально по `mixing_majority` (`0` ошибок), но штрафуется метрикой `ari_all`, считающей все `y=-1` синглтонами.

**Ограничения:**
- Опциональные панели (`Berka`, `Rossmann`, `Low Carbon London`) недоступны в локальном кэше (`status="unavailable"`).
- 4 запуска `kasba` (`unknown_k` на дневных панелях `sp500_daily_raw`, `sp500_daily_market_removed`, `bdg2_site_daily` и `bdg2_stocks_injected_daily`) превысили единый лимит `7 200` с (`status="timeout"`), тогда как остальные 10 из 14 таймаутов Прохода 1 уложились в Проход 2 (`8 ok` в окне `600–7200` с и `2 ok` < `600` с).

---

## 5. Как воспроизвести

```bash
# Проход 1: полный прогон с отсечкой 600 с (пишет артефакты в results/)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python benchmarks/real_panels/run.py --outer-workers 4 --timeout-sec 600

# Проход 2: догон таймаутов с единым лимитом 7 200 с (PROTOCOL.md §7.3)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python benchmarks/real_panels/run.py --outer-workers 2 --timeout-sec 7200 --rerun-errors

# Пересборка и проверка демо-ноутбука
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace benchmarks/real_panels/demo.ipynb

# Валидация структуры
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py benchmarks/real_panels --single
```
