# Базовая линейка синтетических бенчмарков (`synthetic_v04_core`)

| Поле | Значение |
|---|---|
| **Статус** | `done` |
| **Дата** | `2026-11-21` |
| **Версия `distfuse`** | `0.4.1` |
| **Сплит / утечка** | `dev` (`SYNTH_DEV_SEEDS = 202611001..202611005`; `holdout3` не использовался) |
| **Связанный шаг плана** | `docs/arxiv-v1-plan.md` → Шаг `2.1` |
| **Демо-ноутбук** | [`demo.ipynb`](demo.ipynb) |
| **Скрипт полного прогона** | [`run.py`](run.py) |
| **Время расчёта** | `~94 мин (outer_workers=4, BLAS=1, 250 jobs / 1750 runs)` |

---

## 1. Цель и гипотеза

Пересчитать базовую синтетическую линейку DistFuse (`PROTOCOL.md` §5.2) на чистой версии `distfuse 0.4.1` по 5 замороженным `dev`-сидам (`SYNTH_DEV_SEEDS`), чтобы:
1. Количественно сравнить **`0.4.1` (`preprocess="log"`, автокалибровка PLSCAN `distance`/`size`, Stage 2 `lag="auto_tune"` vs `"auto"` vs `None`)** с историческим бейзлайном **`0.3.0` (`preprocess="legacy"`, фиксированные `30/10`, `lag=10`)** на малых, средних и крупных выборках.
2. Проверить поведение `DistLagFuse` и `DistLabelLagFuse` при росте числа каналов `D` (в режимах `shared` и `distractor`), числа объектов `N` и длины ряда `T` с фоном (`bg`) и без фона (`nobg`).

---

## 2. Данные и протокол

- **Данные (`distfuse.datasets.synthetic`, 5 seeds `202611001..202611005`, `bg` и `nobg`):**
  - `HIST-1D` (`20` классов, `N=4800` `bg` / `4000` `nobg`, `T=500`, `D=1`);
  - `HIST-2D` (`100` классов, `N=8800` `bg` / `8000` `nobg`, `T=500`, `D=2`);
  - `D-sweep`: `make_scaling(D, scenario, seed, n_per_class=40)` для `scenario ∈ {"shared", "distractor"}`, `D ∈ {1, 2, 4, 8, 16, 32}` (`N=960` `bg` / `800` `nobg`);
  - `N-sweep`: `make_scaling(2, "shared", seed, n_per_class=npc)` для `npc ∈ {5, 10, 20, 40, 80, 160}` (`N ∈ {120..3840}` `bg` / `{100..3200}` `nobg`);
  - `T-sweep`: `make_scaling(2, "shared", seed, n_per_class=40, scale=4)` + `aggregate(x, T_target)` для `T_target ∈ {125, 250, 500, 1000, 2000}`.
  - *Ограничение бюджета:* `HIST-3D` (`N=20,000` `bg`, `18,000` `nobg`) исключён из 5-сидового прогона в [`run.py`](run.py) (`--skip-hist3d`), так как однопоточное построение матриц `DistanceMatrices(views=True)` на `N=20,000` превысило >5.5 мин на 1 seed (более 25–30 мин суммарно, вне ~10-минутного бюджета на сценарий).
- **Сравниваемые методы (`mode="unknown_k"`, `noise="background"` для `bg`, `noise="assign"` для `nobg`):**
  - `distlagfuse_v041_dist_autotune`: `DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="distance", stage2=SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None))`
  - `distlagfuse_v041_size_autotune`: то же с `persistence_measure="size"`
  - `distlagfuse_v041_dist_autolag`: `DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="distance")` (дефолт `lag="auto"`)
  - `distlagfuse_v041_shift1_autotune`: `SpearmanDistance(lag="auto")` в Stage 1 + PLSCAN `distance` + Stage 2 `auto_tune`
  - `distlabellagfuse_v041_dist_autotune`: `DistLabelLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="distance", stage2=SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None))`
  - `distlagfuse_v041_noshift`: PLSCAN `distance` + `stage2=SpearmanDistance(lag=None, denoise_window=7, preprocess=None)`
  - `distlagfuse_v030_legacy_30_10`: `preprocess="legacy"` на Stage 1 (`Spearman`, `Scattering`), фиксированные `30/10`, Stage 2 `SpearmanDistance(lag=10)`
- **Метрики:** `ari_all` (главная при `bg`), `ari_strict` (главная при `nobg`), `runtime_sec`, агрегация **медиана ± IQR (`Q75 - Q25`)** по 5 seeds. Все 1,750/1,750 прогонов завершились со статусом `ok`.

---

## 3. Ключевые результаты

Все числа ниже извлечены программно из [`results/summary.csv`](results/summary.csv) / [`results/metrics.json`](results/metrics.json) и совпадают с выводами [`demo.ipynb`](demo.ipynb) (медиана ± IQR по 5 `dev`-сидам):

| Сценарий | Метрика | `0.4.1 dist + auto` | `0.4.1 dist + auto_tune` | `0.4.1 size + auto_tune` | `0.4.1 LabelLag + auto_tune` | `0.3.0 legacy (30/10)` |
|---|---|---:|---:|---:|---:|---:|
| `HIST-1D` (`bg`) | `ARI_all` | **0.9591 ± 0.0126** | 0.8216 ± 0.0312 | 0.8168 ± 0.0656 | 0.8216 ± 0.0312 | 0.8566 ± 0.0711 |
| `HIST-1D` (`nobg`) | `ARI_strict` | **0.9823 ± 0.0052** | 0.8613 ± 0.0410 | 0.8766 ± 0.0431 | 0.8613 ± 0.0410 | 0.8871 ± 0.0145 |
| `HIST-2D` (`bg`) | `ARI_all` | **0.9709 ± 0.0058** | 0.9325 ± 0.0085 | 0.9529 ± 0.0068 | 0.7917 ± 0.0337 | 0.9353 ± 0.0073 |
| `HIST-2D` (`nobg`) | `ARI_strict` | **0.9903 ± 0.0017** | 0.9679 ± 0.0030 | 0.9633 ± 0.0035 | 0.8000 ± 0.0793 | 0.9574 ± 0.0216 |
| `N-sweep/npc=5` (`bg`) | `ARI_all` | 0.5571 ± 0.1495 | **0.6711 ± 0.1495** | **0.6711 ± 0.1337** | 0.5513 ± 0.0583 | 0.0000 ± 0.0000 |
| `N-sweep/npc=160` (`bg`) | `ARI_all` | **0.9945 ± 0.0056** | 0.9654 ± 0.0114 | 0.9362 ± 0.0059 | 0.7529 ± 0.0244 | 0.9877 ± 0.0453 |
| `D-sweep/shared/D=4` (`bg`) | `ARI_all` | 0.9865 ± 0.0055 | 0.9865 ± 0.0055 | 0.9894 ± 0.0099 | 0.7796 ± 0.0455 | **0.9960 ± 0.0092** |
| `D-sweep/shared/D=32` (`bg`) | `ARI_all` | 0.7519 ± 0.0462 | **0.7926 ± 0.1879** | 0.7252 ± 0.2098 | 0.0000 ± 0.0923 | 0.7872 ± 0.0591 |
| `D-sweep/distractor/D=4` (`bg`) | `ARI_all` | 0.0304 ± 0.0171 | 0.0634 ± 0.0059 | 0.0519 ± 0.0441 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

Графики сохранены в [`results/figures/hist_v030_vs_v041.png`](results/figures/hist_v030_vs_v041.png), [`results/figures/d_sweep_shared_vs_distractor.png`](results/figures/d_sweep_shared_vs_distractor.png) и [`results/figures/nt_sweep_scaling.png`](results/figures/nt_sweep_scaling.png).

---

## 4. Выводы и ограничения

**Что подтвердилось:**
- **Автокалибровка PLSCAN (`0.4.1`) устраняет провал `0.3.0 (30/10)` на малых классах:** на `N-sweep/npc=5` (`bg`) `0.3.0` полностью коллапсирует (`0.0000`), тогда как `0.4.1 dist + auto_tune` достигает `0.6711 ± 0.1495` (`+0.6711`).
- **`0.4.1 dist + auto` (дефолтный Stage 2 `lag="auto"`, без `denoise_window=7`) стабильно превосходит `0.3.0` на `HIST-1D/2D`:** `+0.1025` на `HIST-1D (bg)` (`0.9591` vs `0.8566`), `+0.0951` на `HIST-1D (nobg)` (`0.9823` vs `0.8871`), `+0.0356` на `HIST-2D (bg)` (`0.9709` vs `0.9353`) и `+0.0329` на `HIST-2D (nobg)` (`0.9903` vs `0.9574`).
- **Stage 2 сдвиги (`auto` / `auto_tune`) необходимы:** отключение сдвига (`noshift`) теряет до `-0.1878` на `HIST-1D (bg)` (`0.7713` vs `0.9591`) и `-0.1019` на `HIST-2D (bg)` (`0.8690` vs `0.9709`).

**Где метод просел / что не сработало (честно):**
- **`denoise_window=7, preprocess=None` в `auto_tune` ухудшает высокочастотные `HIST`-ряды:** на `HIST-1D (bg)` `auto_tune` уступает `auto` (`0.8216` vs `0.9591`, `-0.1374`), так как сглаживание размывает мелкие гармонические различия вариантов.
- **`DistLabelLagFuse` деградирует при большом `D`:** при `D=32 (shared, bg)` падает до `0.0000 ± 0.0923` (против `0.7926` у `DistLagFuse`).
- **`distractor` (`D >= 4`):** все варианты с равномерным усреднением каналов деградируют до `ARI_all <= 0.0649`.

**Ограничения эксперимента:**
- `HIST-3D` (`N=20,000`) исключён из 5-сидового прогона по лимиту времени (>5.5 мин на 1 `views=True` матрицу); проверены 25 сценариев (`1,750` прогонов).

---

## 5. Как воспроизвести

```bash
# Полный прогон 25 сценариев × 2 режима фона × 5 dev-сидов (пишет в results/)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python benchmarks/synthetic_v04_core/run.py --skip-hist3d --outer-workers 4

# Пересборка и проверка демо-ноутбука
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace benchmarks/synthetic_v04_core/demo.ipynb
```
