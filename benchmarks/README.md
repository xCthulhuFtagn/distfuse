# Стандартизованные бенчмарки DistFuse

Верхнеуровневая директория для воспроизводимых массовых бенчмарков пакета [`distfuse`](../distfuse/README.md) и бейзлайнов на синтетических, архивных (UEA, UCR) и реальных панельных данных. Все прогоны строятся по единому замороженному протоколу [`PROTOCOL.md`](PROTOCOL.md) *(замораживается в задаче `0.5`)*, используют общий движок [`common/`](common/) ([`common/__init__.py`](common/__init__.py)) и оформляются по стандарту [`.agents/skills/experiment-layout/SKILL.md`](../.agents/skills/experiment-layout/SKILL.md) в рамках плана [`docs/arxiv-v1-plan.md`](../docs/arxiv-v1-plan.md).

---

## Навигация по бенчмаркам

| Бенчмарк | Демо | Статус | Что проверяет | Главный вывод / метрика |
|---|---|---|---|---|
| [`synthetic_v04_core`](synthetic_v04_core/README.md) | [`demo.ipynb`](synthetic_v04_core/demo.ipynb) | `done` | Пересчёт базовой синтетики (`HIST-1D/2D`, `D/N/T-sweep`, `bg`/`nobg`, 5 `dev` seeds, `1,750/1,750 ok`) на `0.4.1` vs `0.3.0 (legacy, 30/10)` | `0.4.1 dist+auto` на `HIST-1D/2D (bg)`: `0.9591`/`0.9709` vs `0.3.0` `0.8566`/`0.9353`; на `N-sweep/npc=5`: `0.4.1` `0.6711` vs `0.3.0` `0.0000` *(Фаза 2.1)* |
| [`uea_clean`](uea_clean/README.md) | [`demo.ipynb`](uea_clean/demo.ipynb) | `done` | Публичный архив UEA без фона (`18` наборов: `14` Core + `4` Extreme; `309/354 ok`, `45 timeout >7200s`): `unknown_k`, `oracle_k`, `lag` абляция, масштабный стресс, CD-диаграмма | `knn_leiden` Core ARI `0.4825` (ранг `2.6111`), `snf_cluster` `0.4213`, замороженный `distlagfuse_plscan_dist_assign` `0.3059` (мед. `12.91s` vs KASBA `746.42s`, Inter-10 `N=7` ранг `3.6429` > KASBA `5.5714`); масштаб `max|Δ|=0.0652` *(Фаза 3.1)* |
| [`uea_with_background`](uea_with_background/README.md) | [`demo.ipynb`](uea_with_background/demo.ipynb) | `done` | Главный бенчмарк статьи: `14` Core Public UEA + 3 типа фона (`OOD`, `IAAFT`, `singletons`) при `15%`/`30%`/`50%` (3 seeds; `2,684/2,730 ok`, `46 timeout >7200s`), 3-значные метрики, 9 CD-диаграмм, разбор `singletons` | `DistLagFuse (LR)` **#1** на `30%/50% IAAFT` (ранг `2.6429`/`1.5769`, `F*=0.4053`) и `30% singletons` (`2.8571`, `ari_all=0.4085`, `bg_f1=0.4306`, бьёт `5/6` сетки `p<=0.0419`); на `30% OOD` честная граница `leak=0.9071` (#2 `3.5714`, лучший `F* 0.3174`); `29.59s` (`23.4x` быстрее KASBA) *(Фаза 3.2)* |
| [`ucr_representative`](ucr_representative/README.md) | [`demo.ipynb`](ucr_representative/demo.ipynb) | `done` | Репрезентативный срез UCR (`34` публичных набора: чистый и `+30%` `OOD`/`IAAFT` фона; `1,255/1,292 ok`, `37 timeout >7200s`), сверка с `tsml-eval`, `(N,T,K)`-анализ, 4 CD-диаграммы | Замороженный `DistLagFuse (dist)` **#1** на Clean `unknown_k` (ранг `2.7059`, `8.10s` vs KASBA `409.65s`) и `+30% IAAFT` (ранг `2.3235`, `bg_f1=0.4921`); на `+30% OOD` **#1** на пересечении `N=23` (`3.0435`), лучший `ari_signal=0.1234`; сверка `tsml-eval` `r=0.9528–0.9890` *(Фаза 3.3)* |
| [`real_panels`](real_panels/README.md) | [`demo.ipynb`](real_panels/demo.ipynb) | `done` | Реальные панели (`S&P 500`, `BDG2`, проверка `Berka`/`Rossmann`/`Low Carbon London`, `120/124 ok`, `4 timeout >7200s`) на `0.4.1` со всеми бейзлайнами | S&P 500 без рынка: Spearman `0.5298`/`0.4296` vs `kmeans` `0.4954`/`0.3848`; BDG2+акции: `0/0` смешений; опциональные панели `unavailable` *(Фаза 3.5)* |

---

## Общие замечания и зависимости

- **Протокол и анти-утечка:** точные списки датасетов, seeds, правила подмешивания фона и закрытый сплит `holdout3` описаны в [`PROTOCOL.md`](PROTOCOL.md) *(замораживается в задаче `0.5`)*. Прикасаться к наборам и seeds из `holdout3` до Фазы 4 запрещено.
- **Общий код (`benchmarks/common/`):** загрузка данных, генерация фона, обёртки бейзлайнов, внутренние селекторы порогов, раннер и статтесты размещаются в [`common/`](common/) ([`__init__.py`](common/__init__.py)), без дублирования в поддиректориях бенчмарков.
- **Данные и окружение:** сырые датасеты и локальные кэши складываются в `data/` (каталог игнорируется git через `.gitignore`). Требования воспроизводимости: однопоточный BLAS/OMP/Numba (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`) и окружение из `benchmarks/env_versions.txt` (фиксируется в задаче `0.2`).
- **Ранние проверки презентации `v0.3.0–0.4.0`:** исходные ноутбуки для совместимости со слайдами сохранены в [`../experiments/benchmarks/`](../experiments/benchmarks/README.md).
- Проверка структуры этой группы:
  ```bash
  python3 .agents/skills/experiment-layout/scripts/validate_experiments.py benchmarks
  ```
