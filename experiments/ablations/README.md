# Эксперименты: абляции и анализ 3-значного выхода (`ablations`)

Группа экспериментов по поэлементной абляции компонент `distfuse 0.4.1`, способов слияния каналов, стадий уточнения и исследованию кривых «риск–покрытие» для трёхзначного выхода (`k ≥ 0`, `-1` фон, `-2` «не знаю») в рамках плана [`docs/arxiv-v1-plan.md`](../../docs/arxiv-v1-plan.md).

---

## Навигация по экспериментам

| Эксперимент | Демо | Статус | Что проверяет | Главный вывод / метрика |
|---|---|---|---|---|
| [`component_and_fusion_ablation`](component_and_fusion_ablation/README.md) | [`demo.ipynb`](component_and_fusion_ablation/demo.ipynb) | `done` | Вклад компонент stage 1 (`sp`, `sc`, `ord`, пары, `1:2:1`), чувствительность к весам (`1:1:1`…`1:2:2`), `ECDF` vs `z-norm`/`min-max`, варианты stage 2 (`lag`) и правила фона (`None`/`L`/`R`/`LR`) на синтетике и `dev`-подмножестве UEA | `1:2:1` ECDF: `0.9665` med ARI (`0.7433` bg-F1) vs `z-norm` `0.9484`, `min-max` `0.9424`, `no_stage2` `0.4581`, `bg=None` `0.2418` bg-F1 *(Фаза 2.4)* |
| [`risk_coverage_abstention`](risk_coverage_abstention/README.md) | [`demo.ipynb`](risk_coverage_abstention/demo.ipynb) | `done` | Кривые `risk–coverage` (`ARI_signal` / `Pair-F1` vs `coverage`, AURC) при варьировании `conf` и `reject` против селективного отказа бейзлайнов (`k-means`, `catch22+HDBSCAN`); раздельный анализ `-1` (фон) vs `-2` («не знаю») | `DistLagFuse AURC_norm = 0.0004` (Synth) / `0.2257` (UEA+OOD) vs `kmeans` `0.3147`/`0.6472`; `N1` Synth prec `99.7%` *(Фаза 2.5)* |

---

## Общие замечания и зависимости

- Общий код загрузчиков, генераторов фона, бейзлайнов и расчёта метрик размещается в [`benchmarks/common/`](../../benchmarks/common/__init__.py); определения метрик и сплитов — в `benchmarks/PROTOCOL.md`.
- Все эксперименты этой группы выполняются только на `dev`/публичном сплите (без касания `holdout3`), с однопоточным BLAS/OMP/Numba (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`).
- Проверка структуры этой группы:
  ```bash
  python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/ablations
  ```
