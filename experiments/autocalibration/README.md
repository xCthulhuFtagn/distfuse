# Эксперименты: автокалибровка порогов (`autocalibration`)

Группа исследований беспараметрического выбора порогов и параметров DistFuse без опоры на истинные метки, а также однократная независимая проверка замороженной конфигурации на закрытом сплите `holdout3` по плану [`docs/arxiv-v1-plan.md`](../../docs/arxiv-v1-plan.md).

---

## Навигация по экспериментам

| Эксперимент | Демо | Статус | Что проверяет | Главный вывод / метрика |
|---|---|---|---|---|
| [`plscan_vs_dbcv_disco`](plscan_vs_dbcv_disco/README.md) | [`demo.ipynb`](plscan_vs_dbcv_disco/demo.ipynb) | `done` | Сравнение `PLSCAN(distance)`, `PLSCAN(size)`, `PLSCAN(35log)`, `DBCV`, `DISCO`, `A5m` и `30/10` на 210 `dev`-наборах (включая дисбаланс `20:1`) и аудит `min_ms` при `D ≥ 2` (`95` наборов) | Заморожен дефолт `persistence_measure="distance"` + `models.py:193` `min_ms` (ранг #1 `3.066`, `93/69/48` vs `size`, Wilcoxon `p = 2.15e-05`; `min_ms` даёт `+0.2545` к `bg_F1`, `95/95` побед) |
| [`holdout3_verification`](holdout3_verification/README.md) | [`demo.ipynb`](holdout3_verification/demo.ipynb) | `done` | Однократный честный подтверждающий прогон замороженного дефолта `distfuse` (`v0.4.1-paper-freeze` / `c384a42`, `2,704/2,712 ok`, `8 timeout >7200s`) на закрытом сплите `holdout3` (синтетика `202699001..202699005`, 6 UEA + 6 UCR чистых и с `+30%` фоном) | Synth **#1** (`3.36`, `p=4.23e-104`, `min_ms` `74/1/0` `bg_F1` `0.9041` vs `0.6667`, `D≥8` `20/0/0`); `UEA_HOLDOUT3` `+30%` bg **#1** All (`3.58`, `p=1.43e-07`) и Inter (`3.67`); Combined 12 real **#1** (`3.90`/`4.20`); честная граница `UCR_HOLDOUT3` `D=1` bg (ранг `5.14` ниже `DISCO 3.72`) *(Фаза 4.1)* |

---

## Общие замечания и зависимости

- Общий код селекторов порогов (`PLSCAN`, `DBCV`, `DISCO`, `A5m`), загрузчиков и статистики размещается в [`benchmarks/common/`](../../benchmarks/common/__init__.py); научный протокол и разделение `dev` / `holdout3` — в `benchmarks/PROTOCOL.md`.
- **Правило holdout3:** эксперимент `plscan_vs_dbcv_disco` выполняется строго на `dev`; к `holdout3_verification` запрещено приступать до заморозки всех алгоритмических решений по итогам Фаз 2–3.
- Для детерминированности расчётов фиксируйте `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`.
- Проверка структуры этой группы:
  ```bash
  python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/autocalibration
  ```
