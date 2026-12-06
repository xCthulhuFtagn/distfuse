# Эксперименты: масштабируемость и аппроксимации (`scalability`)

Группа экспериментов по профилированию вычислительной сложности (wall-time, пиковая RAM, временные файлы на диске) и проверке точности приближённой выборочной `float32` ECDF при росте `N`, `T` и `D` в рамках плана [`docs/arxiv-v1-plan.md`](../../docs/arxiv-v1-plan.md).

---

## Навигация по экспериментам

| Эксперимент | Демо | Статус | Что проверяет | Главный вывод / метрика |
|---|---|---|---|---|
| [`runtime_memory_and_approx_ecdf`](runtime_memory_and_approx_ecdf/README.md) | [`demo.ipynb`](runtime_memory_and_approx_ecdf/demo.ipynb) | `done` | Замеры времени, пиковой RAM и диска по сеткам `N ∈ [200..20000]`, `T ∈ [100..2000]`, `D ∈ [1..32]`, покомпонентный breakdown, сравнение с `KASBA`/`KShape`/`catch22_plscan`/`kmeans_znorm` и точность выборочной ECDF (`N > exact_max_n`, 4 млн пар) | `N=20000`: `611.97 с`, `6.58 GB` RSS, `6.10 GB` диск; линейно по `D` (`1.31→34.58 с`, диск `30.52 MB`); быстрее `KShape` (`6.3×` на `N=5000`) и `KASBA` (`25.9×` на `N=5000` без таймаута); approx ECDF: `ARI(exact,approx) >= 0.9968`, `p99 |ΔD| <= 3.2e-4`, `-1.30 GB` RSS на `N=10000` |

---

## Общие замечания и зависимости

- Общий код раннера замеров времени/RAM и обёрток бейзлайнов размещается в [`benchmarks/common/`](../../benchmarks/common/__init__.py).
- Профилирование выполняется на синтетике `dev`-сплита с контролем числа потоков (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`).
- Проверка структуры этой группы:
  ```bash
  python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/scalability
  ```
