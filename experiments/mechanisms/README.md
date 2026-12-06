# Эксперименты: механизмы и стресс-тесты (`mechanisms`)

Группа точечных аналитических исследований внутренних механизмов, границ применимости и стресс-тестов метода DistFuse (дисбаланс размеров классов, нециклические сдвиги, дистракторы и феномен коллапса фона при росте числа каналов `D`) согласно плану [`docs/arxiv-v1-plan.md`](../../docs/arxiv-v1-plan.md).

---

## Навигация по экспериментам

| Эксперимент | Демо | Статус | Что проверяет | Главный вывод / метрика |
|---|---|---|---|---|
| [`stress_imbalance_and_shifts`](stress_imbalance_and_shifts/README.md) | [`demo.ipynb`](stress_imbalance_and_shifts/demo.ipynb) | `done` | Три стресс-теста: дисбаланс классов `20:1` (`10..200` объектов + `20%` фона), нециклические сдвиги без `np.roll` (`jitter ±0..±20`) и кривая деградации по доле дистракторов (`D = 8, 16`, полезные каналы `100%..12.5%`) | Дисбаланс `20:1`: `PLSCAN(dist)` `ARI_all = 0.9931` (`small_recall = 1.0000`, `small_purity = 1.0000`, vs `kmeans_znorm` `0.7025`). Нециклические сдвиги (`J=10/20`, `bg`): `stage2(auto)` `0.8813 / 0.8134` vs `nolag` `0.7662 / 0.6657`. Дистракторы (`D=8/16`, `75%` когерентных): `DistLagFuse` `0.9791 / 0.9067` (при `DLF = 0.0000` на любых дистракторах) |
| [`high_d_background_collapse_real`](high_d_background_collapse_real/README.md) | [`demo.ipynb`](high_d_background_collapse_real/demo.ipynb) | `done` | Аналитика $1/\sqrt{D}$ сжатия и затухания $p^D$ на синтетике (`D=1..32`) + проверка коллапса фона на `Public UEA` (`D=2..64`) и `BDG2` (`D=2`, + `S&P 500`) по 8 методам | Синтетика (`D=8/16`): `min_ms` восстанавливает `L`-единогласие (`0.1750→0.6500` / `0.0125→0.4125`) и снижает `pure-bg` (`0.7125→0.2875` / `0.9563→0.5437`). Реальные данные (48 прогонов): `snf_cluster` `pure-bg=0.6494`, `DistLagFuse(LR, min_ms)` `0.5022` (`cov=0.7528`, `ARI_all=0.2021`), `DistLabelLagFuse` `0.0000` ценой `cov=0.3090` |

---

## Общие замечания и зависимости

- Общий код загрузчиков, генерации фона и бейзлайнов размещается в [`benchmarks/common/`](../../benchmarks/common/__init__.py); списки датасетов и seeds — в `benchmarks/PROTOCOL.md`.
- Ранняя проверка этого явления на синтетике для презентации сохранена в [`../investigations/background_high_d.ipynb`](../investigations/background_high_d.ipynb).
- Для воспроизводимости фиксируйте `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` и не используйте данные/seeds `holdout3`.
- Проверка структуры этой группы:
  ```bash
  python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/mechanisms
  ```
