# Эксперименты и доказательная база DistFuse

Здесь собраны тематические исследования пакета [`distfuse`](../distfuse/README.md): новые стандартизованные группы экспериментов (для подготовки публикации по плану [`docs/arxiv-v1-plan.md`](../docs/arxiv-v1-plan.md)) и сохранённая доказательная база презентации [`presentation/DistFuse.pptx`](../presentation/DistFuse.pptx) версий `0.3.0–0.4.0`.

- **Стандартизованные массовые бенчмарки (UEA, UCR, синтетика `0.4.1`, реальные панели):** перенесены в корневую директорию [`benchmarks/`](../benchmarks/README.md).
- **Стандарт оформления экспериментов и бенчмарков:** [`.agents/skills/experiment-layout/SKILL.md`](../.agents/skills/experiment-layout/SKILL.md).

> **Если хотите сначала быстро посмотреть метод в действии** (за ~30–60 секунд на чистом API `distfuse`, без тяжёлых кэшей), начните с демо-ноутбука [`examples/demo.ipynb`](../examples/demo.ipynb).

---

## Новые стандартизованные группы экспериментов

Каждая тематическая группа ведётся по скиллу [`experiment-layout`](../.agents/skills/experiment-layout/SKILL.md) (отдельная поддиректория на каждый вопрос с `README.md`, выполненным `demo.ipynb`, при необходимости `run.py` и `results/`):

| Группа | Содержание | Навигация |
|---|---|---|
| `autocalibration/` | Беспараметрический выбор порогов без меток (`PLSCAN`, `DBCV`, `DISCO`, `A5m`) и однократная проверка `holdout3` | [`autocalibration/README.md`](autocalibration/README.md) |
| `ablations/` | Абляция компонент stage 1/2, способов слияния (`ECDF` vs `z-norm`/`min-max`), правила фона и кривые риск–покрытие (`-1` vs `-2`) | [`ablations/README.md`](ablations/README.md) |
| `mechanisms/` | Стресс-тесты (дисбаланс `20:1`, нециклические сдвиги, дистракторы) и разбор коллапса фона при большом `D` на реальных данных | [`mechanisms/README.md`](mechanisms/README.md) |
| `scalability/` | Профилирование wall-time, пиковой RAM, диска по `N/T/D` и проверка точности выборочной ECDF (`N > exact_max_n`) | [`scalability/README.md`](scalability/README.md) |

---

## Сохранённая доказательная база презентации (`v0.3.0–0.4.0`)

Следующие директории оставлены на своих исходных путях для совместимости со ссылками презентации [`presentation/DistFuse.pptx`](../presentation/DistFuse.pptx) и тестами [`distfuse/tests/test_stage1_auto.py`](../distfuse/tests/test_stage1_auto.py).

| Подпапка | Содержание | Главный вход |
|---|---|---|
| [`synthetic/`](synthetic/) | Полный прогон собственной синтетики (HIST-1D/2D/3D, D/N/T-sweep, dev/holdout) и отбор вариантов | [`combination_promo.ipynb`](synthetic/combination_promo.ipynb) |
| [`benchmarks/`](benchmarks/README.md) | Проверка на публичных данных (UCR/UEA, S&P 500, Building Data Genome 2) + общий код [`common.py`](benchmarks/common.py) | [`benchmarks/README.md`](benchmarks/README.md), [`datasets.md`](benchmarks/datasets.md) |
| [`benchmarks/autocal/`](benchmarks/autocal/README.md) | Честный один прогон с автопорогом без меток (`min_cluster_size="auto"`) на UCR, S&P 500, BDG2, «общей динамике» и симметричный `k-means` | [`autocal/README.md`](benchmarks/autocal/README.md) |
| [`investigations/`](investigations/README.md) | Точечные доказательные проверки отдельных выводов и трёхступенчатый отбор правила `"auto"` / PLSCAN | [`investigations/README.md`](investigations/README.md) |

### Соответствие слайдам презентации

| Раздел / слайд презентации | Источник в репозитории |
|---|---|
| Синтетика, протокол v2, отбор вариантов, таблица «Варианты: числа» | [`synthetic/combination_promo.ipynb`](synthetic/combination_promo.ipynb) (протокол v2) |
| Несколько рядов и фон при `D = 16 / 32` (21-я группа из фона) | [`investigations/background_high_d.ipynb`](investigations/background_high_d.ipynb) |
| Отделение акций среди зданий (метрика по большинству и разбор `flat_bin`) | [`benchmarks/bdg2.ipynb`](benchmarks/bdg2.ipynb), [`investigations/flat_bin_stocks.ipynb`](investigations/flat_bin_stocks.ipynb) |
| Внешние датасеты (UCR/UEA, S&P 500, BDG2) — первая проверка и обзор | [`benchmarks/datasets.md`](benchmarks/datasets.md), [`ucr_bundled.ipynb`](benchmarks/ucr_bundled.ipynb), [`sp500.ipynb`](benchmarks/sp500.ipynb), [`bdg2.ipynb`](benchmarks/bdg2.ipynb) |
| Автопорог без меток (`min_cluster_size="auto"`): отбор на синтетике и переход к PLSCAN | [`investigations/stage1_autocalibration.ipynb`](investigations/stage1_autocalibration.ipynb), [`stage1_autocalibration_r2.ipynb`](investigations/stage1_autocalibration_r2.ipynb), [`stage1_autocalibration_r3.ipynb`](investigations/stage1_autocalibration_r3.ipynb) |
| Автопорог и симметричное сравнение с `k-means` на реальных данных и «общей динамике» | [`benchmarks/autocal/README.md`](benchmarks/autocal/README.md) (`ucr`, `sp500`, `bdg2`, `common_factor`, `kmeans_best_k`) |
| Происхождение `ordinal patterns` и обработка ничьих | [`investigations/ordinal_provenance.ipynb`](investigations/ordinal_provenance.ipynb) |
