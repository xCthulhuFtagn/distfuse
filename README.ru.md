> **English version (default):** [`README.md`](README.md) · **Package API (EN):** [`distfuse/README.md`](distfuse/README.md)

# DistFuse

Кластеризация многомерных панелей временных рядов с явным выделением фона и воздержанием, в стиле `scikit-learn` (версия `0.4.0`).

У каждого объекта есть один или несколько временных рядов (каналов). Метод делит объекты на классы похожего поведения с инвариантностью к масштабу и допуском на сдвиг по времени, а каждому объекту выдаёт один из трёх ответов:

| Метка | Смысл |
|---|---|
| `k ≥ 0` | уверенно назначенный класс |
| `−1` | **фон** — объект без выраженного поведения |
| `−2` | **«не знаю»** — не фон, но класс уверенно не назначен |

---

## Быстрый старт

```bash
pip install -e .              # установка пакета distfuse
pip install -e ".[test]"      # с pytest для тестов
```

```python
from distfuse import DistLagFuse, evaluate
from distfuse.datasets import make_scaling

X, y = make_scaling(2, "shared", 202609701, 40)  # (960, 500, 2): 20 классов + 160 фоновых
est = DistLagFuse().fit(X)
print(est.n_clusters_, est.n_background_, est.n_abstain_)
print(evaluate(y, est.labels_))
```

- **Интерактивная демка (начать отсюда):** [`examples/demo.ipynb`](examples/demo.ipynb) — короткий и наглядный разбор метода, всех трёх вариантов из презентации, автопорога и пайплайнов `sklearn` на пакете `distfuse 0.4.0`.
- **Полная документация пакета:** [`distfuse/README.ru.md`](distfuse/README.ru.md).

---

## Презентация и доказательная база экспериментов

Итоговая колода на 30 слайдов — [`presentation/DistFuse.pptx`](presentation/DistFuse.pptx) (описание, исходники и пересборка — в [`presentation/README.md`](presentation/README.md)). Все эксперименты собраны в [`experiments/`](experiments/README.md):

| Раздел презентации | Где смотреть | Что внутри |
|---|---|---|
| Обзор метода, режимы и API | [`examples/demo.ipynb`](examples/demo.ipynb) | Компактная демка на пакете `distfuse 0.4.0` с графиками |
| Синтетика, протокол и отбор вариантов | [`experiments/synthetic/combination_promo.ipynb`](experiments/synthetic/combination_promo.ipynb) | Полный прогон синтетики (HIST, D/N/T-sweep, dev/holdout) и выбор вариантов |
| Внешние датасеты (UCR/UEA, S&P 500, BDG2) | [`experiments/benchmarks/`](experiments/benchmarks/README.md) | Ноутбуки `ucr_bundled`, `sp500`, `bdg2`, сводка [`datasets.md`](experiments/benchmarks/datasets.md) |
| Автокалибровка порогов без меток (`"auto"`) | [`experiments/benchmarks/autocal/`](experiments/benchmarks/autocal/README.md) | Честный прогон без меток на UCR, S&P 500, BDG2, «общей динамике» и симметричный `k-means` |
| Точечные разборы выводов и механизмов | [`experiments/investigations/`](experiments/investigations/README.md) | Фон при 16/32 каналах (`background_high_d`), акции среди зданий (`flat_bin_stocks`), происхождение ordinal (`ordinal_provenance`), отбор автопорога (`stage1_autocalibration*`) |

---

## Структура репозитория

```text
distfuse/
├── README.md                  # эта страница
├── pyproject.toml             # конфигурация пакета distfuse и pytest
├── distfuse/                  # Python-пакет (кластеризаторы, расстояния, препроцессинг, признаки, тесты)
├── examples/                  # наглядный демо-ноутбук по мотивам презентации
│   └── demo.ipynb
├── benchmarks/                # стандартизованные бенчмарки и единый протокол (arXiv v1)
│   ├── README.md              # сводная таблица бенчмарков (UEA, UCR, синтетика 0.4.1, реальные панели)
│   ├── PROTOCOL.md            # замороженный протокол, сплиты (вкл. holdout3) и метрики
│   ├── common/                # общий движок загрузчиков, генераторов фона, бейзлайнов и статистики
│   └── data/                  # локальные скачанные данные и кэши (в .gitignore)
├── experiments/               # тематические эксперименты и доказательная база презентации
│   ├── README.md              # навигация по новым группам и сохранённой базе презентации
│   ├── autocalibration/       # подбор порогов без меток (PLSCAN, DBCV, DISCO) и проверка holdout3
│   ├── ablations/             # абляции компонент, слияния каналов и кривые риск–покрытие
│   ├── mechanisms/            # стресс-тесты и разбор коллапса фона при большом D
│   ├── scalability/           # профилирование времени/памяти и точность выборочной ECDF
│   ├── synthetic/             # [база презы] combination_promo.ipynb + combinations_v1_reference.json
│   ├── benchmarks/            # [база презы] ранние публичные датасеты, autocal/, common.py
│   └── investigations/        # [база презы] точечные проверки выводов и отбор автопорога
├── presentation/              # презентация DistFuse.pptx, HTML-слайды, генератор SVG и линтер
└── docs/                      # теоретические конспекты, исследовательские обзоры и планы
```

- [`distfuse/README.ru.md`](distfuse/README.ru.md) — полное руководство по пакету `distfuse 0.4.1`
- [`benchmarks/README.md`](benchmarks/README.md) — стандартизованные бенчмарки и общий движок [`benchmarks/common/`](benchmarks/common/__init__.py)
- [`experiments/README.md`](experiments/README.md) — навигация по новым группам экспериментов ([`autocalibration/`](experiments/autocalibration/README.md), [`ablations/`](experiments/ablations/README.md), [`mechanisms/`](experiments/mechanisms/README.md), [`scalability/`](experiments/scalability/README.md)) и базе презентации
- [`presentation/README.md`](presentation/README.md) — устройство презентации, линтер и пересборка `.pptx`
- [`docs/README.md`](docs/README.md) — оглавление всех текстов, теорий и исследовательских заметок

---

## Проверки

```bash
pytest                                                                         # тесты пакета и побитовой эквивалентности
python presentation/lint_slides.py                                             # проверка формата слайдов презентации
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py benchmarks
python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/autocalibration
```
