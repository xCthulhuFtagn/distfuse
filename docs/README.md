# Документация и исследовательские заметки

Текстовые материалы проекта: план публикации, теория, обзоры методов из смежных областей и рабочие планы доработок, из которых вырос пакет [`distfuse`](../distfuse/README.md).

## Актуальное и вспомогательное

| Файл | О чём |
|---|---|
| [`arxiv-v1-plan.md`](arxiv-v1-plan.md) | Пошаговый мастер-план подготовки `arXiv v1` (с чекбоксами, владением файлами и протоколом `holdout3`) |
| [`v0.5-roadmap.md`](v0.5-roadmap.md) | План развития `distfuse v0.5.0` / `arXiv v2` |
| [`illustrations.md`](illustrations.md) | Единый сценарий и промпты иллюстраций к [`experiments/synthetic/combination_promo.ipynb`](../experiments/synthetic/combination_promo.ipynb) (аналогия со студией звукозаписи) |

## Теория (`theory/`)

| Файл | О чём |
|---|---|
| [`theory/Lecture.md`](theory/Lecture.md) | Введение в вейвлеты: от преобразования Фурье через CWT к DWT и каскаду Малла |
| [`theory/SCATTERING.md`](theory/SCATTERING.md) | Wavelet Scattering Transform: от базовой интуиции до применения в кластеризации временных рядов |

## Исследовательские обзоры и планы (`research/`)

Документы фиксируют ход исследования до оформления пакета `distfuse 0.3.0` (в хронологическом порядке от ранних заметок к финальной архитектуре):

| Файл | О чём |
|---|---|
| [`research/report_rmse_vs_wavelet.md`](research/report_rmse_vs_wavelet.md) | Раннее сравнение RMSE и вейвлетов на базовой и «хардкорной» синтетике |
| [`research/ts_embedding_recommendations.md`](research/ts_embedding_recommendations.md) | Обзор представлений временных рядов для кластеризации клиентов |
| [`research/ts_clustering_notes.md`](research/ts_clustering_notes.md) | Место метода среди аналогов и путь к `sklearn`-подобному API |
| [`research/scattering_improvement_plan.md`](research/scattering_improvement_plan.md) | План доработок stage 2 (`engine_auto`), допуска сдвига и календарной структуры |
| [`research/distfuse_rejections_v2_plan.md`](research/distfuse_rejections_v2_plan.md) | Разбор отказов DistFuse, переход к трёхзначному выходу (`k / −1 / −2`) и реформа метрик |
| [`research/cross_domain_signal_clustering.md`](research/cross_domain_signal_clustering.md) | Большой междисциплинарный обзор кластеризации сигналов (сейсмология, ЭЭГ, спайк-сортинг, астрофизика; отсюда пришли ordinal patterns §7.1) |
| [`research/cross_domain_improvements_plan.md`](research/cross_domain_improvements_plan.md) | План внедрения улучшений U1–U10 по мотивам междисциплинарного обзора |
| [`research/distfuse_vs_proven_methods.md`](research/distfuse_vs_proven_methods.md) | Сводка: как DistFuse соотносится с проверенными методами из других областей |
