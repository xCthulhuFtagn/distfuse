"""Базовый класс кластеризаторов DistFuse в стиле scikit-learn.

Вход — панель рядов (n_objects, n_timestamps[, n_channels]), широкая таблица с колонками «канал__период» или готовые
матрицы ``PanelDistances`` (тогда ``distance="precomputed"``). Выход — ``labels_`` с тремя видами меток:
    k ≥ 0 — номер класса;
    −1    — объект заявлен фоном;
    −2    — воздержание: объект не фон, но класс ему уверенно не назначен.
"""
import time
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from threadpoolctl import threadpool_limits

from ..distances._storage import Scratch
from ..distances.channels import as_channel_distance
from ..distances.matrices import PanelDistances
from ..preprocessing.wide import as_panel
from ._background import ABSTAIN, BACKGROUND, three_valued
from ._stage1_auto import PERSISTENCE_MEASURES, check_pair
from ._stage2 import Stage2, flat_rows

STAGE1_METHODS = ("eom", "leaf")
NOISE_MODES = ("background", "assign")


def _precomputed(distance):
    return isinstance(distance, str) and distance == "precomputed"


class BaseDistFuse(ClusterMixin, BaseEstimator):
    """Общая часть кластеризаторов DistFuse: разбор входа и расстояний, временная папка для матриц N×N, сборка
    ``labels_``. Подклассы реализуют ``_fit_panel`` (матрицы строятся внутри и сразу освобождаются) и
    ``_fit_distances`` (готовые матрицы ``PanelDistances``; они не меняются и не удаляются).

    Общие параметры
    ---------------
    distance : расстояние, "precomputed" или None
        Расстояние stage 1. ``ChannelDistance`` — своё расстояние на своих каналах; ``FusedDistance`` или любое
        ``BaseDistance`` — одно и то же на каждом канале; None — ``FusedDistance()`` (Spearman, scattering и
        ordinal patterns 1 : 2 : 1) на каждом канале. "precomputed" — на вход подаётся ``PanelDistances``.
    stage2 : расстояние или None
        Расстояние stage 2 внутри групп stage 1 по самим рядам. None — ``SpearmanDistance(lag="auto",
        denoise_window=7, preprocess=None)`` на каждом канале, среднее по каналам (``lag="auto_tune"`` выбирает
        допуск сдвига из ``candidate_lags``, по умолчанию (0, 3, 10, 25), без меток отдельно для каждой группы
        stage 1). ``ChannelDistance`` ограничивает stage 2 нужными каналами; в stage 2 расстояния не ранжируются,
        если не обёрнуты в ``FusedDistance``.
    min_cluster_size, min_samples : int или {"auto", "distance", "size", "a5m"}, default 30, 10
        HDBSCAN stage 1. При `"auto"` (оба сразу) пороги выбираются без меток по дереву взаимной достижимости
        методом персистентности PLSCAN (Bot, McInnes, Aerts, 2025):
        - по умолчанию (`persistence_measure="distance"` или `min_cluster_size="auto"`) устойчивость сгустков
          измеряется перепадом расстояний в дереве связей — режим одинаково видит и малые, и крупные группы;
        - опция по размеру (`persistence_measure="size"` или `min_cluster_size="size"`, `min_samples="size"`)
          взвешивает устойчивость числом объектов в сгустке — консервативный режим против дробления на осколки
          (0% просадок Δ < −0.05 на всех 109 наборах синтетики);
        - `"a5m"` — прежнее правило плато раунда 2 (`select_thresholds`).
        Выбранные пороги — ``min_cluster_size_``, ``min_samples_``, диагностика — ``stage1_auto_``.
    persistence_measure : {"distance", "size"}, default "distance"
        Мера персистентности сгустков при `min_cluster_size="auto"`: `"distance"` (по умолчанию — по перепаду
        расстояний в дереве связей) или `"size"` (опция — с весом размера группы).
    stage1_method : {"eom", "leaf"}, default "eom"
    conf : float, default 0.8
        Доля голосов ближайших ядер, нужная для дораздачи в stage 2; иначе объект — воздержание (−2).
    noise : {"background", "assign"}, default "background"
        "assign" — для данных без фона: каждый объект без класса получает класс большинства среди 15 ближайших
        объектов с классом.
    exact_max_n : int, default 10000
        До этого N ECDF считается точно и матрицы хранятся во float64; выше — ECDF по выборке пар, float32.
    stage2_max_group : int, default 8000
        Группа stage 1 больше этого размера делится на подвыборке, остальные получают метки дораздачей.
    blas_threads : int или None, default 1
        Сколько потоков BLAS и OpenMP разрешить внутри ``fit``. Эталонные метки проверены при 1.
    scratch_dir : str или None
        Где создавать временную папку для матриц N×N.
    verbose : bool
    """

    _arch = "DF"

    def _check_params(self):
        if not (0 <= self.conf <= 1):
            raise ValueError(f"conf должен быть в [0, 1], получено {self.conf!r}")
        if self.stage1_method not in STAGE1_METHODS:
            raise ValueError(f"stage1_method должен быть одним из {STAGE1_METHODS}, получено {self.stage1_method!r}")
        if self.noise not in NOISE_MODES:
            raise ValueError(f"noise должен быть одним из {NOISE_MODES}, получено {self.noise!r}")
        if _precomputed(self.stage2):
            raise ValueError("stage2 считается по самим рядам и не бывает 'precomputed'")
        if getattr(self, "persistence_measure", "distance") not in PERSISTENCE_MEASURES:
            raise ValueError(f"persistence_measure должен быть одним из {PERSISTENCE_MEASURES}, "
                             f"получено {self.persistence_measure!r}")
        check_pair(self.min_cluster_size, self.min_samples, "min_cluster_size", "min_samples")

    def fit(self, X, y=None):
        """Кластеризовать X: панель, широкую таблицу или ``PanelDistances``. y игнорируется."""
        self._check_params()
        self.timings_ = {}
        if isinstance(X, PanelDistances):
            if not _precomputed(self.distance):
                raise ValueError("На вход пришли готовые матрицы (PanelDistances): задайте distance='precomputed'. "
                                 "Свои параметры расстояния кластеризатор к ним не применяет")
            if X.closed:
                raise ValueError("PanelDistances уже закрыт: матрицы удалены")
            x, names = X.panel, X.channel_names
            stage1 = None
            self.timings_["матрицы"] = X.timings.get("матрицы", 0.0)
        else:
            if _precomputed(self.distance):
                raise ValueError("distance='precomputed' ждёт PanelDistances от DistanceMatrices")
            x, names = as_panel(X)
            stage1 = as_channel_distance(self.distance).resolve(x.shape[2], names)
        n, length, dimension = x.shape
        self.n_timestamps_, self.n_channels_, self.channel_names_ = length, dimension, names
        stage2 = Stage2.from_distance(self.stage2, dimension, names)
        views = self._views(stage1, dimension, names)
        need = max([leaf.min_length() for r in (stage1, views) if r is not None
                    for e in r.entries for _, leaf, *_ in e.leaves] + [d.min_length() for _, d, _ in stage2.parts])
        if length < need:
            raise ValueError(f"Ряды длины {length} короче минимума {need} для этих расстояний")
        _warn_flat(x, stage2)
        started = time.perf_counter()
        limits = threadpool_limits(limits=self.blas_threads) if self.blas_threads else _NullContext()
        copies = (2 if stage1 is None else 8) + self._scratch_extra(dimension)
        with limits, Scratch(self.scratch_dir, n, copies=copies) as scratch:
            if stage1 is None:
                labels, source = self._fit_distances(X, stage2, scratch)
            else:
                labels, source = self._fit_panel(x, stage1, views, stage2, scratch)
        self.timings_["всего"] = time.perf_counter() - started
        self.partition_ = np.asarray(labels, dtype=np.int64)
        self.source_ = np.asarray(source, dtype=object)
        self.labels_ = three_valued(self.partition_, self.source_)
        self.n_clusters_ = int(np.unique(self.labels_[self.labels_ >= 0]).size)
        self.n_background_ = int((self.labels_ == BACKGROUND).sum())
        self.n_abstain_ = int((self.labels_ == ABSTAIN).sum())
        if self.verbose:
            print(f"{self.variant_name_}: N={n}, T={length}, D={dimension}, классов {self.n_clusters_}, "
                  f"фон {self.n_background_}, воздержание {self.n_abstain_}; "
                  + ", ".join(f"{k} {v:.1f} s" for k, v in self.timings_.items()))
        return self

    def fit_predict(self, X, y=None):
        """Кластеризовать X и вернуть ``labels_``."""
        return self.fit(X).labels_

    def _views(self, stage1, dimension, names):
        """Записи (взгляды) для правила фона или DistLabelLagFuse; None, если не нужны."""
        return None

    def _scratch_extra(self, dimension):
        """Сколько матриц N×N сверх обычного нужно на диске (автокалибровка: перемешанная матрица и др.)."""
        return 0

    def _fit_panel(self, x, stage1, views, stage2, scratch):
        raise NotImplementedError

    def _fit_distances(self, distances, stage2, scratch):
        raise NotImplementedError

    @property
    def variant_name_(self):
        return variant_name(self._arch, self.distance, self.stage2, getattr(self, "background_rule", None))


def _leaves_of(distance):
    """Все компоненты внутри расстояния любого вида (для имени варианта); None — по умолчанию stage 1."""
    from ..distances.base import BaseDistance
    from ..distances.channels import ChannelDistance
    from ..distances.fused import FusedDistance, default_components
    if distance is None:
        return [item for _, item in default_components()]
    if isinstance(distance, ChannelDistance):
        rest = distance.remainder
        if distance.channels is None and isinstance(rest, str) and rest == "error":
            rest = FusedDistance()                    # ChannelDistance() — FusedDistance() на каждом канале
        parts = [d for _, d, _ in (distance.channels or [])] + [rest]
        return [leaf for d in parts if not isinstance(d, str) for leaf in _leaves_of(d)]
    if isinstance(distance, FusedDistance):
        try:
            return [item for _, item, _ in distance.leaves()]          # только включённые компоненты
        except (TypeError, ValueError):
            return [item for _, item in (distance.components or default_components()) if not isinstance(item, str)]
    if isinstance(distance, BaseDistance):
        return [distance]
    return []


def variant_name(arch, distance, stage2, background_rule):
    """Имя варианта так, как оно записано в ноутбуках: «DistLagFuse+O+сдвиг1 · фон LR». Своя смесь расстояний
    дописывается в конце: «· веса sp:1 sc:0 ord:0», «· по каналам», «· готовые матрицы». С ``distance="precomputed"``
    имя не знает, из чего построены матрицы: «+O» ставится всегда, «+сдвиг1» — никогда."""
    from ..distances.channels import ChannelDistance
    from ..distances.fused import DEFAULT_WEIGHTS, FusedDistance
    from ..distances.ordinal import OrdinalDistance
    from ..distances.spearman import SpearmanDistance
    second = [SpearmanDistance(lag="auto")] if stage2 is None else _leaves_of(stage2)
    stage2_lag = any(isinstance(leaf, SpearmanDistance) and leaf.lag not in (None, 0) for leaf in second)
    first = [] if _precomputed(distance) else _leaves_of(distance)
    ordinal = _precomputed(distance) or any(isinstance(leaf, OrdinalDistance) for leaf in first)
    shift = any(isinstance(leaf, SpearmanDistance) and leaf.lag is not None for leaf in first)
    core = ("DistLabel" if arch == "DLF" else "Dist") + ("Lag" if stage2_lag else "") + "Fuse"
    core += ("+O" if ordinal else "") + ("+сдвиг1" if shift else "")
    name = core + (f" · фон {background_rule}" if background_rule else "")
    if _precomputed(distance):
        name += " · готовые матрицы"
    elif isinstance(distance, ChannelDistance):
        name += " · по каналам"
    elif isinstance(distance, FusedDistance) and distance.weights:
        names = [n for n, _ in (distance.components or [("sp", None), ("sc", None), ("ord", None)])]
        weights = {n: distance.weights.get(n, DEFAULT_WEIGHTS.get(n, 1)) for n in names}
        if any(weights[n] != DEFAULT_WEIGHTS.get(n, 1) for n in names):
            name += " · веса " + " ".join(f"{n}:{w:g}" for n, w in weights.items())
    return name


def _warn_flat(x, stage2):
    """Предупредить о рядах, которые постоянны сами или становятся постоянными после медианного фильтра stage 2."""
    raw, smooth = flat_rows(x, stage2.windows(x.shape[2]))
    if raw.any():
        warnings.warn(f"{int(raw.sum())} объектов постоянны хотя бы в одном канале: корреляция с ними не определена "
                      "(в общей матрице они дальше всех, как в ноутбуках), и они уходят в фон или собираются в "
                      "отдельную группу. Уберите их до кластеризации (PanelPreprocessor(drop_constant=...)).",
                      UserWarning, stacklevel=3)
    if smooth.any():
        warnings.warn(f"{int(smooth.sum())} объектов становятся постоянными после медианного фильтра stage 2 "
                      "(разреженные ряды): в stage 2 они одинаково далеки от всех, и их класс решает порядок ядер. "
                      "Уменьшите denoise_window у stage2.", UserWarning, stacklevel=3)


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
