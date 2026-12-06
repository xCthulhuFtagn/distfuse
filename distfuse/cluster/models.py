"""Две лучшие архитектуры по итогам ``combination_promo.ipynb`` и ``combinations.ipynb`` (протокол v2).

На holdout — новых seed, 18 решаемых тестов — медиана Δ ARI всех объектов к DistFuse+O:

    DistLabelLagFuse+O              +0.109   выше на 17 тестах, ниже на 1     → ``DistLabelLagFuse``
    DistLagFuse+O+сдвиг1 · фон L/LR  +0.096   выше на 18, ниже на 0             → ``DistLagFuse`` со сдвигом в stage 1
    DistLagFuse+O · фон L/LR         +0.091   выше на 18, ниже на 0             → ``DistLagFuse``

«Сдвиг в stage 1» — не отдельный класс, а другое расстояние stage 1 (см. docstring ``DistLagFuse``).

Параметры по умолчанию — те, на которых варианты выбирались (синтетика с фоном). На других задачах их стоит менять:
расстояния (``distance``, ``stage2``), пороги stage 1, режим ``noise="assign"`` для данных без фона — см.
``dataset-testing/``. Все варианты совпадают с ноутбуками побитово на проверочных наборах
(``distfuse/tests/test_equivalence.py``).
"""
import time

import numpy as np

from ..distances._storage import evict, release
from ..distances.channels import as_channel_distance
from ..distances.matrices import build_matrices
from ._background import assign_unlabelled, labelled
from ._background import background_rule as apply_background_rule
from ._stage1 import dense_hdbscan, max_group
from ._stage1_auto import check_pair, is_auto, is_auto_any, is_plscan, select_plscan, select_thresholds
from ._stage2 import assemble_groups, prepare_groups
from ._tuples import cluster_scores, dlf_source, repair_cost, repaired_labels
from .base import BaseDistFuse, _precomputed

BACKGROUND_RULES = ("L", "R", "LR", None)


class DistLagFuse(BaseDistFuse):
    """DistLagFuse+O с правилом фона: одна общая матрица по всем каналам, сдвиг в stage 2.

    Stage 1: на каждом канале Spearman, scattering и ordinal patterns (по умолчанию 1 : 2 : 1) переводятся в
    ECDF-ранги и усредняются по каналам; HDBSCAN на этой матрице даёт группы и шум (−1). Stage 2: внутри группы —
    Spearman по сглаженным рядам с допуском сдвига ±lag, HDBSCAN на сетке размеров, permutation-null, дораздача.
    Правило фона — «единогласие записей»: объект — шум stage 1 по матрице каждой записи (по умолчанию — каждого
    канала) по отдельности.

    Сдвиг в stage 1 (вариант «DistLagFuse+O+сдвиг1» из ноутбуков) — Spearman с допуском сдвига в общей матрице;
    правило фона в ноутбуках при этом голосовало по матрицам каналов без сдвига::

        from distfuse.distances import FusedDistance, SpearmanDistance, ScatteringDistance, OrdinalDistance
        shift1 = DistLagFuse(
            distance=FusedDistance([("sp", SpearmanDistance(lag="auto")),     # ±round(10·T/500) отсчётов
                                    ("sc", ScatteringDistance()),
                                    ("ord", OrdinalDistance())]),
            background_distance=FusedDistance(),                              # матрицы каналов — без сдвига
        )

    Параметры
    ---------
    background_rule : {"LR", "L", "R", None}, default "LR"
        L — объект, который все записи считают шумом, становится фоном (−1), даже если попал в класс;
        R — шум общей матрицы, который записи фоном не подтверждают, становится воздержанием (−2);
        LR — оба; None — без правила (и без матриц записей). При ``noise="assign"`` должно быть None.
    background_distance : расстояние или None
        По каким матрицам голосует правило фона. None — по записям ``distance`` (по умолчанию — каждый канал).
    background_min_cluster_size, background_min_samples : int, None или режим автокалибровки, default 30, 10
        HDBSCAN stage 1 на матрице записи для правила фона. Если ``min_cluster_size`` задан режимом PLSCAN
        (``"auto"``, ``"plscan"``, ``"plscan_size"``, ``"plscan_35log"``), а пороги фона оставлены по умолчанию
        (30, 10), ``None`` или ``"auto"``, то на матрице каждой записи запускается независимый PLSCAN того же режима
        с защитой ``min_samples ≥ min(10, round(log₂ N))`` при D ≥ 2 (диагностика — ``background_auto_``).
        При ``"a5m"`` у stage 1 и ``"a5m"`` / ``None`` у фона берутся пороги, выбранные на общей матрице.
    Остальные параметры — см. ``BaseDistFuse``; ``min_cluster_size="auto"``, ``min_samples="auto"`` — там же.

    Атрибуты
    --------
    labels_ : ndarray (n_objects,) — k ≥ 0 класс, −1 фон, −2 воздержание.
    partition_ : ndarray (n_objects,) — то же разбиение, но все неназначенные −1 (как метки в ноутбуках).
    source_ : ndarray (n_objects,) of str — источник отказа: S1, S3, N1, N2; '' у назначенных.
    stage1_labels_ : ndarray (n_objects,) — метки HDBSCAN stage 1 на общей матрице.
    view_names_ : list — записи, по которым голосует правило фона.
    view_stage1_labels_ : ndarray (n_objects, n_views) или None — метки stage 1 каждой записи.
    min_cluster_size_, min_samples_ : int — пороги, с которыми работал stage 1 (при автокалибровке — выбранные).
    background_min_cluster_size_, background_min_samples_ : int или None — пороги правила фона (при независимом
        PLSCAN по записям — медиана выбранных порогов; None без правила).
    stage1_auto_ : dict или None — диагностика автокалибровки на общей матрице (``select_plscan`` или
        ``select_thresholds``); None, если пороги заданы числами.
    background_auto_ : list of dict или None — диагностика независимого PLSCAN по записям правила фона.
    n_clusters_, n_background_, n_abstain_, channel_names_, variant_name_, timings_
    """

    def __init__(self, *, distance=None, stage2=None, background_rule="LR", background_distance=None,
                 min_cluster_size=30, min_samples=10, background_min_cluster_size=30, background_min_samples=10,
                 persistence_measure="distance", stage1_method="eom", conf=0.8, noise="background",
                 exact_max_n=10000, stage2_max_group=8000, blas_threads=1, scratch_dir=None, verbose=False):
        self.distance = distance
        self.stage2 = stage2
        self.background_rule = background_rule
        self.background_distance = background_distance
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.background_min_cluster_size = background_min_cluster_size
        self.background_min_samples = background_min_samples
        self.persistence_measure = persistence_measure
        self.stage1_method = stage1_method
        self.conf = conf
        self.noise = noise
        self.exact_max_n = exact_max_n
        self.stage2_max_group = stage2_max_group
        self.blas_threads = blas_threads
        self.scratch_dir = scratch_dir
        self.verbose = verbose

    def _check_params(self):
        super()._check_params()
        if self.background_rule not in BACKGROUND_RULES:
            raise ValueError(f"background_rule должен быть одним из {BACKGROUND_RULES}, "
                             f"получено {self.background_rule!r}")
        if self.noise == "assign" and self.background_rule is not None:
            raise ValueError("noise='assign' раздаёт классы всем объектам, правило фона тогда не имеет смысла: "
                             "задайте background_rule=None")
        if self.background_rule is None and self.background_distance is not None:
            raise ValueError("background_distance используется только правилом фона: задайте background_rule "
                             "или уберите background_distance")
        if _precomputed(self.distance) and self.background_distance is not None:
            raise ValueError("С distance='precomputed' матрицы записей берутся из PanelDistances: "
                             "background_distance задаётся в DistanceMatrices")
        check_pair(self.background_min_cluster_size, self.background_min_samples,
                   "background_min_cluster_size", "background_min_samples")

    def _auto_wanted(self):
        """Нужен ли выбор порогов на общей матрице (stage 1 или правило фона с "auto"/PLSCAN)."""
        background = bool(self.background_rule) and is_auto(self.background_min_cluster_size)
        return is_auto_any(self.min_cluster_size) or background

    def _per_view_plscan_mode(self):
        """Если правило фона работает через независимый PLSCAN на каждой записи, вернуть имя режима (иначе None)."""
        if not self.background_rule:
            return None
        bmcs, bms = self.background_min_cluster_size, self.background_min_samples
        if is_plscan(bmcs):
            return bmcs
        if is_plscan(self.min_cluster_size) and ((bmcs, bms) in ((30, 10), (None, None)) or is_auto(bmcs)):
            return self.min_cluster_size
        return None

    def _background_waits(self):
        """Пороги правила фона зависят от выбора на общей матрице: stage 1 записей ждёт общую матрицу."""
        if not self.background_rule or self._per_view_plscan_mode() is not None:
            return False
        own = (self.background_min_cluster_size, self.background_min_samples)
        return any(is_auto(v) for v in own) or (is_auto(self.min_cluster_size) and None in own)

    def _select(self, fused, scratch):
        """Автокалибровка на общей матрице (один раз за fit)."""
        if self.stage1_auto_ is None:
            if is_plscan(self.min_cluster_size):
                pm = self.persistence_measure if self.min_cluster_size in ("auto", "plscan") else None
                self.stage1_auto_, self._plscan_coarse = select_plscan(
                    fused, scratch, mode=self.min_cluster_size, method=self.stage1_method, persistence_measure=pm
                )
            else:
                self.stage1_auto_ = select_thresholds(fused, scratch)
                self._plscan_coarse = None
            self.timings_["автокалибровка stage 1"] = self.stage1_auto_["seconds"]
        return self.stage1_auto_

    def _stage1_thresholds(self):
        if is_auto_any(self.min_cluster_size):
            return self.stage1_auto_["min_cluster_size"], self.stage1_auto_["min_samples"]
        return self.min_cluster_size, self.min_samples

    def _background_thresholds(self):
        mcs, ms = self.background_min_cluster_size, self.background_min_samples
        if is_auto(mcs):
            return self.stage1_auto_["min_cluster_size"], self.stage1_auto_["min_samples"]
        if mcs is None or ms is None:
            own_mcs, own_ms = self._stage1_thresholds()
            mcs, ms = (own_mcs if mcs is None else mcs), (own_ms if ms is None else ms)
        return mcs, ms

    def _scratch_extra(self, dimension):
        if not self._auto_wanted() and self._per_view_plscan_mode() is None:
            return 0
        return 2 + (dimension if self._background_waits() else 0)

    def _views(self, stage1, dimension, names):
        if not self.background_rule or stage1 is None:
            return None
        if self.background_distance is None:
            return stage1
        return as_channel_distance(self.background_distance).resolve(dimension, names)

    def _view_stage1(self, m, scratch, n_views=1):
        pl_mode = self._per_view_plscan_mode()
        if pl_mode is not None:
            n = len(m)
            min_ms = None if n_views <= 1 else max(3, min(10, int(round(np.log2(max(8, n))))))
            pm = self.persistence_measure if pl_mode in ("auto", "plscan") else None
            info, labels = select_plscan(
                m, scratch, mode=pl_mode, method=self.stage1_method, min_ms=min_ms, persistence_measure=pm
            )
            self._view_plscan_info.append(info)
            return labels
        mcs, ms = self._background_thresholds()
        return dense_hdbscan(m, mcs, ms, scratch, self.stage1_method)

    def _fit_panel(self, x, stage1, views, stage2, scratch):
        coarse = {}
        self.stage1_auto_ = None
        self._plscan_coarse = None
        self._view_plscan_info = []
        waits = self._background_waits()
        view_plans = views.view_plans() if views is not None else None
        n_views = len(view_plans or {})

        def on_view(name, m):
            coarse[name] = self._view_stage1(m, scratch, n_views=n_views)
            release(m, True)

        fused, kept, t_matrices, t_views = build_matrices(x, scratch, self.exact_max_n, stage1.fused_plan(),
                                                          view_plans, None if waits else on_view)
        self.timings_["матрицы"] = t_matrices
        if waits:                       # пороги правила фона — из выбора на общей матрице: записи после него
            self._select(fused, scratch)
            started = time.perf_counter()
            for name, m in kept.items():
                on_view(name, m)
            t_views = time.perf_counter() - started
        self.timings_["записи по отдельности"] = t_views
        names = list(view_plans or {})
        return self._cluster(x, fused, names, [coarse[name] for name in names], stage2, scratch, owned=True)

    def _fit_distances(self, distances, stage2, scratch):
        if distances.fused is None:
            raise ValueError("DistLagFuse нужна общая матрица: DistanceMatrices(fused=True)")
        names, coarse = [], []
        self.stage1_auto_ = None
        self._plscan_coarse = None
        self._view_plscan_info = []
        if self.background_rule:
            if distances.views is None:
                raise ValueError("Правилу фона нужны матрицы записей: DistanceMatrices(views=True) "
                                 "или background_rule=None")
            if self._background_waits():
                self._select(distances.fused, scratch)
            started = time.perf_counter()
            n_views = len(distances.view_channels)
            for name in distances.view_channels:
                m = distances.views[name]
                names.append(name)
                coarse.append(self._view_stage1(m, scratch, n_views=n_views))
                evict(m)
            self.timings_["записи по отдельности"] = time.perf_counter() - started
        return self._cluster(distances.panel, distances.fused, names, coarse, stage2, scratch, owned=False)

    @staticmethod
    def _drop(m, owned):
        """Своя матрица удаляется с диска, чужая (от DistanceMatrices) только сбрасывается из памяти."""
        if owned:
            release(m, True)
        else:
            evict(m)

    def _cluster(self, x, fused, view_names, view_coarse, stage2, scratch, owned):
        """Stage 1 на общей матрице, stage 2, дораздача шума и правило фона."""
        n = len(x)
        rule = self.background_rule
        if self._auto_wanted():
            self._select(fused, scratch)
        mcs, ms = self._stage1_thresholds()
        started = time.perf_counter()
        if self._plscan_coarse is not None:
            coarse = self._plscan_coarse
            self._plscan_coarse = None
        else:
            coarse = dense_hdbscan(fused, mcs, ms, scratch, self.stage1_method)
        assign = self.noise == "assign"
        if not assign:
            self._drop(fused, owned)
        prepared = prepare_groups(x, coarse, stage2, self.stage2_max_group)
        labels, source = labelled(prepared, n, self.conf)
        if assign:
            labels = assign_unlabelled(fused, labels)
            source = np.where(labels >= 0, "", source).astype(object)
            self._drop(fused, owned)
        self.stage1_labels_ = coarse
        self.max_group_ = max_group(coarse)
        self.min_cluster_size_, self.min_samples_ = int(mcs), int(ms)
        if not rule:
            self.background_min_cluster_size_, self.background_min_samples_ = (None, None)
            self.background_auto_ = None
        elif self._view_plscan_info:
            self.background_auto_ = self._view_plscan_info
            self.background_min_cluster_size_ = int(round(np.median([a["min_cluster_size"] for a in self._view_plscan_info])))
            self.background_min_samples_ = int(round(np.median([a["min_samples"] for a in self._view_plscan_info])))
            self.timings_["автокалибровка stage 1"] = (
                self.timings_.get("автокалибровка stage 1", 0.0)
                + sum(a["seconds"] for a in self._view_plscan_info)
            )
        else:
            self.background_auto_ = None
            self.background_min_cluster_size_, self.background_min_samples_ = \
                tuple(int(v) for v in self._background_thresholds())
        self.view_names_ = view_names
        self.view_stage1_labels_ = np.column_stack(view_coarse) if rule else None
        if rule:
            unanimous = np.all(self.view_stage1_labels_ < 0, axis=1)
            labels, source = apply_background_rule(labels, source, unanimous, rule)
        self.timings_["stage 1 + 2"] = time.perf_counter() - started
        return labels, source


class DistLabelLagFuse(BaseDistFuse):
    """DistLabelLagFuse+O: полный DistLagFuse+O по каждой записи отдельно, затем сборка кортежей меток.

    Запись (взгляд на объект) — по умолчанию один канал; ``ChannelDistance`` позволяет объединить каналы в запись.
    У объекта получается кортеж меток по записям. Кортеж, который носят не меньше ``min_support`` объектов, — класс.
    Объект с редким кортежем достраивается до ближайшего поддержанного (минимум несовпадений по записям, затем
    минимум нормированной дистанции); если ошибка достройки больше ``reject``, объект не назначается.
    Лучший вариант на многоканальных данных с сотнями классов; слабее, когда полезен один канал из нескольких.

    Параметры
    ---------
    min_cluster_size, min_samples : int или "auto", default 30, 10 — HDBSCAN stage 1 на матрице каждой записи.
        "auto" (оба сразу) — правило автокалибровки на матрице каждой записи отдельно (проверено в исследовании
        только для общей матрицы ``DistLagFuse``).
    min_support : int, default 5 — сколько объектов должны носить кортеж, чтобы он считался классом.
    reject : float, default 1.0 — порог ошибки достройки кортежа; при ``noise="assign"`` не используется.
    Остальные параметры — см. ``BaseDistFuse``; stage 2 записи идёт только по её каналам.

    Атрибуты
    --------
    labels_, partition_, source_ (C1 — шум во всех записях, CX — прочие отказы), n_clusters_, n_background_,
    n_abstain_, channel_names_, variant_name_, timings_;
    view_names_ : list — записи;
    view_labels_ : ndarray (n_objects, n_views) — метки DistLagFuse по каждой записи;
    view_stage1_labels_ : ndarray (n_objects, n_views) — метки stage 1 каждой записи;
    tuples_ : ndarray (n_clusters, n_views) — поддержанные кортежи (номер строки = метка класса).
    min_cluster_size_, min_samples_ : ndarray (n_views,) — пороги stage 1 каждой записи (при "auto" — выбранные).
    stage1_auto_ : list of dict или None — диагностика автокалибровки по записям; None без "auto".
    """

    _arch = "DLF"

    def __init__(self, *, distance=None, stage2=None, min_cluster_size=30, min_samples=10,
                 persistence_measure="distance", min_support=5, reject=1.0, stage1_method="eom", conf=0.8,
                 noise="background", exact_max_n=10000, stage2_max_group=8000, blas_threads=1, scratch_dir=None,
                 verbose=False):
        self.distance = distance
        self.stage2 = stage2
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.persistence_measure = persistence_measure
        self.min_support = min_support
        self.reject = reject
        self.stage1_method = stage1_method
        self.conf = conf
        self.noise = noise
        self.exact_max_n = exact_max_n
        self.stage2_max_group = stage2_max_group
        self.blas_threads = blas_threads
        self.scratch_dir = scratch_dir
        self.verbose = verbose

    def _views(self, stage1, dimension, names):
        return stage1

    def _scratch_extra(self, dimension):
        return 2 if is_auto_any(self.min_cluster_size) else 0

    def _view(self, x, channels, m, stage2, scratch):
        """Полный DistLagFuse по одной записи: метки stage 1, итоговые метки и нормированные дистанции; пороги
        stage 1 записи и диагностика автокалибровки (None без "auto"/PLSCAN)."""
        if is_plscan(self.min_cluster_size):
            pm = self.persistence_measure if self.min_cluster_size in ("auto", "plscan") else None
            auto, coarse = select_plscan(
                m, scratch, mode=self.min_cluster_size, method=self.stage1_method, persistence_measure=pm
            )
            mcs, ms = auto["min_cluster_size"], auto["min_samples"]
        elif is_auto(self.min_cluster_size):
            auto = select_thresholds(m, scratch)
            mcs, ms = auto["min_cluster_size"], auto["min_samples"]
            coarse = dense_hdbscan(m, mcs, ms, scratch, self.stage1_method)
        else:
            auto = None
            mcs, ms = self.min_cluster_size, self.min_samples
            coarse = dense_hdbscan(m, mcs, ms, scratch, self.stage1_method)
        prepared = prepare_groups(x, coarse, stage2.restrict(channels), self.stage2_max_group)
        labels = assemble_groups(prepared, len(x), self.conf)
        if self.noise == "assign":
            labels = assign_unlabelled(m, labels)
        return coarse, labels, cluster_scores(m, labels), (int(mcs), int(ms), auto)

    def _fit_panel(self, x, stage1, views, stage2, scratch):
        results = {}
        channels = {e.name: e.channels for e in views.entries}

        def on_view(name, m):
            results[name] = self._view(x, channels[name], m, stage2, scratch)
            release(m, True)

        view_plans = views.view_plans()
        _, _, t_matrices, t_views = build_matrices(x, scratch, self.exact_max_n, None, view_plans, on_view)
        self.timings_["матрицы"] = t_matrices
        self.timings_["записи по отдельности"] = t_views
        names = list(view_plans)
        return self._assemble(names, [results[name] for name in names])

    def _fit_distances(self, distances, stage2, scratch):
        if distances.views is None:
            raise ValueError("DistLabelLagFuse нужны матрицы записей: DistanceMatrices(views=True)")
        started = time.perf_counter()
        names, results = [], []
        for name, channels in distances.view_channels.items():
            m = distances.views[name]
            names.append(name)
            results.append(self._view(distances.panel, channels, m, stage2, scratch))
            evict(m)
        self.timings_["записи по отдельности"] = time.perf_counter() - started
        return self._assemble(names, results)

    def _assemble(self, names, results):
        view_coarse, view_labels, view_scores, thresholds = (list(part) for part in zip(*results))
        self.min_cluster_size_ = np.array([t[0] for t in thresholds], dtype=np.int64)
        self.min_samples_ = np.array([t[1] for t in thresholds], dtype=np.int64)
        self.stage1_auto_ = [t[2] for t in thresholds] if is_auto_any(self.min_cluster_size) else None
        if self.stage1_auto_ is not None:
            self.timings_["автокалибровка stage 1"] = sum(a["seconds"] for a in self.stage1_auto_)
        assign = self.noise == "assign"
        base, todo, best, cost, tuples = repair_cost(view_labels, view_scores, self.min_support)
        labels = repaired_labels(base, todo, best, cost, np.inf if assign else self.reject)
        self.view_names_ = names
        self.view_labels_ = np.column_stack(view_labels)
        self.view_stage1_labels_ = np.column_stack(view_coarse)
        self.tuples_ = tuples
        return labels, dlf_source(view_coarse, labels)
