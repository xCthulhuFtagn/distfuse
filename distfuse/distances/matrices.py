"""Матрицы расстояний N×N для кластеризаторов: общая матрица stage 1 и матрицы записей (взглядов) на диске.

Обычно кластеризаторы строят их сами внутри ``fit`` и сразу освобождают. ``DistanceMatrices`` делает то же отдельным
шагом и отдаёт ``PanelDistances``, чтобы одни матрицы получили несколько кластеризаторов:

    with DistanceMatrices(views=True).fit_transform(x) as dist:
        a = DistLagFuse(distance="precomputed").fit(dist)
        b = DistLabelLagFuse(distance="precomputed").fit(dist)

Порядок сложения важен для побитовой воспроизводимости: каналы — по очереди, внутри канала компоненты — в
объявленном порядке, вес компоненты — ``w / Σw / Σv · v_c`` (при равных весах каналов это ``w / Σw / D``).
Матрицу канала отдельно не собираем: сумма «сначала по компонентам, потом по каналам» отличается в последних битах
и на эталонном наборе меняет метку одного объекта.
"""
import time
import weakref

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from threadpoolctl import threadpool_limits

from ..preprocessing.wide import as_panel
from ._ecdf import ecdf_map
from ._storage import Scratch, accumulate, evict, release, symmetrize
from .channels import as_channel_distance


_FUSED = object()               # ключ общей матрицы среди матриц канала


def _component(values, leaf, rank, scratch, exact_max_n):
    """Матрица одной компоненты на одном канале: сырые расстояния → ECDF-ранги (если rank)."""
    raw = leaf._matrix(values, scratch, "raw", exact_max_n)
    if not rank:
        return raw
    ranked = ecdf_map(raw, scratch, "ecdf", exact_max_n)
    release(raw, True)
    return ranked


def _accumulate_channel(values, targets, scratch, exact_max_n):
    """Сложить компоненты одного канала в матрицы ``targets`` {имя: (матрица, [(ключ, компонента, rank, вес)])}.
    Одинаковая компонента считается один раз; в каждую матрицу компоненты прибавляются в её собственном порядке.
    Готовая компонента держится на диске, только пока она нужна какой-то матрице позже."""
    pos = {t: 0 for t in targets}
    held = {}

    def remaining(t):
        return [leaf[0] for leaf in targets[t][1][pos[t]:]]

    while True:
        moved = True
        while moved:                                  # прибавить всё, что уже посчитано и стоит следующим
            moved = False
            for t, (matrix, leaves) in targets.items():
                while pos[t] < len(leaves) and leaves[pos[t]][0] in held:
                    key, _, _, weight = leaves[pos[t]]
                    accumulate(matrix, held[key], weight)
                    pos[t] += 1
                    moved = True
        for key in list(held):
            if not any(key in remaining(t) for t in targets):
                release(held.pop(key), True)
        pending = [targets[t][1][pos[t]] for t in targets if pos[t] < len(targets[t][1])]
        if not pending:
            break
        choice = pending[0]
        for leaf in pending:                          # компонента, которая стоит следующей везде, где нужна
            if all(remaining(t)[0] == leaf[0] for t in targets if leaf[0] in remaining(t)):
                choice = leaf
                break
        key, item, rank, _ = choice
        held[key] = _component(values, item, rank, scratch, exact_max_n)
    for matrix in held.values():
        release(matrix, True)


def build_matrices(x, scratch, exact_max_n, fused_plan=None, view_plans=None, on_view=None):
    """Построить общую матрицу (по ``fused_plan``) и матрицы записей (по ``view_plans``).

    Планы — от ``Resolved.fused_plan()`` / ``Resolved.view_plans()``. Матрица записи, как только готова,
    симметризуется и отдаётся в ``on_view(имя, матрица)``, который должен её освободить (так экономится диск);
    без ``on_view`` матрицы записей возвращаются. Возвращает (общая матрица или None, {запись: матрица},
    секунды на матрицы, секунды в on_view)."""
    n = len(x)
    dtype = np.float32 if n > exact_max_n else np.float64
    clock = time.perf_counter
    view_plans = view_plans or {}
    fused = scratch.zeros("fused", n, dtype) if fused_plan is not None else None
    per_channel, order = {}, []
    for c, leaves in fused_plan or []:
        per_channel.setdefault(c, []).append((_FUSED, leaves))
        order.append(c)
    left = {}
    for name, plan in view_plans.items():
        left[name] = {c for c, _ in plan}
        for c, leaves in plan:
            per_channel.setdefault(c, []).append((name, leaves))
            if c not in order:
                order.append(c)
    views, kept = {}, {}
    t_matrices = t_views = 0.0
    for c in order:
        started = clock()
        targets = {}
        for name, leaves in per_channel[c]:
            if name is _FUSED:
                targets[_FUSED] = (fused, leaves)
            else:
                if name not in views:
                    views[name] = scratch.zeros(f"view_{len(views)}", n, dtype)
                targets[name] = (views[name], leaves)
        _accumulate_channel(x[:, :, c], targets, scratch, exact_max_n)
        for matrix, _ in targets.values():
            evict(matrix)
        t_matrices += clock() - started
        for name in targets:
            if name is _FUSED:
                continue
            left[name].discard(c)
            if left[name]:
                continue
            started = clock()
            matrix = views.pop(name)
            symmetrize(matrix)
            if on_view is not None:
                on_view(name, matrix)
                t_views += clock() - started
            else:
                evict(matrix)
                kept[name] = matrix
                t_matrices += clock() - started
    started = clock()
    if fused is not None:
        symmetrize(fused)
    return fused, kept, t_matrices + clock() - started, t_views


def _cleanup(maps, scratch):
    for m in maps:
        release(m)
    scratch.close()


class PanelDistances:
    """Матрицы расстояний панели — выход ``DistanceMatrices``, вход кластеризаторов с ``distance="precomputed"``.

    Атрибуты
    --------
    panel : ndarray (n_objects, n_timestamps, n_channels), float32 — сами ряды (нужны stage 2).
    channel_names : list of str или None.
    fused : матрица N×N или None — общая матрица stage 1.
    views : dict {запись: матрица N×N} или None — матрица каждой записи (правило фона, DistLabelLagFuse).
    view_channels : dict {запись: номера каналов}.
    directory : Path или None — временная папка с матрицами (удаляется при ``close()``).
    """

    def __init__(self, panel, fused, views, *, view_channels, channel_names=None, scratch=None, timings=None):
        self.panel = panel
        self.fused = fused
        self.views = views
        self.view_channels = dict(view_channels or {})
        self.channel_names = channel_names
        self.timings = dict(timings or {})
        self.directory = scratch.path if scratch is not None else None
        maps = ([fused] if fused is not None else []) + list((views or {}).values())
        self._finalizer = weakref.finalize(self, _cleanup, maps, scratch) if scratch is not None else \
            weakref.finalize(self, lambda: None)

    @property
    def shape(self):
        return self.panel.shape

    def __len__(self):
        return len(self.panel)

    @property
    def closed(self):
        return not self._finalizer.alive

    def close(self):
        """Удалить матрицы с диска. После этого объект для кластеризации не годится."""
        self.fused = self.views = None
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getstate__(self):
        """При сохранении (в том числе в кэше ``Pipeline(memory=...)``) матрицы копируются в память."""
        state = {k: v for k, v in self.__dict__.items() if k != "_finalizer"}
        state["fused"] = None if self.fused is None else np.array(self.fused)
        state["views"] = None if self.views is None else {k: np.array(v) for k, v in self.views.items()}
        state["directory"] = None
        state["_closed"] = self.closed
        return state

    def __setstate__(self, state):
        closed = state.pop("_closed", False)
        self.__dict__.update(state)
        self._finalizer = weakref.finalize(self, lambda: None)
        if closed:
            self._finalizer()

    def __repr__(self):
        n, length, dimension = self.panel.shape
        parts = (["общая"] if self.fused is not None else []) + \
                ([f"записей {len(self.views)}"] if self.views is not None else [])
        return (f"PanelDistances(N={n}, T={length}, D={dimension}, матрицы: {', '.join(parts) or 'нет'}"
                f"{', закрыт' if self.closed else ''})")


class DistanceMatrices(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Построить матрицы расстояний отдельным шагом пайплайна; выход — ``PanelDistances``.

    Параметры
    ---------
    distance : расстояние или None
        Как у кластеризаторов: ``ChannelDistance``, ``FusedDistance``, любое ``BaseDistance`` (на каждом канале);
        None — ``FusedDistance()`` на каждом канале.
    background_distance : расстояние или None
        По каким матрицам строить записи (взгляды), если не по ``distance``.
    fused : bool, default True
        Строить общую матрицу (нужна ``DistLagFuse``).
    views : bool, default False
        Строить и хранить матрицу каждой записи (нужны правилу фона и ``DistLabelLagFuse``).
    exact_max_n, blas_threads, scratch_dir — как у кластеризаторов.
    """

    def __init__(self, distance=None, *, background_distance=None, fused=True, views=False, exact_max_n=10000,
                 blas_threads=1, scratch_dir=None):
        self.distance = distance
        self.background_distance = background_distance
        self.fused = fused
        self.views = views
        self.exact_max_n = exact_max_n
        self.blas_threads = blas_threads
        self.scratch_dir = scratch_dir

    def fit(self, X, y=None):
        """Ничему не учится: матрицы строятся в ``transform`` для переданных объектов."""
        if not (self.fused or self.views):
            raise ValueError("Нечего строить: fused=False и views=False")
        return self

    def set_output(self, *, transform=None):
        """Выход — не таблица, переключать нечего (нужно, чтобы работал ``Pipeline.set_output``)."""
        return self

    def __sklearn_is_fitted__(self):
        return True                                   # ничему не учится: transform готов сразу

    def transform(self, X):
        """Панель X → ``PanelDistances``."""
        self.fit(X)
        x, names = as_panel(X)
        dimension = x.shape[2]
        stage1 = as_channel_distance(self.distance).resolve(dimension, names)
        views = as_channel_distance(self.background_distance).resolve(dimension, names) \
            if self.background_distance is not None else stage1
        need = max(leaf.min_length() for r in (stage1, views) for e in r.entries for _, leaf, *_ in e.leaves)
        if x.shape[1] < need:
            raise ValueError(f"Ряды длины {x.shape[1]} короче минимума {need} для этих расстояний")
        copies = (1 if self.fused else 0) + (len(views.entries) if self.views else 0) + 3
        scratch = Scratch(self.scratch_dir, len(x), copies=copies)
        try:
            limits = threadpool_limits(limits=self.blas_threads) if self.blas_threads else _NullContext()
            with limits:
                fused, kept, seconds, _ = build_matrices(
                    x, scratch, self.exact_max_n, stage1.fused_plan() if self.fused else None,
                    views.view_plans() if self.views else None)
        except BaseException:
            scratch.close()
            raise
        return PanelDistances(x, fused, kept if self.views else None,
                              view_channels={e.name: e.channels for e in views.entries},
                              channel_names=names, scratch=scratch, timings={"матрицы": seconds})


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
