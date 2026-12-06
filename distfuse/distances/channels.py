"""Какое расстояние на каких каналах: аналог ``ColumnTransformer`` для каналов панели (n, T, D)."""
import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, clone

from .._compose import NamedComposition
from .base import BaseDistance
from .fused import FusedDistance

NORMALIZE = ("auto", "ecdf", None)


class channel_selector:
    """Выбор каналов по регулярному выражению имени, как ``make_column_selector``:
    ``channel_selector("^(ch_a|ch_b)$")``, ``channel_selector(exclude="^level$")``."""

    def __init__(self, pattern=None, *, exclude=None):
        self.pattern = pattern
        self.exclude = exclude

    def __call__(self, names):
        if names is None or not all(isinstance(name, str) for name in names):
            raise ValueError(f"{self!r}: нужны имена каналов, а у данных их нет (numpy-массив). Подайте широкую "
                             "таблицу «канал__период» или выберите каналы номерами")
        keep = [name for name in names if self.pattern is None or re.search(self.pattern, name)]
        return [name for name in keep if self.exclude is None or not re.search(self.exclude, name)]

    def __repr__(self):
        args = ([repr(self.pattern)] if self.pattern is not None else []) + \
               ([f"exclude={self.exclude!r}"] if self.exclude is not None else [])
        return f"channel_selector({', '.join(args)})"


@dataclass
class Entry:
    """Запись после разбора: имя, расстояние, номера каналов и по каждому каналу — компоненты с весами."""
    name: str
    distance: object
    channels: list
    leaves: list = field(default_factory=list)       # [(ключ, компонента, ранжировать?, вес, сумма весов, 1:2:0?)]


@dataclass
class Resolved:
    """Разобранная конфигурация каналов: записи, вес каждого канала, имена каналов."""
    entries: list
    channel_weights: dict                             # номер канала → вес (1.0, если все веса равны)
    names: list = None

    @property
    def channels(self):
        return [c for e in self.entries for c in e.channels]

    def label(self, c):
        return self.names[c] if self.names is not None else c

    def fused_plan(self):
        """[(канал, [(ключ, компонента, ранжировать?, вес)])] в порядке сложения общей матрицы. Вес —
        ``w / Σw / Σv · v_c``: при равных весах каналов ровно ``w / Σw / D``, как в ноутбуках (у смеси 1 : 2 : 0 —
        ``w / (Σw · D)``, тоже как в ноутбуках, см. ``_share``)."""
        total_v = sum(self.channel_weights[c] for c in self.channels)
        return [(c, [(key, leaf, rank, _share(w, total, total_v, self.channel_weights[c], joint))
                     for key, leaf, rank, w, total, joint in e.leaves])
                for e in self.entries for c in e.channels]

    def view_plans(self):
        """{имя записи: [(канал, [(ключ, компонента, ранжировать?, вес)])]} — матрица каждой записи отдельно."""
        out = {}
        for e in self.entries:
            total_v = sum(self.channel_weights[c] for c in e.channels)
            out[e.name] = [(c, [(key, leaf, rank, _share(w, total, total_v, self.channel_weights[c], joint))
                                for key, leaf, rank, w, total, joint in e.leaves]) for c in e.channels]
        return out


class ChannelDistance(NamedComposition):
    """Расстояние между объектами панели (n, T, D): своё расстояние на своих каналах, затем взвешенное среднее по
    каналам. Аналог ``ColumnTransformer``, только части не склеиваются, а усредняются.

    Параметры
    ---------
    channels : list of (имя, расстояние, каналы) или None
        Расстояние — ``FusedDistance``, любое ``BaseDistance`` или «drop». Каналы — имя или номер, список имён или
        номеров, срез, булева маска, ``channel_selector(...)`` или функция от списка имён (номеров) каналов.
        Один канал — одна запись: несколько расстояний на одном канале — это ``FusedDistance`` в одной записи.
        None — на каждом канале ``FusedDistance()`` отдельной записью (поведение кластеризаторов по умолчанию).
    weights : dict {канал: вес} или None
        Вес канала в общей матрице; не указанные — 1, вес 0 выключает канал. Вес относится к каналу, а не к
        записи, поэтому объединение каналов в одну запись ничего не меняет.
    remainder : "error", "drop" или расстояние, default "error"
        Что делать с каналами, не попавшими ни в одну запись: ошибка, выбросить или своё расстояние на каждом
        таком канале отдельной записью (с именем канала).
    normalize : {"auto", "ecdf", None}, default "auto"
        Переводить ли в ранги (ECDF) расстояния, заданные записью напрямую, а не через ``FusedDistance``
        (``FusedDistance`` ранжирует всегда). "auto" — как принято в методе: в stage 1 и в признаках ранжировать,
        в stage 2 складывать сырые расстояния.

    Записи — это и «взгляды» на объект: правило фона голосует по stage 1 каждой записи, а ``DistLabelLagFuse``
    строит кортеж меток по записям. По умолчанию каждая запись — один канал.

    Вложенные параметры адресуются по имени записи: ``set_params(signals__sp__lag=5)`` (если компоненты записи
    перечислены явно: ``FusedDistance(default_components())``), ``set_params(level="drop")``.
    """

    def __init__(self, channels=None, *, weights=None, remainder="error", normalize="auto"):
        self.channels = channels
        self.weights = weights
        self.remainder = remainder
        self.normalize = normalize

    _items_attr = "_entries"
    _params_attr = "channels"

    @property
    def _entries(self):
        try:
            return [(name, distance) for name, distance, _ in (self.channels or [])]
        except (TypeError, ValueError):           # неверный формат — ошибку объяснит resolve
            return []

    @_entries.setter
    def _entries(self, value):
        selectors = {name: selector for name, _, selector in (self.channels or [])}
        self.channels = [(name, distance, selectors[name]) for name, distance in value]

    # --- разбор ---------------------------------------------------------------------------------------------
    def resolve(self, n_channels, names=None, stage2=False):
        """Разобрать конфигурацию для панели из ``n_channels`` каналов с именами ``names`` (или без имён).
        ``stage2`` — для stage 2 (там "auto" значит «без рангов»)."""
        if self.normalize not in NORMALIZE:
            raise ValueError(f"normalize должен быть одним из {NORMALIZE}, получено {self.normalize!r}")
        normalize = self._normalize(stage2)
        items = [] if self.channels is None else list(self.channels)
        try:
            entry_names = [name for name, _, _ in items]
        except (TypeError, ValueError):
            raise ValueError("channels — список троек (имя, расстояние, каналы)") from None
        self._validate_names(entry_names)
        labels = list(names) if names is not None else list(range(n_channels))
        owner, entries = {}, []
        for name, distance, selector in items:
            picked = _select(selector, labels, names is not None, name)
            for c in picked:
                if c in owner:
                    raise ValueError(f"Канал {labels[c]!r} в двух записях: «{owner[c]}» и «{name}». Несколько "
                                     "расстояний на одном канале — это FusedDistance в одной записи")
                owner[c] = name
            if isinstance(distance, str) and distance == "drop":
                continue
            entries.append(Entry(name, distance, picked))
        rest = [c for c in range(n_channels) if c not in owner]
        remainder = self.remainder
        if self.channels is None and isinstance(remainder, str) and remainder == "error":
            remainder = FusedDistance()
        if rest:
            if isinstance(remainder, str) and remainder == "error":
                raise ValueError(f"Каналы {[labels[c] for c in rest]} не попали ни в одну запись. Добавьте запись "
                                 "или задайте remainder='drop' либо remainder=<расстояние>")
            if not (isinstance(remainder, str) and remainder == "drop"):
                for c in rest:
                    name = str(labels[c])
                    if name in entry_names:
                        raise ValueError(f"Запись для канала {name!r} из remainder совпадает по имени с записью")
                    entries.append(Entry(name, remainder, [c]))
        weights = self._channel_weights(labels, names is not None, entries)
        entries = [Entry(e.name, e.distance, [c for c in e.channels if weights[c] > 0]) for e in entries]
        entries = [e for e in entries if e.channels]
        if not entries:
            raise ValueError("Нет ни одного канала с расстоянием: все записи выключены (drop) или с весом 0")
        for e in entries:
            e.leaves = _leaves(e, normalize)
        return Resolved(entries, {c: w for c, w in weights.items() if w > 0}, list(names) if names is not None else None)

    def _normalize(self, stage2=False):
        """Ранжировать ли расстояния записей: "auto" — в stage 1 да, в stage 2 нет."""
        if self.normalize == "auto":
            return None if stage2 else "ecdf"
        return self.normalize

    def _channel_weights(self, labels, named, entries):
        used = [c for e in entries for c in e.channels]
        given = dict(self.weights or {})
        out = {c: 1.0 for c in used}
        for key, w in given.items():
            idx = _select(key, labels, named, "weights") if not isinstance(key, (list, tuple, slice)) else None
            if idx is None or len(idx) != 1:
                raise ValueError(f"weights: ключ {key!r} — это один канал (имя или номер)")
            if not (np.isfinite(w) and w >= 0):
                raise ValueError(f"Вес канала {key!r} должен быть конечным и ≥ 0, получено {w!r}")
            if idx[0] in out:
                out[idx[0]] = float(w)
        active = [w for w in out.values() if w > 0]
        if active and all(w == active[0] for w in active):   # равные веса — то же, что веса 1 (и те же биты)
            out = {c: (1.0 if w > 0 else 0.0) for c, w in out.items()}
        return out

    # --- расстояние на новых объектах (признаки) ----------------------------------------------------------
    def fit(self, X, y=None, names=None):
        """Выучить расстояние каждого канала на панели X (n, T, D) или широкой таблице «канал__период»."""
        from ..preprocessing.wide import as_panel
        X, found = as_panel(X)
        names = found if names is None else names
        self.resolved_ = self.resolve(X.shape[2], names)
        self.fitted_ = []
        for e in self.resolved_.entries:
            for c in e.channels:
                self.fitted_.append((c, _per_channel(e, self._normalize()).fit(X[:, :, c]),
                                     self.resolved_.channel_weights[c]))
        return self

    def pairwise(self, X, Y=None):
        """Взвешенное среднее по каналам расстояний между объектами X (n, T, D) и Y (m, T, D)."""
        if not hasattr(self, "fitted_"):
            raise ValueError("ChannelDistance.pairwise нужен fit")
        from ..preprocessing.wide import as_panel
        X = as_panel(X)[0]
        Y = None if Y is None else as_panel(Y)[0]
        total = sum(w for _, _, w in self.fitted_)
        out = None
        for c, distance, w in self.fitted_:
            part = distance.pairwise(X[:, :, c], None if Y is None else Y[:, :, c]) * (w / total)
            out = part if out is None else out + part
        return out

    def min_length(self, n_channels, names=None):
        return max(leaf.min_length() for e in self.resolve(n_channels, names).entries for _, leaf, *_ in e.leaves)


def _share(w, total, total_v, v_c, joint):
    """Вес компоненты канала в матрице. Порядок операций — как в ноутбуках и в 0.2.0, иначе меняется последний бит:
    ``w / Σw / Σv · v_c``, а у смеси 1 : 2 : 0 (``joint``) — ``w / (Σw · Σv) · v_c``."""
    if joint:
        return w / (total * total_v) * v_c
    return w / total / total_v * v_c


def _leaves(entry, normalize):
    distance = entry.distance
    if isinstance(distance, FusedDistance):
        parts = distance.leaves()
        for _, item, _ in parts:
            item._check()
        total = sum(w for _, _, w in parts)
        joint = distance._without_ordinal()
        return [((item._key(), True), item, True, w, total, joint) for _, item, w in parts]
    if isinstance(distance, BaseDistance):
        distance._check()
        rank = normalize == "ecdf"
        return [((distance._key(), rank), distance, rank, 1, 1, False)]
    raise TypeError(f"Запись «{entry.name}»: расстояние должно быть BaseDistance, FusedDistance или 'drop', "
                    f"получено {distance!r}")


def _per_channel(entry, normalize):
    """Расстояние записи на одном канале для fit/pairwise: компонента с рангами оборачивается в FusedDistance."""
    distance = entry.distance
    if isinstance(distance, FusedDistance) or normalize is None:
        return clone(distance)
    return FusedDistance([(entry.name, clone(distance))], weights={entry.name: 1})


def _select(selector, labels, named, owner):
    """Номера каналов по селектору записи."""
    n = len(labels)
    if callable(selector) and not isinstance(selector, (str, type)):
        picked = selector(labels if named else None) if isinstance(selector, channel_selector) else selector(labels)
        return _select(list(picked), labels, named, owner)
    if isinstance(selector, slice):
        if isinstance(selector.start, str) or isinstance(selector.stop, str):
            if not named:
                raise ValueError(f"«{owner}»: срез по именам {selector!r}, а у данных нет имён каналов")
            for bound in (selector.start, selector.stop):
                if bound is not None and bound not in labels:
                    raise ValueError(f"«{owner}»: нет канала {bound!r}; каналы: {labels}")
            start = 0 if selector.start is None else labels.index(selector.start)
            stop = n if selector.stop is None else labels.index(selector.stop) + 1
            return list(range(start, stop))
        return list(range(n))[selector]
    if isinstance(selector, (str, int, np.integer)):
        selector = [selector]
    selector = list(selector)
    if selector and all(isinstance(s, (bool, np.bool_)) for s in selector):
        if len(selector) != n:
            raise ValueError(f"«{owner}»: маска длины {len(selector)} на {n} каналов")
        out = [i for i, s in enumerate(selector) if s]
    else:
        out = []
        for s in selector:
            if isinstance(s, str):
                if not named:
                    raise ValueError(f"«{owner}»: канал {s!r} задан именем, а у данных нет имён каналов (numpy-"
                                     "массив). Подайте широкую таблицу «канал__период» или выберите каналы номерами")
                if s not in labels:
                    raise ValueError(f"«{owner}»: нет канала {s!r}; каналы: {labels}")
                out.append(labels.index(s))
            elif isinstance(s, (int, np.integer)) and not isinstance(s, bool):
                if not -n <= s < n:
                    raise ValueError(f"«{owner}»: номер канала {s} вне 0…{n - 1}")
                out.append(int(s) % n)
            else:
                raise TypeError(f"«{owner}»: канал задаётся именем или номером, получено {s!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"«{owner}»: канал выбран дважды")
    if not out:
        raise ValueError(f"«{owner}»: не выбрано ни одного канала (чтобы выключить запись, задайте 'drop')")
    return out


def as_channel_distance(distance, *, stage2=False):
    """Привести параметр ``distance`` / ``stage2`` кластеризатора к ``ChannelDistance``: одно расстояние —
    на каждом канале отдельной записью."""
    if isinstance(distance, ChannelDistance):
        return distance
    if distance is None:
        from .spearman import SpearmanDistance
        distance = (SpearmanDistance(lag="auto", denoise_window=7, preprocess=None) if stage2 else FusedDistance())
    if not isinstance(distance, BaseDistance):
        raise TypeError(f"Ожидалось расстояние (BaseDistance, FusedDistance или ChannelDistance), "
                        f"получено {distance!r}")
    return ChannelDistance(channels=[], remainder=distance)
