"""Смесь нескольких расстояний на одном канале: каждое переводится в ранги (ECDF) и складывается с весом."""
import numpy as np
from sklearn.base import clone

from .._compose import NamedComposition
from ._ecdf import fit_knots, apply_knots
from .base import BaseDistance
from .ordinal import OrdinalDistance
from .scattering import ScatteringDistance
from .spearman import SpearmanDistance

DEFAULT_WEIGHTS = {"sp": 1, "sc": 2, "ord": 1}


def default_components():
    """Компоненты по умолчанию: Spearman, scattering и ordinal patterns (веса 1 : 2 : 1 — в ``DEFAULT_WEIGHTS``).
    Передайте их явно, чтобы настраивать вложенные параметры: ``FusedDistance(default_components())``."""
    return [("sp", SpearmanDistance()), ("sc", ScatteringDistance()), ("ord", OrdinalDistance())]


class FusedDistance(NamedComposition, BaseDistance):
    """Несколько расстояний на одном канале. Шкалы у них разные, поэтому каждое переводится в ECDF-ранги (доля
    пар, которые ближе) и складывается с весом: ``Σ w_k · ECDF_k / Σ w_k``.

    Параметры
    ---------
    components : list of (имя, расстояние) или None
        Расстояния — любые ``BaseDistance``; «drop» выключает компоненту. None — ``default_components()``:
        Spearman, scattering и ordinal patterns.
    weights : dict {имя: вес} или None
        Веса компонент. Не указанные берутся из ``DEFAULT_WEIGHTS`` (sp 1, sc 2, ord 1), остальные — 1.
        Вес 0 выключает компоненту.
    sample_size : int, default 2000
        По скольким рядам строится ECDF каждой компоненты в ``fit``: в признаках — по обучающим рядам, в stage 2
        (если расстояние stage 2 — ``FusedDistance``) — по рядам группы stage 1. Общую матрицу stage 1 кластеризаторы
        ранжируют по всем парам набора, там параметр не используется.

    Вложенные параметры: ``set_params(sp__lag=5)``, ``set_params(sc="drop")``. Если ``components=None``,
    вложенных параметров нет — перечислите компоненты явно (``FusedDistance(default_components())``).
    """

    _items_attr = "components"

    def __init__(self, components=None, *, weights=None, sample_size=2000, random_state=0):
        self.components = components
        self.weights = weights
        self.sample_size = sample_size
        self.random_state = random_state

    # --- описание смеси -----------------------------------------------------------------------------------
    def leaves(self):
        """Активные компоненты: [(имя, расстояние, вес)] в порядке объявления, вес > 0."""
        items = default_components() if self.components is None else list(self.components)
        if not items:
            raise ValueError("FusedDistance без компонент")
        try:
            names = [name for name, _ in items]
        except (TypeError, ValueError):
            raise ValueError("components — список пар (имя, расстояние)") from None
        self._validate_names(names)
        weights = dict(self.weights or {})
        unknown = sorted(set(weights) - set(names))
        if unknown:
            raise ValueError(f"weights: нет компонент {unknown}; компоненты: {names}")
        out = []
        for name, item in items:
            if isinstance(item, str) and item == "drop":
                continue
            if isinstance(item, FusedDistance):
                raise TypeError(f"Компонента «{name}»: FusedDistance внутри FusedDistance не поддерживается — "
                                "перечислите компоненты в одном списке")
            if not isinstance(item, BaseDistance):
                raise TypeError(f"Компонента «{name}» должна быть BaseDistance или 'drop', получено {item!r}")
            w = weights.get(name, DEFAULT_WEIGHTS.get(name, 1))
            if not (np.isfinite(w) and w >= 0):
                raise ValueError(f"Вес компоненты «{name}» должен быть конечным и ≥ 0, получено {w!r}")
            if w > 0:
                out.append((name, item, w))
        if not out:
            raise ValueError("Все компоненты выключены (drop или вес 0)")
        return out

    def min_length(self):
        return max(item.min_length() for _, item, _ in self.leaves())

    def _without_ordinal(self):
        """Смесь Spearman : scattering : ordinal = 1 : 2 : 0 (DistFuse без ordinal). В ноутбуках и в distfuse 0.2.0
        вес такой смеси в общей матрице считался как w / (3·D), а не w / 3 / D; при некоторых D (11, 15, 22 …)
        это разные числа в последнем бите, поэтому для эквивалентности формула сохранена."""
        items = default_components() if self.components is None else list(self.components)
        weights = dict(self.weights or {})
        kept = [(item, weights.get(name, DEFAULT_WEIGHTS.get(name, 1))) for name, item in items
                if not (isinstance(item, str) and item == "drop")]
        kinds = (SpearmanDistance, ScatteringDistance, OrdinalDistance)
        return (len(kept) == 3 and all(isinstance(item, kind) for (item, _), kind in zip(kept, kinds))
                and [w for _, w in kept] == [1, 2, 0])

    # --- расстояние на новых рядах ------------------------------------------------------------------------
    def fit(self, X, y=None):
        if not (isinstance(self.sample_size, (int, np.integer)) and self.sample_size >= 2):
            raise ValueError(f"sample_size должен быть целым ≥ 2, получено {self.sample_size!r}")
        X = np.asarray(X)
        rng = np.random.default_rng(self.random_state)
        sample = X if len(X) <= self.sample_size else X[np.sort(rng.choice(len(X), self.sample_size, replace=False))]
        self.fitted_ = []
        for name, item, w in self.leaves():
            item = clone(item).fit(X)
            raw = item.pairwise(sample)
            self.fitted_.append((name, item, w, fit_knots(raw[np.triu_indices(len(sample), 1)])))
        return self

    def pairwise(self, X, Y=None):
        """Взвешенная сумма ECDF-рангов компонент; ECDF — по парам обучающих рядов из ``fit``."""
        if not hasattr(self, "fitted_"):
            raise ValueError("FusedDistance.pairwise нужен fit: ранги компонент строятся по обучающим рядам")
        total = sum(w for _, _, w, _ in self.fitted_)
        out = None
        for _, item, w, knots in self.fitted_:
            part = apply_knots(item.pairwise(X, Y), knots) * (w / total)
            out = part if out is None else out + part
        if Y is None:
            np.fill_diagonal(out, 0)
        return out
