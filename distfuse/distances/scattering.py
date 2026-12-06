"""Scattering: какие колебания и на каких масштабах есть в ряду; положение во времени усреднено."""
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.utils.validation import check_is_fitted

from ._kernels import PREPROCESS, SCAT_Q, cosine_map, scattering_coefficients, scattering_features
from .base import BaseDistance


class ScatteringDistance(BaseDistance):
    """Косинусное расстояние между признаками scattering первого порядка: вейвлеты, модуль, среднее по времени,
    log и z-норма каждого коэффициента по обучающим рядам.

    Параметры
    ---------
    preprocess : {"log", "znorm", "legacy", None}, default "log"
        Преобразование ряда до scattering: "log" — деление на модуль 80-го процентиля и log, масштаб ряда уходит.
    J : int или None
        Число октав; None — min(7, ⌊log2 T⌋ − 1).
    Q : int, default 4
        Вейвлетов на октаву.

    Z-норма коэффициентов — состояние, которое выучивается в ``fit``; в кластеризации ``fit`` и расстояния
    считаются на одном наборе, как и раньше.
    """

    def __init__(self, *, preprocess="log", J=None, Q=SCAT_Q):
        self.preprocess = preprocess
        self.J = J
        self.Q = Q

    def _check(self):
        if self.preprocess not in PREPROCESS:
            raise ValueError(f"preprocess должен быть одним из {PREPROCESS}, получено {self.preprocess!r}")
        for name, value in (("J", self.J), ("Q", self.Q)):
            if value is not None and not (isinstance(value, (int, np.integer)) and not isinstance(value, bool)
                                          and value >= 1):
                raise ValueError(f"{name} должен быть целым ≥ 1{' или None' if name == 'J' else ''}, получено {value!r}")
        if self.Q is None:
            raise ValueError("Q должен быть целым ≥ 1, получено None")

    def min_length(self):
        return max(8, 2 ** (self.J + 1)) if self.J is not None else 8

    def fit(self, X, y=None):
        self._check()
        coefficients, orders = scattering_coefficients(np.asarray(X), self.J, self.preprocess, self.Q)
        self.n_timestamps_ = np.shape(X)[1]
        self.orders_ = orders
        self.stats_ = []
        for o in np.unique(orders):                      # z-норма каждого коэффициента внутри своего порядка
            m = orders == o
            block = coefficients[:, m]
            self.stats_.append((m, block.mean(0, keepdims=True), block.std(0, keepdims=True) + 1e-8))
        return self

    def embed(self, X):
        """Признаки scattering рядов X с z-нормой обучающих рядов."""
        check_is_fitted(self, "stats_")
        if np.shape(X)[1] != self.n_timestamps_:
            raise ValueError(f"Ряды длины {np.shape(X)[1]}, а fit был на длине {self.n_timestamps_}")
        coefficients, _ = scattering_coefficients(np.asarray(X), self.J, self.preprocess, self.Q)
        out = np.zeros_like(coefficients)
        for m, mean, scale in self.stats_:
            out[:, m] = (coefficients[:, m] - mean) / scale
        return out

    def pairwise(self, X, Y=None):
        zx = normalize(self.embed(X))
        zy = zx if Y is None else normalize(self.embed(Y))
        out = 1 - zx @ zy.T
        np.clip(out, 0, 2, out=out)
        if Y is None:
            np.fill_diagonal(out, 0)
        return out

    def _matrix(self, values, scratch, name, exact_max_n):
        self._check()
        dtype = np.float32 if len(values) > exact_max_n else np.float64
        return cosine_map(scattering_features(values, self.J, self.preprocess, self.Q), scratch, name, dtype)
