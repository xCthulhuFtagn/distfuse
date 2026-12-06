"""Spearman: совпадает ли рисунок рядов во времени, с допуском сдвига или без."""
from collections.abc import Sequence

import numpy as np

from ._kernels import PREPROCESS, denoise, lag_of, lag_spearman_map, preprocess, rank_rows, rolled_views, \
    spear_dist, spearman_map
from .base import BaseDistance

CANDIDATE_LAGS = (0, 3, 10, 25)


def _validate_candidate_lags(candidate_lags):
    if (isinstance(candidate_lags, (str, bytes, bytearray))
            or not isinstance(candidate_lags, (Sequence, np.ndarray))
            or (isinstance(candidate_lags, np.ndarray) and candidate_lags.ndim != 1)):
        raise ValueError(
            f"candidate_lags должен быть непустой последовательностью целых ≥ 0, получено {candidate_lags!r}"
        )
    lags = tuple(candidate_lags)
    if not lags or any(not isinstance(lag, (int, np.integer)) or isinstance(lag, bool) or lag < 0 for lag in lags):
        raise ValueError(
            f"candidate_lags должен быть непустой последовательностью целых ≥ 0, получено {candidate_lags!r}"
        )
    return tuple(int(lag) for lag in lags)


class SpearmanDistance(BaseDistance):
    """(1 − ρ) / 2, где ρ — корреляция Спирмена двух рядов; с допуском сдвига ``lag`` — максимум ρ по циклическим
    сдвигам одного ряда на |s| ≤ lag отсчётов.

    Параметры
    ---------
    lag : None, int, "auto" или "auto_tune", default None
        None — без сдвига. Целое ≥ 0 — допуск сдвига в отсчётах; "auto" — max(1, round(10 · T / 500)), то есть 10
        при T = 500 и 40 при T = 2000; "auto_tune" — автоподбор сдвига внутри групп stage 2 без меток из
        ``candidate_lags`` через ``cumulative_pairwise``. ``lag=0`` считается ядром со сдвигом (нормированные ранги,
        ρ = 0 у постоянного ряда) и совпадает с None с точностью до округления — это ``DistLagFuseShift1(lag=0)`` из
        0.2.0; ``lag=None`` — обычный Spearman, как ``DistLagFuse`` в stage 1 и stage 2 с ``lag=0`` в 0.2.0.
    denoise_window : int, default 1
        Окно медианного фильтра по времени перед ранжированием; 1 — без фильтра. Stage 2 по умолчанию берёт 7:
        фильтр убирает одиночные выбросы, но разреженный ряд из одиночных всплесков превращает в нули.
    preprocess : {"log", "znorm", "legacy", None}, default "log"
        Преобразование ряда перед рангами (``distfuse.distances._kernels.preprocess``). Ранги от монотонного
        преобразования не зависят, поэтому "log" и None дают одно и то же с точностью до округления float32;
        "log" оставлен ради побитового совпадения с ноутбуками. "legacy" переворачивает ряды с отрицательным
        80-м процентилем — только для эталонных тестов.
    candidate_lags : sequence of int, default (0, 3, 10, 25)
        Сетка базовых сдвигов (при T = 500; масштабируется пропорционально T / 500) для ``lag="auto_tune"`` и
        ``cumulative_pairwise``.
    """

    def __init__(self, lag=None, *, denoise_window=1, preprocess="log", candidate_lags=CANDIDATE_LAGS):
        self.lag = lag
        self.denoise_window = denoise_window
        self.preprocess = preprocess
        self.candidate_lags = candidate_lags

    def _check(self):
        if not (self.lag is None or (isinstance(self.lag, str) and self.lag in ("auto", "auto_tune"))
                or (isinstance(self.lag, (int, np.integer)) and not isinstance(self.lag, bool) and self.lag >= 0)):
            raise ValueError(f"lag должен быть None, 'auto', 'auto_tune' или целым ≥ 0, получено {self.lag!r}")
        if not (isinstance(self.denoise_window, (int, np.integer)) and not isinstance(self.denoise_window, bool)
                and self.denoise_window >= 1):
            raise ValueError(f"denoise_window должен быть целым ≥ 1, получено {self.denoise_window!r}")
        if self.preprocess not in PREPROCESS:
            raise ValueError(f"preprocess должен быть одним из {PREPROCESS}, получено {self.preprocess!r}")
        _validate_candidate_lags(self.candidate_lags)

    def cumulative_pairwise(self, X, candidate_lags=None):
        """Словарь {L: матрица расстояний при |s| ≤ L} за один кумулятивный проход по сдвигам от 0 до max(L)
        через матричные произведения сдвинутых рангов ``r @ np.roll(r, ±s, axis=1).T``."""
        self._check()
        raw_lags = _validate_candidate_lags(self.candidate_lags if candidate_lags is None else candidate_lags)
        length = np.shape(X)[1]
        lags = sorted({0 if l == 0 else max(1, int(round(l * length / 500))) for l in raw_lags})
        x = self._prepared(X)
        r = rank_rows(x)
        best = r @ r.T
        out = {}
        cur = 0
        for target in lags:
            for s in range(cur + 1, target + 1):
                np.maximum(best, r @ np.roll(r, s, axis=1).T, out=best)
                np.maximum(best, r @ np.roll(r, -s, axis=1).T, out=best)
            cur = target
            sym = np.maximum(best, best.T)
            d = (1.0 - np.clip(sym, -1.0, 1.0)) / 2.0
            np.fill_diagonal(d, 0.0)
            out[target] = d
        return out

    def resolved_lag(self, length):
        """Допуск сдвига в отсчётах для рядов длины ``length`` (0 без сдвига)."""
        shift = self._shift(length)
        return 0 if shift is None else shift

    def _shift(self, length):
        """None — обычный Spearman; целое — ядро со сдвигом |s| ≤ lag."""
        self._check()
        if self.lag is None:
            return None
        return lag_of(length) if isinstance(self.lag, str) else int(self.lag)

    def min_length(self):
        return 8

    def fit(self, X, y=None):
        self.lag_ = self.resolved_lag(np.shape(X)[1])
        return self

    def _prepared(self, X):
        x = denoise(np.asarray(X), self.denoise_window)
        return x if self.preprocess is None else preprocess(x, self.preprocess)

    def pairwise(self, X, Y=None):
        shift = self._shift(np.shape(X)[1])
        lag = 0 if shift is None else shift
        x = self._prepared(X)
        if Y is None:
            if shift is None:
                return spear_dist(x)
            r = rank_rows(x)
            best = np.full((len(r), len(r)), -np.inf)
            for s in range(-lag, lag + 1):
                np.maximum(best, r @ np.roll(r, s, axis=1).T, out=best)
            best = np.maximum(best, best.T)
            out = (1 - np.clip(best, -1, 1)) / 2
            np.fill_diagonal(out, 0)
            return out
        rx, ry = rank_rows(x), rank_rows(self._prepared(Y))
        shifted = [v.T for v in rolled_views(ry, lag)]
        out = np.empty((len(rx), len(ry)), dtype=np.float64)
        for a in range(0, len(rx), 1024):
            best = rx[a:a + 1024] @ shifted[0]
            for R in shifted[1:]:
                np.maximum(best, rx[a:a + 1024] @ R, out=best)
            out[a:a + 1024] = (1 - np.clip(best, -1, 1)) / 2
        return out

    def _matrix(self, values, scratch, name, exact_max_n):
        shift = self._shift(values.shape[1])
        if self.denoise_window > 1:
            values = denoise(values, self.denoise_window)
        if shift is None:
            return spearman_map(values, scratch, name, exact_max_n, self.preprocess)
        return lag_spearman_map(values, scratch, name, shift, exact_max_n, self.preprocess)
