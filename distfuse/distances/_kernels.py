"""Численное ядро расстояний: как сравнить два ряда одного канала. Классы-обёртки — в соседних модулях.

    Spearman (spearman_map, lag_spearman_map) — совпадает ли рисунок рядов во времени, со сдвигом или без;
    scattering (scattering_features)         — какие колебания и на каких масштабах есть в ряду;
    ordinal patterns (ordinal_profile)       — как часто ряд растёт / падает / разворачивается.

Код перенесён из ``combination_promo.ipynb`` (раздел 1.5) без изменений вычислений: метки совпадают с ноутбуком
побитово (``distfuse/tests/test_equivalence.py``). Матрицы N×N пишутся в memmap блоками строк.
"""
import itertools
import warnings

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import rankdata
from sklearn.preprocessing import normalize

T_REF = 500                     # длина ряда, при которой заданы все постоянные ниже
LAG_REF = 10                    # допуск сдвига ±10 отсчётов при T = 500
ORD_ORDER, ORD_LAGS = 3, (1, 4, 16)
SCAT_Q, SCAT_MAX_ORDER = 4, 1

warnings.filterwarnings("ignore", message="Signal support is too small")


def lag_of(length):
    """Допуск сдвига в отсчётах для ряда длины ``length``: 10 при T = 500, пропорционально длине."""
    return max(1, int(round(LAG_REF * length / T_REF)))


def safe_log1p(v):
    return np.log1p(v - v.min(axis=1, keepdims=True) + 1e-8)


PREPROCESS = ("log", "legacy", "znorm", None)


def preprocess(values, kind="log"):
    """Предобработка ряда перед компонентами канала.

    "log"    — деление на модуль 80-го процентиля ряда (масштаб уходит), затем log. Если процентиль нулевой
               (разреженный ряд), делитель 1e-8, как в ноутбуках.
    "legacy" — как в ноутбуках: делитель — сам процентиль, и при отрицательном процентиле ряд переворачивается
               (меняется знак его корреляции со всеми остальными). Нужен только для воспроизведения эталонных
               меток; на неотрицательных рядах совпадает с "log".
    "znorm"  — z-норма ряда, без log.
    None     — ряд как есть.

    Spearman (sp, spL) зависит только от порядка значений внутри ряда, поэтому для него все варианты, кроме
    переворота в "legacy", равносильны; разница видна в scattering.
    """
    if kind is None:
        return values
    if kind == "znorm":
        sd = values.std(1, keepdims=True)
        return (values - values.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)
    mx = values.max(1)
    q80 = np.quantile(values, 0.8, 1)
    sc = np.where(mx > 0, q80, mx)
    if kind == "log":
        sc = np.abs(sc)
    elif kind != "legacy":
        raise ValueError(f"preprocess должен быть одним из {PREPROCESS}, получено {kind!r}")
    sc[sc == 0] = 1e-8
    return safe_log1p(values / sc[:, None])


def spearman_map(values, scratch, name, exact_max_n, kind="log"):
    """sp: (1 − ρ) / 2, ρ — корреляция Спирмена между рядами (после preprocess)."""
    n = len(values)
    dtype = np.float32 if n > exact_max_n else np.float64
    out = scratch.newmap(name, n, dtype)
    r = rankdata(preprocess(values, kind), axis=1).astype(dtype)
    if n <= exact_max_n:
        # Постоянный ряд: ρ = NaN, как в ноутбуках и в 0.2.0 (ECDF ставит NaN выше всех пар — «дальше всех»).
        # В блочной ветке ниже и в spL у него ρ = 0; это расхождение сохранено ради эквивалентности.
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(r)
        for s in range(0, n, 256):
            out[s:s + 256] = (1 - c[s:s + 256]) / 2
        del c
    else:                                    # большой N: та же корреляция через нормированные ранги, блоками
        r -= r.mean(1, keepdims=True)
        r /= np.sqrt((r * r).sum(1, keepdims=True)) + 1e-12
        for s in range(0, n, 256):
            c = r[s:s + 256] @ r.T
            np.clip(c, -1, 1, out=c)
            c -= 1.0
            c *= -0.5
            out[s:s + 256] = c
    out.flush()
    return out


def rolled_views(r, lag):
    """``[np.roll(r, s, axis=1) for s in -lag..lag]`` без 2·lag+1 копий: срезы одного массива [r | r].
    Копии занимали (2·lag+1)·N·T·8 байт — 13 GB при N = 10 000, T = 2000; срезы — 2·N·T·8. Произведения с ними
    побитово те же (проверено на OpenBLAS в один поток, как в эталонных тестах)."""
    t = r.shape[1]
    rr = np.concatenate([r, r], axis=1)
    return [rr[:, (-s) % t:(-s) % t + t] for s in range(-lag, lag + 1)]


def lag_spearman_map(values, scratch, name, lag, exact_max_n, kind="log"):
    """spL: (1 − max_{|s| ≤ lag} ρ_s) / 2, ρ_s — корреляция рангов при циклическом сдвиге одного ряда на s.
    Предобработка и ранги — как у sp. Максимум по двум направлениям (i к j и j к i) симметризуется."""
    n = len(values)
    dtype = np.float32 if n > exact_max_n else np.float64
    r = rankdata(preprocess(values, kind), axis=1).astype(dtype)
    r -= r.mean(1, keepdims=True)
    r /= np.sqrt((r * r).sum(1, keepdims=True)) + 1e-12
    rolled = rolled_views(r, lag)
    out = scratch.newmap(name, n, dtype)
    for a in range(0, n, 256):                          # лучшая корреляция по всем сдвигам
        best = r[a:a + 256] @ rolled[0].T
        for R in rolled[1:]:
            np.maximum(best, r[a:a + 256] @ R.T, out=best)
        out[a:a + 256] = best
    del rolled
    for a in range(0, n, 256):                          # симметризация и перевод в расстояние
        for b in range(a, n, 256):
            v = np.maximum(out[a:a + 256, b:b + 256], out[b:b + 256, a:a + 256].T)
            v = (1 - np.clip(v, -1, 1)) / 2
            out[a:a + 256, b:b + 256] = v
            out[b:b + 256, a:a + 256] = v.T
    np.fill_diagonal(out, 0)
    out.flush()
    return out


def scattering_coefficients(values, J=None, kind="log", Q=SCAT_Q):
    """Scattering первого порядка (вейвлеты, модуль, усреднение по времени) и log: (признаки, порядок каждого)."""
    from kymatio.scattering1d.frontend.numpy_frontend import ScatteringNumPy1D as Scattering1D

    J = min(7, int(np.floor(np.log2(values.shape[1]))) - 1) if J is None else J
    s = Scattering1D(J=J, shape=values.shape[1], Q=Q, max_order=SCAT_MAX_ORDER)
    Sx = s(preprocess(values, kind).astype(np.float32)).mean(axis=2)
    return np.log1p(Sx), s.meta()["order"]


def scattering_features(values, J=None, kind="log", Q=SCAT_Q):
    """sc, признаки: scattering первого порядка, log, z-норма каждого коэффициента по объектам ``values``."""
    Sl, orders = scattering_coefficients(values, J, kind, Q)
    Sn = np.zeros_like(Sl)
    for o in range(SCAT_MAX_ORDER + 1):                 # z-норма каждого коэффициента внутри своего порядка
        m = orders == o
        So = Sl[:, m]
        Sn[:, m] = (So - So.mean(0, keepdims=True)) / (So.std(0, keepdims=True) + 1e-8)
    return Sn


# Порядковый паттерн длины 3: какое из трёх значений наименьшее, среднее, наибольшее. Таких паттернов 3! = 6.
_ORD_PERMS = [p[0] * 9 + p[1] * 3 + p[2] for p in itertools.permutations(range(ORD_ORDER))]
_FLAT = -1                      # код плоского окна
N_PATTERNS = len(_ORD_PERMS)


def ordinal_profile(values, lags=ORD_LAGS, flat_bin=False):
    """or, признаки: частоты 6 порядковых паттернов (Bandt–Pompe) на каждом лаге, под корнем; вектор
    единичной нормы. Окно лага τ — значения x[t], x[t+τ], x[t+2τ].

    Равные значения стабильная сортировка упорядочивает по времени (обычная практика: ordpy, pdc; у Bandt–Pompe
    ничьи разбиваются малым шумом), как в ноутбуках и в distfuse 0.2.0: полностью плоское окно [a, a, a] и окна
    [a, a, b], [a, b, b] при b > a — «рост», в «спад» не попадает ни одно окно с ничьей. ``flat_bin=True`` отправляет
    в отдельную, седьмую корзину каждого шага только полностью плоские окна (класс «все равны» обобщённых паттернов,
    Bian и др. 2012); частичные ничьи остаются как есть. Если плоские окна в данных есть, меняются ранги ECDF всех
    пар в общей матрице. Если их нет, на точном пути результат тот же; на пути большого N (float32) лишний нулевой
    столбец меняет округление косинуса и выборочную ECDF."""
    n, t = values.shape
    bins = _ORD_PERMS + [_FLAT] if flat_bin else _ORD_PERMS
    blocks = []
    for lag in lags:
        idx = np.arange(t - (ORD_ORDER - 1) * lag)
        window = np.stack([values[:, idx + k * lag] for k in range(ORD_ORDER)], axis=2)
        order = np.argsort(window, axis=2, kind="stable")
        code = order[:, :, 0] * 9 + order[:, :, 1] * 3 + order[:, :, 2]
        if flat_bin:
            flat = (window[:, :, 0] == window[:, :, 1]) & (window[:, :, 1] == window[:, :, 2])
            code = np.where(flat, _FLAT, code)
        hist = np.stack([(code == c).mean(axis=1) for c in bins], axis=1)
        blocks.append(np.sqrt(hist))
    return np.concatenate(blocks, axis=1) / np.sqrt(len(lags))


def cosine_map(features, scratch, name, dtype):
    """Косинусное расстояние между векторами признаков (для sc и or)."""
    n = len(features)
    out = scratch.newmap(name, n, dtype)
    z = normalize(np.asarray(features, dtype=dtype))
    for start in range(0, n, 256):
        b = 1 - z[start:start + 256] @ z.T
        np.clip(b, 0, 2, out=b)
        out[start:start + 256] = b
    np.fill_diagonal(out, 0)
    out.flush()
    return out


def denoise(X, k):
    """Медианный фильтр окна k вдоль времени; k ≤ 1 — без фильтра."""
    return median_filter(X, size=(1, k)) if k > 1 else X


def rank_rows(values):
    """Ранги каждого ряда, центрированные и нормированные: скалярное произведение двух строк = ρ Спирмена."""
    r = rankdata(values, axis=1)
    r -= r.mean(1, keepdims=True)
    return r / (np.sqrt((r * r).sum(1, keepdims=True)) + 1e-12)


def spear_dist(X):
    """(1 − ρ) / 2 между рядами X (в памяти). У постоянного ряда ρ = 0 со всеми, как в ``rank_rows``; на
    непостоянных рядах побитово равно ``scipy.stats.spearmanr``."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(rankdata(X, axis=1))
    c[np.isnan(c)] = 0.0
    D = (1 - c) / 2
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D
