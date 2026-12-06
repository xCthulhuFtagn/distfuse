"""ECDF-ранги: расстояние пары заменяется долей пар, которые ближе. Так разные по шкале расстояния лежат на [0, 1]
и их можно складывать."""
import numpy as np

_ECDF_CHUNK = 2_000_000                 # сколько пар обрабатывать за раз в точной ECDF


def _upper_rows(d, i, j):
    """Верхние части строк i..j−1 матрицы d (над диагональю) одним массивом float64."""
    n = len(d)
    out = np.empty(sum(n - row - 1 for row in range(i, j)), dtype=np.float64)
    pos = 0
    for row in range(i, j):
        out[pos:pos + n - row - 1] = d[row, row + 1:]
        pos += n - row - 1
    return out


def _sample_ecdf_knots(d, size=4_000_000):
    """ECDF по случайной выборке 4 млн пар (для N > exact_max_n, где все пары не помещаются в память)."""
    n = len(d)
    rng = np.random.default_rng(12345)
    ii, jj = rng.integers(0, n, size), rng.integers(0, n, size)
    selected = ii != jj
    sample = np.asarray(d[ii[selected], jj[selected]], dtype=np.float64)
    sample = sample[np.isfinite(sample)]
    knots, counts = np.unique(sample, return_counts=True)
    return knots, (np.cumsum(counts, dtype=np.float64) - counts / 2) / counts.sum()


def ecdf_map(d, scratch, name, exact_max_n):
    """Расстояние → ECDF-ранг: доля пар, которые ближе (средний ранг при равенстве). Результат на [0, 1]."""
    n = len(d)
    if n > exact_max_n:                                   # большой N: интерполяция по выборочной ECDF
        knots, values = _sample_ecdf_knots(d)
        out = scratch.newmap(name, n, np.float32)
        for start in range(0, n, 128):
            raw = np.asarray(d[start:start + 128], dtype=np.float32)
            block = np.interp(raw, knots, values).astype(np.float32)
            block[~np.isfinite(raw)] = 1.0
            out[start:start + len(block)] = block
        np.fill_diagonal(out, 0)
        out.flush()
        return out
    # Точные ранги всех пар верхнего треугольника. Треугольник сортируется один раз, а ранг пары ищется в нём
    # двоичным поиском по кускам строк: пик памяти ≈ 8·m байт (m — число пар), а не 6–8 таких массивов у rankdata
    # (2.5 GB при N = 10 000). Результат побитово тот же: средний ранг ничьей — те же полуцелые числа.
    m = n * (n - 1) // 2
    srt = _upper_rows(d, 0, n - 1)
    finite = np.isfinite(srt)
    if not finite.any():
        raise ValueError("Нет конечных внедиагональных расстояний")
    fill = None if finite.all() else srt[finite].max() + 1.0      # неконечные — дальше всех (max + 1)
    if fill is not None:
        srt[~finite] = fill
    del finite
    srt.sort()
    out = scratch.newmap(name, n, np.float64)
    i = 0
    while i < n - 1:
        j, size = i, 0                                    # строки i..j−1, чьи верхние части влезают в кусок
        while j < n - 1 and (size == 0 or size + (n - j - 1) <= _ECDF_CHUNK):
            size += n - j - 1
            j += 1
        q = _upper_rows(d, i, j)
        if fill is not None:
            q[~np.isfinite(q)] = fill
        order = np.argsort(q)
        qs = q[order]
        left = np.searchsorted(srt, qs, "left")
        right = np.searchsorted(srt, qs, "right")
        rank = np.empty(size, dtype=np.float64)
        rank[order] = (left + 1) + (right - left - 1) / 2     # средний ранг, как rankdata(method="average")
        del order, qs, left, right
        pos = 0
        for row in range(i, j):
            out[row, row + 1:] = rank[pos:pos + n - row - 1] / (m + 1)
            pos += n - row - 1
        i = j
    del srt
    for a in range(0, n, 256):                            # нижний треугольник — транспонированием блоков
        for b in range(a, n, 256):
            block = np.array(out[a:a + 256, b:b + 256])
            if a == b:
                out[a:a + 256, b:b + 256] = np.triu(block, 1) + np.tril(block.T, -1)
            else:
                out[b:b + 256, a:a + 256] = block.T
    np.fill_diagonal(out, 0)
    out.flush()
    return out


def fit_knots(values):
    """Узлы ECDF по выборке расстояний (для перевода новых расстояний в ранги): (значения, средний ранг / число)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("Нет конечных расстояний для ECDF")
    knots, counts = np.unique(values, return_counts=True)
    return knots, (np.cumsum(counts, dtype=np.float64) - counts / 2) / counts.sum()


def apply_knots(raw, knots):
    """Расстояния → ранги по узлам ``fit_knots``; неконечные — 1."""
    raw = np.asarray(raw, dtype=np.float64)
    out = np.interp(raw, *knots)
    out[~np.isfinite(raw)] = 1.0
    return out
