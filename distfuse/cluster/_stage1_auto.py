"""Автокалибровка порогов stage 1 без меток: ``min_cluster_size="auto"``, ``min_samples="auto"``.

Правило A5m из ``investigations/stage1_autocalibration_r2.ipynb`` (раздел 5, заморожено до holdout; отбор кандидатов
и раунд 1 — ``investigations/stage1_autocalibration.ipynb``). Код исследования —
``investigations/_autocal_r2.run_plateau(specs, "A5m")`` → ``_autocal.cand_plateau(spec, ms_multi(N), grid_A5)``.
Алгоритм и константы здесь те же; менять их — значит проводить новый раунд со свежим holdout.

1. Вход — матрица stage 1 (N×N; у ``DistLagFuse`` — общая матрица, ECDF-ранги смеси). Метки не используются.
2. Варианты ``min_samples``: {1, 3, max(3, round(log₂ N))}.
3. Сетка ``min_cluster_size``: ``np.unique(np.geomspace(5, max(6, N // 3), k).astype(int))``, k = 7 при N ≤ 3000,
   иначе 9.
4. В каждой точке (ms, mcs) — HDBSCAN stage 1 (``eom``).
5. Согласие соседних точек сетки при одном ms — ARI на общих ядрах (``_pair_ari``; 0, если общих ядер меньше 10 или
   на них у одного из разбиений меньше двух кластеров).
6. Плато при каждом ms — самый длинный отрезок пар с согласием ≥ 0.8, берётся точка «начало + длина // 2»; плато
   нет — точка пары с наибольшим согласием, длина 0 (``_plateau_index``).
7. Выбирается ms с самым длинным плато; ничья — больший ms.
8. Permutation-null для выбранной точки: ``default_rng(0)``, B = 5 при N > 3000, иначе 9 перемешиваний значений
   верхнего треугольника (матрица симметрична, диагональ нулевая); HDBSCAN ``eom``; null — наибольшая доля ядер
   среди перемешиваний, где кластеров ≥ 2 (иначе 0).
9. Если в выбранной точке кластеров ≥ 2 и доля ядер > null — пороги stage 1 = выбранная точка, иначе 30/10.

Отличия от кода исследования — только в способе счёта, не в результате: дерево HDBSCAN строится один раз на ms
(``dense_hdbscan_grid``), перемешанная матрица лежит на диске в типе исходной, а null не считается, если в
выбранной точке меньше двух кластеров (точка всё равно отвергается). Совпадение выбранных точек с кодом
исследования проверяет ``distfuse/tests/test_stage1_auto.py``.
"""
import time

import numpy as np

from ..distances._storage import evict, release
from ._stage1 import _DENSE_OK, _single_linkage, dense_hdbscan, dense_hdbscan_grid
from ._stage2 import _pair_ari, _plateau_index

AUTO = "auto"
A5M = "a5m"
PERSISTENCE_MEASURES = ("distance", "size")
PLSCAN_MODES = {
    "auto": (3, "distance"),
    "distance": (3, "distance"),
    "plscan": (3, "distance"),
    "plscan_dist": (3, "distance"),
    "size": (5, "size"),
    "auto_size": (5, "size"),
    "plscan_size": (5, "size"),
    "plscan_35log": ("35log", "distance"),
}
AUTO_MODES = (A5M, *PLSCAN_MODES)
FALLBACK = (30, 10)                 # «структуры нет»: умолчание stage 1
SELECTION_METHOD = "eom"            # правило выбрано и проверено с eom, независимо от stage1_method
GRID_K_SMALL, GRID_K_BIG, GRID_BIG_N = 7, 9, 3000
NULL_B_SMALL, NULL_B_BIG, NULL_BIG_N = 9, 5, 3000
NULL_SEED = 0


def is_auto(value):
    """Старое правило A5m раунда 2 ('a5m')."""
    return isinstance(value, str) and value == A5M


def is_plscan(value):
    """Новое правило PLSCAN раунда 3 ('auto', 'plscan', 'plscan_dist', 'plscan_size', 'plscan_35log')."""
    return isinstance(value, str) and value in PLSCAN_MODES


def is_auto_any(value):
    return is_auto(value) or is_plscan(value)


def check_pair(mcs, ms, mcs_name, ms_name):
    """Пороги — пара целых или одинаковая пара из AUTO_MODES ('auto', 'plscan', 'plscan_size', 'plscan_35log')."""
    if is_auto_any(mcs) or is_auto_any(ms):
        if mcs != ms:
            raise ValueError(f"{mcs_name}={mcs!r} и {ms_name}={ms!r} задаются только одинаковой парой авторежима "
                             f"из {AUTO_MODES}")
    for name, value in ((mcs_name, mcs), (ms_name, ms)):
        if isinstance(value, str) and not is_auto_any(value):
            raise ValueError(f"{name} должен быть целым, None или одним из {AUTO_MODES}, получено {value!r}")


def ms_options(n):
    """Варианты min_samples: {1, 3, max(3, round(log₂ N))} по возрастанию."""
    return sorted({1, 3, max(3, int(round(np.log2(n))))})


def mcs_grid(n):
    """Сетка min_cluster_size: от 5 до max(6, N // 3), 7 точек при N ≤ 3000, иначе 9 (целые, без повторов)."""
    k = GRID_K_SMALL if n <= GRID_BIG_N else GRID_K_BIG
    return [int(g) for g in np.unique(np.geomspace(5, max(6, n // 3), k).astype(int))]


def _upper_triangle(d):
    """Значения над диагональю построчно (как ``d[np.triu_indices(n, 1)]``), в типе матрицы."""
    n = len(d)
    out = np.empty(n * (n - 1) // 2, dtype=d.dtype)
    pos = 0
    for a in range(0, n, 256):
        block = np.asarray(d[a:a + 256])
        for i in range(len(block)):
            row = block[i, a + i + 1:]
            out[pos:pos + len(row)] = row
            pos += len(row)
    evict(d)
    return out


def _fill_symmetric(out, vals, starts):
    """Записать перемешанные значения в верхний треугольник ``out`` и отразить их вниз; диагональ — 0."""
    n = len(out)
    step = 256
    for a in range(0, n, step):
        b = min(a + step, n)
        block = np.zeros((b - a, n), dtype=out.dtype)
        for i in range(a, min(b, n - 1)):
            block[i - a, i + 1:] = vals[starts[i]:starts[i + 1]]
        if a:
            block[:, :a] = np.asarray(out[:a, a:b]).T          # строки выше уже записаны
        sub = block[:, a:b]
        low = np.tril_indices(b - a, -1)
        sub[low] = sub.T[low]
        out[a:b] = block
    if isinstance(out, np.memmap):
        out.flush()


def null_core_fraction(d, mcs, ms, scratch):
    """Permutation-null: наибольшая доля ядер HDBSCAN (eom) среди B перемешиваний верхнего треугольника, где
    кластеров ≥ 2. Перемешивания накапливаются: каждое следующее перемешивает уже перемешанные значения."""
    n = len(d)
    B = NULL_B_BIG if n > NULL_BIG_N else NULL_B_SMALL
    rng = np.random.default_rng(NULL_SEED)
    vals = _upper_triangle(d)
    starts = np.r_[0, np.cumsum(np.arange(n - 1, 0, -1))]
    shuffled = scratch.newmap("null", n, d.dtype)
    best = 0.0
    try:
        for _ in range(B):
            rng.shuffle(vals)
            _fill_symmetric(shuffled, vals, starts)
            sub = dense_hdbscan_grid(shuffled, [mcs], ms, scratch, SELECTION_METHOD)[0]
            if len(set(sub) - {-1}) >= 2:
                best = max(best, float((sub != -1).mean()))
    finally:
        del vals
        release(shuffled, True)
    return best


def select_thresholds(d, scratch):
    """Правило A5m на матрице stage 1 ``d``. Возвращает диагностику (dict):

    min_cluster_size, min_samples — пороги, которые надо использовать (выбранная точка или 30/10);
    proposed — точка по плато (mcs, ms); reliable — прошла ли она проверку (кластеров ≥ 2 и доля ядер > null);
    plateau — длина плато выбранного ms (в парах соседей); n_clusters, core_fraction — разбиение в точке;
    null_core_fraction — порог null (None, если кластеров < 2 и null не считался);
    curves — {ms: {"grid": [...], "agreement": [...], "mcs": ..., "plateau": ...}}; seconds.
    """
    started = time.perf_counter()
    n = len(d)
    grid = mcs_grid(n)
    choices = []
    for ms in ms_options(n):
        parts = dense_hdbscan_grid(d, grid, ms, scratch, SELECTION_METHOD)
        agreement = [float(_pair_ari(parts[j], parts[j + 1])) for j in range(len(parts) - 1)]
        idx, plateau = _plateau_index(agreement)
        choices.append(dict(ms=ms, mcs=grid[idx], plateau=int(plateau), agreement=agreement, partition=parts[idx]))
    best = max(choices, key=lambda c: (c["plateau"], c["ms"]))
    part = best["partition"]
    k = len(set(part) - {-1})
    core = float((part != -1).mean())
    null = null_core_fraction(d, best["mcs"], best["ms"], scratch) if k >= 2 else None
    reliable = bool(k >= 2 and core > null)
    point = (best["mcs"], best["ms"]) if reliable else FALLBACK
    return dict(min_cluster_size=int(point[0]), min_samples=int(point[1]),
                proposed=(int(best["mcs"]), int(best["ms"])), reliable=reliable, plateau=best["plateau"],
                n_clusters=int(k), core_fraction=core, null_core_fraction=null,
                curves={c["ms"]: dict(grid=list(grid), agreement=c["agreement"], mcs=int(c["mcs"]),
                                      plateau=c["plateau"]) for c in choices},
                seconds=time.perf_counter() - started)


def _plscan_single_ms(d, ms, pm, method, scratch):
    """Построить MST на диске для ``ms`` и выбрать ``min_cluster_size`` через PLSCAN."""
    from fast_plscan import PLSCAN
    n = len(d)
    if n <= max(2, ms):
        return 30, 0.0, np.full(n, -1, dtype=np.int64), []
    if _DENSE_OK:
        from sklearn.cluster._hdbscan.hdbscan import tree_to_labels
        tree = _single_linkage(d, ms, scratch)
        edges = np.column_stack([tree["left_node"], tree["right_node"], tree["value"]]).astype(np.float64)
        c = PLSCAN(
            min_samples=max(2, ms),
            metric="precomputed",
            min_cluster_size=float(max(5, ms)),
            max_cluster_size=float(max(6, n // 3)),
            persistence_measure=pm,
        ).fit((edges, n))
        tr = c.persistence_trace_.to_numpy()
        if len(tr) and tr["persistence"].max() > 0:
            idx = int(np.argmax(tr["persistence"]))
            opt_mcs = int(round(tr["min_size"][idx]))
            max_p = float(tr["persistence"][idx])
        else:
            opt_mcs, max_p = FALLBACK[0], 0.0
        labels = (c.labels_.astype(np.int64) if method == "leaf"
                  else tree_to_labels(tree, opt_mcs, method, False, 0.0, None)[0])
        trace_list = [(int(round(r["min_size"])), float(r["persistence"])) for r in tr]
        return opt_mcs, max_p, labels, trace_list
    dense = np.asarray(d, dtype=np.float32)
    c = PLSCAN(
        min_samples=max(2, ms),
        metric="precomputed",
        min_cluster_size=float(max(5, ms)),
        max_cluster_size=float(max(6, n // 3)),
        persistence_measure=pm,
    ).fit(dense)
    tr = c.persistence_trace_.to_numpy()
    if len(tr) and tr["persistence"].max() > 0:
        idx = int(np.argmax(tr["persistence"]))
        opt_mcs = int(round(tr["min_size"][idx]))
        max_p = float(tr["persistence"][idx])
    else:
        opt_mcs, max_p = FALLBACK[0], 0.0
    labels = dense_hdbscan(d, opt_mcs, ms, scratch, method)
    trace_list = [(int(round(r["min_size"])), float(r["persistence"])) for r in tr]
    return opt_mcs, max_p, labels, trace_list


def select_plscan(d, scratch, mode="auto", method=SELECTION_METHOD, min_ms=None, persistence_measure=None):
    """Выбор порогов stage 1 через PLSCAN (Persistent Multiscale Density-based Clustering, arXiv:2512.16558).

    По умолчанию выбирает размер кластера по персистентности расстояний в дереве связей
    (``persistence_measure="distance"``); опция ``persistence_measure="size"`` (или ``mode="size"`` /
    ``"plscan_size"``) взвешивает персистентность числом объектов в кластере.
    min_ms:
        Нижняя граница для локальной окрестности в правиле фона при D ≥ 2 каналах (компенсирует затухание
        вероятности единогласного шума p^D по D каналам).
    Возвращает (dict диагностики, labels stage 1).
    """
    started = time.perf_counter()
    n = len(d)
    effective_mode = "plscan_size" if (mode in ("auto", "plscan") and persistence_measure == "size") else mode
    ms_spec, pm = PLSCAN_MODES[effective_mode]
    if persistence_measure is not None:
        if persistence_measure not in PERSISTENCE_MEASURES:
            raise ValueError(f"persistence_measure должен быть одним из {PERSISTENCE_MEASURES}, "
                             f"получено {persistence_measure!r}")
        pm = persistence_measure
    if ms_spec == "35log":
        lg = max(3, int(round(np.log2(max(8, n)))))
        pool = sorted({max(m, min_ms or 1) for m in (3, 5, lg)})
    else:
        pool = [max(int(ms_spec), int(min_ms or 1))]
    best = None
    curves = {}
    for ms in pool:
        opt_mcs, max_p, labels, trace_list = _plscan_single_ms(d, ms, pm, method, scratch)
        curves[ms] = dict(mcs=int(opt_mcs), persistence=float(max_p), trace=trace_list)
        if best is None or (max_p, ms) > (best[1], best[0]):
            best = (ms, max_p, opt_mcs, labels)
    ms, max_p, opt_mcs, labels = best
    k = int(len(set(labels) - {-1}))
    core = float((labels != -1).mean())
    reliable = bool(k >= 2 and max_p > 0)
    if not reliable:
        opt_mcs, ms = FALLBACK
        labels = dense_hdbscan(d, opt_mcs, ms, scratch, method)
        k = int(len(set(labels) - {-1}))
        core = float((labels != -1).mean())
    info = dict(
        mode=mode,
        min_cluster_size=int(opt_mcs),
        min_samples=int(ms),
        proposed=(int(opt_mcs), int(ms)),
        reliable=reliable,
        persistence=float(max_p),
        persistence_measure=pm,
        n_clusters=k,
        core_fraction=core,
        curves=curves,
        seconds=time.perf_counter() - started,
    )
    return info, labels
