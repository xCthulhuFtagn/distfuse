"""Stage 1: точный HDBSCAN на матрице расстояний с диска.

HDBSCAN ищет плотные группы. Объект, который не попал ни в одну плотную группу, получает метку −1 (шум) — это
первое решение «фон или сигнал». sklearn умеет HDBSCAN на готовой матрице только в памяти, поэтому граф mutual
reachability строится на диске, а дерево и метки считаются внутренними функциями sklearn 1.8.0. На другой версии
sklearn используется публичный ``HDBSCAN(metric="precomputed", copy=True)`` в памяти; метки тогда могут отличаться
от проверенных. ``copy=True`` обязателен: без него sklearn пишет mutual reachability прямо в матрицу на диске, а её
потом читают дораздача шума и следующие кластеризаторы.
"""
import warnings

import numpy as np
import sklearn

from ..distances._storage import evict, release

_DENSE_OK = sklearn.__version__ == "1.8.0"
if _DENSE_OK:
    from sklearn.cluster._hdbscan.hdbscan import _brute_mst, _process_mst, tree_to_labels


def dense_hdbscan(d, mcs, ms, scratch, method="eom"):
    """Точный HDBSCAN по матрице расстояний ``d`` (memmap). mcs — минимальный размер кластера, ms — min_samples."""
    return dense_hdbscan_grid(d, [mcs], ms, scratch, method, stacklevel=3)[0]


def dense_hdbscan_grid(d, mcs_values, ms, scratch, method="eom", stacklevel=2):
    """``dense_hdbscan`` при одном ``ms`` и нескольких ``mcs``: дерево HDBSCAN зависит только от ``ms``, поэтому
    оно строится один раз, а ``mcs`` меняет только выбор кластеров. Метки те же, что у ``dense_hdbscan`` в каждой
    точке по отдельности. Возвращает список меток в порядке ``mcs_values``."""
    n = len(d)
    if n <= ms:
        return [np.full(n, -1, dtype=np.int64) for _ in mcs_values]
    if not _DENSE_OK:
        from sklearn.cluster import HDBSCAN
        warnings.warn(f"scikit-learn {sklearn.__version__}: используется HDBSCAN(metric='precomputed') в памяти; "
                      "метки проверены только на scikit-learn 1.8.0.", RuntimeWarning, stacklevel=stacklevel)
        dense = np.asarray(d, dtype=np.float64)
        return [HDBSCAN(min_cluster_size=int(mcs), min_samples=int(ms), metric="precomputed",
                        cluster_selection_method=method, copy=True).fit_predict(dense) for mcs in mcs_values]
    tree = _single_linkage(d, ms, scratch)
    return [tree_to_labels(tree, int(mcs), method, False, 0.0, None)[0] for mcs in mcs_values]


def _single_linkage(d, ms, scratch):
    """Дерево single linkage по mutual reachability (core distance — расстояние до ms-го соседа)."""
    n = len(d)
    graph = scratch.newmap("mst", n, np.float64)
    core = np.empty(n, np.float64)
    for a in range(0, n, 128):                 # core distance: расстояние до ms-го ближайшего соседа
        block = np.array(d[a:a + 128], dtype=np.float64)
        core[a:a + len(block)] = np.partition(block, ms - 1, axis=1)[:, ms - 1]
    for a in range(0, n, 128):                 # mutual reachability: max(d(i, j), core(i), core(j))
        v = np.asarray(d[a:a + 128], dtype=np.float64)
        graph[a:a + len(v)] = np.maximum(np.maximum(v, core[a:a + len(v), None]), core[None, :])
    graph.flush()
    evict(d)
    evict(graph)
    mst = _brute_mst(np.asarray(graph), min_samples=ms)
    tree = _process_mst(mst)
    release(graph, True)
    return tree


def stage1_groups(coarse):
    """Группы stage 1 в фиксированном порядке (по возрастанию метки): от порядка зависят seed stage 2."""
    return [np.flatnonzero(coarse == label) for label in np.unique(coarse[coarse >= 0])]


def max_group(coarse):
    return int(np.bincount(coarse[coarse >= 0]).max()) if (coarse >= 0).any() else 0
