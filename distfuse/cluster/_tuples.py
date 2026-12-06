"""DistLabelLagFuse: каждая запись (взгляд, по умолчанию — канал) отдельно, потом сборка кортежей меток.

Вместо одной усреднённой матрицы — полный DistLagFuse по каждой записи (stage 1 + stage 2), и у объекта получается
кортеж меток (метка в записи 0, метка в записи 1, ...).
  * Кортеж, который носят не меньше ``min_support`` объектов, считается настоящим классом.
  * Объект с редким кортежем (ошибся или отказал один взгляд) достраивается: ему подбирается поддержанный кортеж
    с наименьшим числом несовпадений по записям, где у объекта есть метка; при равенстве — с наименьшей средней
    нормированной дистанцией до кластеров этого кортежа.
  * Если и лучшая достройка далека (ошибка > ``reject``), объект остаётся неназначенным.
"""
import numpy as np


def cluster_representatives(distance, labels, max_representatives=3, cap=1500, seed=11):
    """До трёх представителей (медоидов) на кластер: первый — центр, следующие — самые далёкие от уже выбранных."""
    rng = np.random.default_rng(seed)
    result = {}
    for label in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == label)
        pool = members if len(members) <= cap else rng.choice(members, cap, replace=False)
        local = np.asarray(distance[np.ix_(pool, pool)], dtype=np.float64)
        selected = [int(np.argmin(local.mean(axis=1)))]
        while len(selected) < min(max_representatives, len(pool)):
            nearest = local[:, selected].min(axis=1)
            nearest[selected] = -np.inf
            finite = nearest[np.isfinite(nearest)]
            cutoff = np.quantile(finite, 0.9) if len(finite) else np.inf
            candidates = np.flatnonzero((nearest >= 0) & (nearest <= cutoff))
            if not len(candidates):
                candidates = np.flatnonzero(nearest >= 0)
            selected.append(int(candidates[np.argmax(nearest[candidates])]))
        result[int(label)] = pool[selected]
    return result


def cluster_scores(distance, labels):
    """Нормированная дистанция каждого объекта до каждого кластера канала: среднее до двух ближайших
    представителей, делённое на 95-й процентиль той же величины у членов кластера (1 ≈ «как свой член»)."""
    clusters = np.unique(labels[labels >= 0])
    if not len(clusters):
        return clusters, np.zeros((len(labels), 0))
    representatives = cluster_representatives(distance, labels)
    score = np.full((len(labels), len(clusters)), np.inf, dtype=np.float64)
    scales = np.ones(len(clusters), dtype=np.float64)
    for column, label in enumerate(clusters):
        reps = representatives[int(label)]
        values = np.asarray(distance[:, reps], dtype=np.float64).copy()
        for position, member in enumerate(reps):
            values[member, position] = np.inf          # представитель не сравнивается сам с собой
        take = min(2, max(1, len(reps) - 1))
        score[:, column] = np.sort(values, axis=1)[:, :take].mean(axis=1)
        own = score[labels == label, column]
        finite = own[np.isfinite(own)]
        scales[column] = max(np.quantile(finite, 0.95) if len(finite) else 1.0, 1e-6)
    return clusters, score / scales[None, :]


def supported_tuples(channel_labels, min_support):
    """Кортежи меток, которые носят не меньше min_support объектов (у объекта метка есть во всех каналах)."""
    matrix = np.column_stack(channel_labels)
    valid = (matrix >= 0).all(axis=1)
    if not valid.any():
        return np.zeros((0, matrix.shape[1]), dtype=np.int64), np.zeros(0, dtype=np.int64)
    tuples, counts = np.unique(matrix[valid], axis=0, return_counts=True)
    keep = counts >= min_support
    return tuples[keep], counts[keep]


def repair_cost(channel_labels, channel_scores, min_support):
    """Сборка кортежей с достройкой. Возвращает: base — номер поддержанного кортежа у объектов, чей кортеж
    поддержан как есть (иначе −1); todo — объекты для достройки; best, cost — лучший кортеж и его ошибка."""
    matrix = np.column_stack(channel_labels)
    n, dimension = matrix.shape
    tuples, _ = supported_tuples(channel_labels, min_support)
    base = np.full(n, -1, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    if not len(tuples):
        return base, empty, empty, np.zeros(0), tuples
    lookup = {t: i for i, t in enumerate(map(tuple, tuples.tolist()))}
    valid = (matrix >= 0).all(axis=1)
    for i in np.flatnonzero(valid):
        base[i] = lookup.get(tuple(matrix[i].tolist()), -1)
    todo = np.flatnonzero((base < 0) & (matrix >= 0).any(axis=1))     # есть метка хотя бы в одном канале
    if not len(todo):
        return base, todo, empty, np.zeros(0), tuples
    rows = matrix[todo]
    mismatches = np.zeros((len(todo), len(tuples)), dtype=np.int64)
    cost = np.zeros((len(todo), len(tuples)), dtype=np.float64)
    for d, (clusters, normalised) in enumerate(channel_scores):
        mismatches += (rows[:, d:d + 1] >= 0) & (rows[:, d:d + 1] != tuples[None, :, d])   # пропуск — не ошибка
        cost += normalised[todo][:, np.searchsorted(clusters, tuples[:, d])]
    cost /= dimension
    cost = np.where(mismatches == mismatches.min(axis=1, keepdims=True), cost, np.inf)
    best = cost.argmin(axis=1)
    return base, todo, best.astype(np.int64), cost[np.arange(len(todo)), best], tuples


def repaired_labels(base, todo, best, cost, reject):
    labels = base.copy()
    take = cost <= reject
    labels[todo[take]] = best[take]
    return labels


def dlf_source(channel_coarse, labels):
    """C1 — stage 1 каждого канала пометил объект шумом; CX — остальные отказы DistLabelFuse."""
    all_noise = np.all(np.column_stack(channel_coarse) < 0, axis=1)
    source = np.full(len(labels), "", dtype=object)
    unassigned = np.asarray(labels) < 0
    source[unassigned & all_noise] = "C1"
    source[unassigned & ~all_noise] = "CX"
    return source
