"""Stage 2: разделить группу stage 1 на классы.

Группа stage 1 обычно — одна форма сигнала, в которой смешаны её варианты. Stage 2 внутри группы строит матрицу
Spearman по сглаженным рядам и ищет в ней подгруппы:
  1) HDBSCAN на сетке размеров кластера; берётся середина самого длинного «плато», где разбиение устойчиво;
  2) разбиение принимается, только если ядра покрывают больше объектов, чем на перемешанной матрице
     (permutation-null: структура разрушена, распределение значений то же);
  3) объекты вне ядер получают метку голосованием k ближайших ядер (дораздача); если доля голосов меньше
     conf, объект остаётся неназначенным (−2, «воздержание»).
Расстояние stage 2 задаётся параметром ``stage2`` кластеризатора; по умолчанию — Spearman по сглаженным рядам
(медианный фильтр окна 7) с допуском сдвига |s| ≤ lag, среднее по каналам. Монотонные преобразования ряда (log,
деление на масштаб) на него не влияют: медиана и ранги с ними перестановочны.

Генератор случайных чисел — свой у каждой группы, ``default_rng(100000 + номер группы)``, и расходуется в
фиксированном порядке (перемешивания permutation-null, затем выбор k). Порядок менять нельзя: от него зависят метки.
"""
import numpy as np
from sklearn.base import clone
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score

from ..distances._kernels import denoise
from ..distances.channels import _per_channel, as_channel_distance
from ._stage1 import stage1_groups

K_NEIGHBOURS = 15               # дораздача: сколько ближайших ядер голосуют (если k не выбран автоматически)


def flat_rows(x, windows):
    """Какие объекты панели (n, T, D) постоянны хотя бы в одном канале: сами по себе и только после медианного
    фильтра stage 2 с окном ``windows[c]`` (разреженный ряд из одиночных всплесков фильтр окна 7 превращает в
    нули). У таких рядов ρ = 0 со всеми, то есть они одинаково далеки от всех объектов."""
    raw = np.zeros(len(x), dtype=bool)
    smooth = np.zeros(len(x), dtype=bool)
    for j in range(x.shape[2]):
        v = x[:, :, j]
        raw |= v.max(axis=1) == v.min(axis=1)
        if windows[j] > 1:
            d = denoise(v, windows[j])
            smooth |= d.max(axis=1) == d.min(axis=1)
    return raw, smooth & ~raw


class Stage2:
    """Расстояние stage 2: по каждому каналу своё расстояние и вес; матрица группы — взвешенное среднее по каналам.

    При равных весах каналов среднее считается так же, как в ноутбуках (сумма по каналам, делённая на их число), —
    от этого зависят последние биты."""

    def __init__(self, parts, names=None):
        self.parts = parts                         # [(канал, расстояние, вес)]
        self.names = names
        self.equal = all(w == parts[0][2] for _, _, w in parts)
        self.weight_sum = sum(w for _, _, w in parts)

    @classmethod
    def from_distance(cls, distance, dimension, names=None):
        spec = as_channel_distance(distance, stage2=True)
        resolved = spec.resolve(dimension, names, stage2=True)
        parts = [(c, _per_channel(e, spec._normalize(stage2=True)), resolved.channel_weights[c])
                 for e in resolved.entries for c in e.channels]
        return cls(parts, names)

    def restrict(self, channels):
        """Только каналы записи (DistLabelLagFuse: stage 2 записи — по её каналам)."""
        parts = [part for part in self.parts if part[0] in set(channels)]
        if not parts:
            labels = [self.names[c] for c in channels] if self.names is not None else list(channels)
            raise ValueError(f"stage2 не задаёт расстояние для каналов {labels}")
        return Stage2(parts, self.names)

    def windows(self, dimension):
        """Окно медианного фильтра stage 2 на каждом канале (для предупреждения о разреженных рядах)."""
        out = [1] * dimension
        for c, distance, _ in self.parts:
            inner = [item for _, item, _ in distance.leaves()] if hasattr(distance, "leaves") else [distance]
            out[c] = max([getattr(item, "denoise_window", 1) for item in inner] + [out[c]])
        return out

    def _combine(self, matrices):
        total = None
        for m, (_, _, w) in zip(matrices, self.parts):
            m = m if self.equal else m * w
            total = m if total is None else total + m
        return total / (len(self.parts) if self.equal else self.weight_sum)

    def has_auto_tune(self):
        """Нужен ли выбор допуска сдвига L без меток внутри каждой грубой группы."""
        return any(getattr(d, "lag", None) == "auto_tune" and hasattr(d, "cumulative_pairwise")
                   for _, d, _ in self.parts)

    def matrices_by_lag(self, x, rows, candidate_lags=None):
        """Словарь {L: средняя по каналам матрица расстояний группы rows} за один проход по сдвигам."""
        per_part = []
        for c, d, _ in self.parts:
            sub = x[rows, :, c]
            if getattr(d, "lag", None) == "auto_tune" and hasattr(d, "cumulative_pairwise"):
                per_part.append(clone(d).fit(sub).cumulative_pairwise(sub, candidate_lags))
            else:
                m = clone(d).fit(sub).pairwise(sub)
                per_part.append(m)
        dicts = [p for p in per_part if isinstance(p, dict)]
        if not dicts:
            raise ValueError("matrices_by_lag требует хотя бы одну часть с lag='auto_tune'")
        key_sets = {tuple(sorted(p)) for p in dicts}
        if len(key_sets) != 1:
            raise ValueError(
                "Все части stage2 с lag='auto_tune' должны давать одинаковые ключи сдвигов "
                f"(получены несовпадающие наборы: {sorted(key_sets)})"
            )
        lags = list(next(iter(key_sets)))
        return {L: self._combine(p[L] if isinstance(p, dict) else p for p in per_part) for L in lags}

    def matrix(self, x, rows):
        """Матрица расстояний группы ``rows`` (в памяти, float64)."""
        return self._combine(clone(d).fit(x[rows, :, c]).pairwise(x[rows, :, c]) for c, d, _ in self.parts)

    def rect(self, x, rows, core_rows, lag=None):
        """Расстояния всех членов группы до ядер подвыборки (giant-путь), float32."""
        out = np.zeros((len(rows), len(core_rows)), dtype=np.float32)
        for c, d, w in self.parts:
            dist = clone(d)
            if lag is not None and getattr(dist, "lag", None) == "auto_tune" and hasattr(dist, "cumulative_pairwise"):
                dist.lag = int(lag)
            part = dist.fit(x[rows, :, c]).pairwise(x[rows, :, c], x[core_rows, :, c])
            out += (part if self.equal else part * w).astype(np.float32)
        out /= len(self.parts) if self.equal else self.weight_sum
        return out


def hdbscan_precomputed(distances, mcs, ms, method="leaf"):
    return HDBSCAN(min_cluster_size=int(mcs), min_samples=int(ms), metric="precomputed",
                   cluster_selection_method=method, copy=True).fit_predict(distances)


def _ms_for(n):
    return max(3, int(round(np.log2(n))))


def _mcs_grid(n):
    """Сетка размеров кластера для поиска плато: от n/100 до n/3."""
    lo, hi = max(5, n // 100), max(6, n // 3)
    return np.unique(np.geomspace(lo, hi, 5 if n > 3000 else 7).astype(int))


def _pair_ari(a, b):
    """Согласие двух разбиений на объектах, которые оба считают ядрами."""
    m = (a != -1) & (b != -1)
    if m.sum() < 10 or len(set(a[m])) < 2 or len(set(b[m])) < 2:
        return 0.0
    return adjusted_rand_score(a[m], b[m])


def _null_max_core_frac(distances, mcs, ms, method, rng):
    """Permutation-null: какую долю ядер HDBSCAN находит в перемешанной матрице. Эвристический порог, не p-value."""
    n = distances.shape[0]
    B = 5 if n > 3000 else 9
    iu = np.triu_indices(n, 1)
    vals = distances[iu].copy()
    best = 0.0
    for _ in range(B):
        rng.shuffle(vals)
        Dn = np.zeros_like(distances)
        Dn[iu] = vals
        Dn += Dn.T
        sub = hdbscan_precomputed(Dn, mcs, ms, method)
        if len(set(sub) - {-1}) >= 2:
            best = max(best, (sub != -1).mean())
    del Dn, vals
    return best


def _core_block(D, rows, core):
    """Блок D[rows, core] для матрицы в памяти или для CoreDistances (giant-путь)."""
    if isinstance(D, CoreDistances):
        return np.ascontiguousarray(D[rows, core])
    return np.take(D[rows], core, axis=1)


def _nearest(D, rows, core, block, k):
    """Номера k ближайших ядер (позиции в ``core``) для строк ``rows``: множество то же, что даёт
    ``np.argsort(D[n, core])[:k]``. Где k-е и (k+1)-е расстояния равны (или NaN), берётся ровно это выражение:
    при ничьей на границе состав соседей зависит от реализации argsort."""
    m = block.shape[1]
    if k >= m:
        return np.broadcast_to(np.arange(m), (len(rows), m))
    part = np.argpartition(block, k, axis=1)
    top = np.take_along_axis(block, part[:, :k + 1], axis=1)
    nb = part[:, :k].copy()
    for i in np.flatnonzero(~(top[:, :k].max(axis=1) < top[:, k])):
        nb[i] = np.argsort(D[rows[i], core])[:k]
    return nb


def _vote(neighbour_labels, n_labels, k, conf):
    """Голосование: победитель — метка с наибольшим числом голосов (при равенстве — меньшая), принят, если его
    доля не меньше conf. ``neighbour_labels`` — номера меток соседей (n, k) в отсортированном списке меток."""
    n = len(neighbour_labels)
    counts = np.bincount((np.arange(n)[:, None] * n_labels + neighbour_labels).ravel(),
                         minlength=n * n_labels).reshape(n, n_labels)
    return counts.argmax(axis=1), counts.max(axis=1) / k >= conf


def knn_propagate(D, sub, k=K_NEIGHBOURS, conf=0.0, block=512):
    """Дораздача: k ближайших ЯДЕР голосуют за метку объекта; список голосующих заморожен (только ядра).
    Считается блоками строк; результат тот же, что у поштучного цикла с ``np.argsort``."""
    sub = sub.copy()
    core = np.where(sub != -1)[0]
    if len(core) == 0:
        return sub
    labels, index = np.unique(sub[core], return_inverse=True)
    kk = min(k, len(core))
    todo = np.where(sub == -1)[0]
    for a in range(0, len(todo), block):
        rows = todo[a:a + block]
        nb = _nearest(D, rows, core, _core_block(D, rows, core), kk)
        winner, ok = _vote(index[nb], len(labels), kk, conf)
        sub[rows[ok]] = labels[winner[ok]]
    return sub


def _holdout_k(distances, sub0, rng, ks=(5, 10, 15, 25, 40), frac=0.2):
    """Выбор k: прячем 20% ядер и смотрим, при каком k дораздача точнее всего их восстанавливает.
    Ближайшие ядра ищутся один раз на максимальное k; ГСЧ расходуется так же, как раньше."""
    core = np.where(sub0 != -1)[0]
    if len(core) < 25:
        return K_NEIGHBOURS
    hidden = rng.choice(core, size=max(2, int(frac * len(core))), replace=False)
    sub = sub0.copy()
    sub[hidden] = -1
    if len(set(sub) - {-1}) < 2:
        return K_NEIGHBOURS
    visible = np.where(sub != -1)[0]
    labels, index = np.unique(sub[visible], return_inverse=True)
    block = _core_block(distances, hidden, visible)
    m = len(visible)
    widest = min(max(ks) + 1, m)
    part = np.argpartition(block, widest - 1, axis=1)[:, :widest] if widest < m else \
        np.tile(np.arange(m), (len(hidden), 1))
    order = np.argsort(np.take_along_axis(block, part, axis=1), axis=1, kind="stable")
    part = np.take_along_axis(part, order, axis=1)
    values = np.take_along_axis(block, part, axis=1)
    best_k, best_acc = K_NEIGHBOURS, -1.0
    for k in ks:
        kk = min(k, m)
        nb = part[:, :kk].copy()
        if kk < m:
            for i in np.flatnonzero(~(values[:, kk - 1] < values[:, kk])):
                nb[i] = np.argsort(distances[hidden[i], visible])[:k]
        winner, _ = _vote(index[nb], len(labels), kk, 0.0)
        acc = (labels[winner] == sub0[hidden]).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k
    return best_k


def _plateau_index(stability):
    """Середина самого длинного участка сетки, где соседние разбиения согласны (ARI ≥ 0.8)."""
    best_len = best_start = cur = 0
    for j, s in enumerate(stability):
        cur = cur + 1 if s >= 0.8 else 0
        if cur > best_len:
            best_len, best_start = cur, j - cur + 1
    if best_len:
        return best_start + best_len // 2, best_len
    return (int(np.argmax(stability)) if stability else 0), 0


def engine_auto(group, distances, rng):
    """Stage 2 в одной группе: ядра подгрупп (sub0), принято ли разбиение (reliable) и k для дораздачи."""
    n = len(group)
    ms, grid = _ms_for(n), _mcs_grid(n)
    partitions = [hdbscan_precomputed(distances, m, ms, "leaf") for m in grid]
    stability = [_pair_ari(partitions[j], partitions[j + 1]) for j in range(len(partitions) - 1)]
    idx, plateau = _plateau_index(stability)
    mcs, sub0 = int(grid[idx]), partitions[idx]
    core_fraction = (sub0 != -1).mean()
    n_clusters = len(set(sub0) - {-1})
    reliable = n_clusters >= 2 and core_fraction > _null_max_core_frac(distances, mcs, ms, "leaf", rng)
    k = _holdout_k(distances, sub0, rng) if reliable else K_NEIGHBOURS
    return dict(sub0=sub0, reliable=reliable, core_frac=core_fraction, ncores=n_clusters,
                k=k, note="mcs=%d,pl=%d" % (mcs, plateau))


class CoreDistances:
    """Матрица «все члены группы × ядра подвыборки» с интерфейсом D[i, core], который ждёт knn_propagate."""

    def __init__(self, rect, core):
        self.rect, self.core = rect, core

    def __getitem__(self, key):
        i, core = key
        if not np.array_equal(core, self.core):
            raise IndexError("ожидались ровно ядра подвыборки")
        return self.rect[i]


def giant_group_stage2(x, group, stage2, rng, max_group):
    """Группа больше ``max_group``: stage 2 на случайной подвыборке, остальные члены группы получают метки
    дораздачей к ядрам подвыборки (с тем же расстоянием stage 2)."""
    pick = np.sort(rng.choice(len(group), max_group, replace=False))
    sub = group[pick]
    if stage2.has_auto_tune():
        state = rng.bit_generator.state
        _, p = _select_group_lag(sub, stage2.matrices_by_lag(x, sub), rng_state=state)
        best_lag = p["lag"]
    else:
        p = engine_auto(sub, stage2.matrix(x, sub), rng)
        best_lag = None
    sub0 = np.full(len(group), -1, dtype=np.int64)
    if not p["reliable"]:
        return dict(p, sub0=None, D=None, note=p["note"] + ",giant")
    core_local = np.flatnonzero(p["sub0"] != -1)
    sub0[pick[core_local]] = p["sub0"][core_local]
    core = np.flatnonzero(sub0 != -1)
    rect = stage2.rect(x, group, group[core], lag=best_lag)
    return dict(p, sub0=sub0, D=CoreDistances(rect, core), note=p["note"] + ",giant")


def _select_group_lag(group, by_lag, group_index=0, *, rng_state=None):
    """Выбрать допуск сдвига L внутри группы без меток по максимуму silhouette_core * core_frac * log2(K)."""
    best = None
    for L, D in by_lag.items():
        rng = np.random.default_rng(100000 + group_index)
        if rng_state is not None:
            rng.bit_generator.state = rng_state
        info = engine_auto(group, D, rng)
        sub0 = info["sub0"]
        core_mask = sub0 >= 0
        n_cl = len(set(sub0[core_mask]))
        if info["reliable"] and n_cl >= 2 and core_mask.sum() > n_cl:
            sil = float(silhouette_score(D[np.ix_(core_mask, core_mask)], sub0[core_mask], metric="precomputed"))
            crit = sil * float(info["core_frac"]) * float(np.log2(max(2, n_cl)))
        else:
            crit = -1.0
        if best is None or crit > best[0]:
            best = (crit, L, D, info)
    _, best_L, best_D, best_info = best
    best_info["lag"] = int(best_L)
    best_info["note"] = f"{best_info['note']},lag={best_L}"
    return best_D, best_info


def stage2_group(x, group, group_index, stage2, max_group):
    """Stage 2 одной группы. Seed — по номеру группы, поэтому результат не зависит от остальных групп."""
    rng = np.random.default_rng(100000 + group_index)
    if len(group) > max_group:
        p = giant_group_stage2(x, group, stage2, rng, max_group)
        D = p.pop("D")
    elif len(group) >= 12:
        if stage2.has_auto_tune():
            D, p = _select_group_lag(group, stage2.matrices_by_lag(x, group), group_index)
        else:
            D = stage2.matrix(x, group)
            p = engine_auto(group, D, rng)
    else:                                       # слишком маленькая группа: остаётся одним кластером
        D, p = None, dict(sub0=None, reliable=False, core_frac=0.0, ncores=0, k=K_NEIGHBOURS, note="tiny")
    p["g"], p["D"] = group, D
    return p


def prepare_groups(x, coarse, stage2, max_group):
    """Stage 2 на всех группах stage 1; ``stage2`` — ``Stage2`` (расстояние по каналам)."""
    return [stage2_group(x, group, i, stage2, max_group) for i, group in enumerate(stage1_groups(coarse))]


def assemble_groups(prepared, n_total, conf):
    """Итоговые метки: принятое разбиение группы → свои классы (с дораздачей), непринятое → вся группа один
    класс. Объекты, которые stage 1 отправил в шум, остаются −1."""
    final = np.full(n_total, -1)
    nid = 0
    for p in prepared:
        g = p["g"]
        sub = (np.zeros(len(g), int) if not p["reliable"]
               else knn_propagate(p["D"], p["sub0"], k=p["k"], conf=conf))
        for sv in sorted(set(sub) - {-1}):
            final[g[sub == sv]] = nid
            nid += 1
    return final
