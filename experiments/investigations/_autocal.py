"""Помощники ноутбука ``stage1_autocalibration.ipynb``: наборы, кэш матриц и меток, опорная сетка порогов stage 1 и
кандидаты автокалибровки (A, A2, B, C1, C2).

Метки ``y`` здесь читаются только в ``score`` (оценка). Функции выбора порогов (``cand_*``) получают набор и его
матрицы, но не ``y``: это проверяется тем, что ``y`` хранится отдельным файлом, а ``load`` его не отдаёт.

Кэш — вне репозитория (``AUTOCAL_CACHE``, по умолчанию ``~/.cache/distfuse_autocal``): матрицы N×N, метки каждой
точки и время. Повторный прогон берёт готовое.
"""
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from distfuse import DistLagFuse
from distfuse.cluster._stage1 import dense_hdbscan
from distfuse.cluster._stage2 import _mcs_grid, _pair_ari, _plateau_index
from distfuse.datasets.synthetic import make_hist, make_scaling
from distfuse.distances import DistanceMatrices
from distfuse.distances._storage import Scratch
from distfuse.distances.matrices import PanelDistances
from distfuse.metrics import ari_all, ari_strict

CACHE = Path(os.environ.get("AUTOCAL_CACHE", Path.home() / ".cache" / "distfuse_autocal"))
TMP = CACHE / "tmp"

# --- Протокол: всё, что влияет на результат --------------------------------------------------------------------
DEFAULT = (30, 10)                                       # умолчание stage 1 (и правила фона)
GRID = [(mcs, ms) for mcs in (5, 10, 20, 30, 60) for ms in (1, 3, 5, 10) if ms <= mcs]   # опорная сетка, 19 точек
PLATEAU_AGREE = 0.8                                      # согласие соседних разбиений (как в stage 2)
B_RUNS, B_FRAC, B_STAB_MIN, B_K_SPREAD = 5, 0.9, 0.9, 1  # кандидат B
SMALL_N = 1300                                           # «малые N»: как в реальных данных (80–1300 объектов)


# --- Наборы ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Spec:
    split: str            # dev / holdout
    kind: str             # hist / scaling
    seed: int
    D: int = 1
    scenario: str = "shared"
    npc: int = 40         # объектов на класс (scaling)
    mode: str = "bg"      # bg — с фоном (ari_all, правило фона); nobg — фон удалён (assign, ari_strict)

    @property
    def family(self):
        if self.kind == "hist":
            return "HIST"
        if self.scenario == "distractor":
            return "distractor"
        if self.npc in (5, 10):
            return "малые N"
        if self.npc != 40:
            return "N-sweep"
        return "shared D"

    @property
    def test(self):
        """Имя теста без seed (для сводок)."""
        if self.kind == "hist":
            return f"HIST-{self.D}D"
        if self.scenario == "distractor":
            return f"distractor D={self.D}"
        if self.npc != 40:
            return f"shared D=2 · {self.npc}/класс"
        return f"shared D={self.D}"

    @property
    def key(self):
        base = (f"hist{self.D}_s{self.seed}" if self.kind == "hist"
                else f"{self.scenario}{self.D}_n{self.npc}_s{self.seed}")
        return f"{base}_{self.mode}"

    @property
    def metric_name(self):
        return "ari_all" if self.mode == "bg" else "ari_strict"


def scaling_specs(split, seeds, modes=("bg", "nobg")):
    out = []
    for mode in modes:
        for seed in seeds:
            for D in (1, 2, 4, 8):
                out.append(Spec(split, "scaling", seed, D, "shared", 40, mode))
            out.append(Spec(split, "scaling", seed, 2, "distractor", 40, mode))
            for npc in (20, 80, 160, 5, 10):
                out.append(Spec(split, "scaling", seed, 2, "shared", npc, mode))
    return out


def hist_specs(split, seeds):
    return [Spec(split, "hist", seed, D) for D, seed in seeds.items()]


def make_data(spec):
    if spec.kind == "hist":
        x, y = make_hist(spec.D, spec.seed)
    else:
        x, y = make_scaling(spec.D, spec.scenario, spec.seed, n_per_class=spec.npc)
    if spec.mode == "nobg":
        keep = y >= 0
        x, y = x[keep], y[keep]
    return x, y


def model(spec, mcs, ms, scratch_dir=None):
    """DistLagFuse по умолчанию на готовых матрицах; пороги правила фона = пороги stage 1."""
    extra = dict(noise="assign", background_rule=None) if spec.mode == "nobg" else \
        dict(background_min_cluster_size=int(mcs), background_min_samples=int(ms))
    return DistLagFuse(distance="precomputed", min_cluster_size=int(mcs), min_samples=int(ms),
                       scratch_dir=scratch_dir, **extra)


def raw_model(spec, mcs, ms):
    """Тот же кластеризатор, но расстояние считается внутри fit (для проверки precomputed = fit)."""
    extra = dict(noise="assign", background_rule=None) if spec.mode == "nobg" else \
        dict(background_min_cluster_size=int(mcs), background_min_samples=int(ms))
    return DistLagFuse(min_cluster_size=int(mcs), min_samples=int(ms), **extra)


# --- Кэш матриц --------------------------------------------------------------------------------------------------
def _dir(spec, run=None):
    d = CACHE / spec.split / spec.key
    return d if run is None else d / f"sub{run}"


def prepare(spec):
    """Построить и сохранить ряды, метки и матрицы набора (один раз). Возвращает секунды на матрицы."""
    d = _dir(spec)
    done = d / "meta.json"
    if done.exists():
        return json.loads(done.read_text())["seconds"]
    d.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    x, y = make_data(spec)
    with threadpool_limits(1):
        started = time.perf_counter()
        pdist = DistanceMatrices(views=spec.mode == "bg", blas_threads=1, scratch_dir=TMP).fit_transform(x)
        seconds = time.perf_counter() - started
    np.save(d / "x.npy", x)
    np.save(d / "y.npy", y)
    np.save(d / "fused.npy", np.asarray(pdist.fused))
    views = {}
    if pdist.views is not None:
        for i, (name, m) in enumerate(pdist.views.items()):
            np.save(d / f"view{i}.npy", np.asarray(m))
            views[str(i)] = [str(name), [int(c) for c in pdist.view_channels[name]]]
    pdist.close()
    done.write_text(json.dumps(dict(seconds=seconds, n=len(y), views=views)))
    return seconds


def meta(spec):
    return json.loads((_dir(spec) / "meta.json").read_text())


def labels_true(spec):
    """Истинные метки — только для оценки."""
    return np.load(_dir(spec) / "y.npy")


def load(spec, run=None):
    """PanelDistances набора (или подвыборки ``run``) поверх файлов кэша. Истинных меток здесь нет."""
    d, m = _dir(spec, run), meta(spec)
    x = np.load(d / "x.npy", mmap_mode="r")
    fused = np.load(d / "fused.npy", mmap_mode="r")
    views = {name: np.load(d / f"view{i}.npy", mmap_mode="r") for i, (name, _) in m["views"].items()} or None
    channels = {name: ch for _, (name, ch) in m["views"].items()} or {"0": list(range(x.shape[2]))}
    return PanelDistances(np.ascontiguousarray(x), fused, views, view_channels=channels)


def subsample_rows(spec, run):
    n = meta(spec)["n"]
    rng = np.random.default_rng(1000 + run)                  # одни и те же подвыборки для всех точек сетки
    return np.sort(rng.choice(n, int(B_FRAC * n), replace=False))


def prepare_sub(spec, run):
    """Подвыборка 90% строк: срез готовых матриц (ECDF-ранги — от полного набора)."""
    d = _dir(spec, run)
    if (d / "done").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    rows = subsample_rows(spec, run)
    base = _dir(spec)
    np.save(d / "x.npy", np.load(base / "x.npy", mmap_mode="r")[rows])
    names = ["fused.npy"] + [f"view{i}.npy" for i in meta(spec)["views"]]
    for name in names:
        src = np.load(base / name, mmap_mode="r")
        out = np.lib.format.open_memmap(d / name, mode="w+", dtype=src.dtype, shape=(len(rows), len(rows)))
        for a in range(0, len(rows), 512):
            out[a:a + 512] = src[rows[a:a + 512]][:, rows]
        out.flush()
        del out
    (d / "done").write_text("ok")


# --- Точка: полный fit на готовых матрицах -----------------------------------------------------------------------
def fit_point(spec, mcs, ms, run=None):
    """Метки DistLagFuse при порогах (mcs, ms); кэшируются. Возвращает dict(labels, stage1, seconds)."""
    d = _dir(spec, run) / "points"
    path = d / f"{int(mcs)}_{int(ms)}.npz"
    if path.exists():
        z = np.load(path)
        return dict(labels=z["labels"], stage1=z["stage1"], seconds=float(z["seconds"]))
    d.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        pdist = load(spec, run)
        started = time.perf_counter()
        est = model(spec, mcs, ms, scratch_dir=TMP).fit(pdist)
        seconds = time.perf_counter() - started
    np.savez(path, labels=est.labels_, stage1=est.stage1_labels_, seconds=seconds)
    return dict(labels=est.labels_, stage1=est.stage1_labels_, seconds=seconds)


def score(spec, labels):
    """Метрика набора: ari_all с фоном, ari_strict без фона. Единственное место, где читаются истинные метки."""
    y = labels_true(spec)
    return float(ari_all(y, labels) if spec.mode == "bg" else ari_strict(y, labels))


def run_parallel(jobs, n_jobs):
    """jobs: список (функция, аргументы). Порядок результатов — порядок jobs."""
    return Parallel(n_jobs=n_jobs, backend="loky")(delayed(f)(*a) for f, a in jobs)


# --- Stage 1 отдельно (кандидаты A, A2) ---------------------------------------------------------------------------
def stage1_only(spec, mcs, ms, matrix=None, tag=""):
    """Метки HDBSCAN stage 1 (eom) на общей матрице; кэшируются (кроме перемешанных матриц)."""
    path = _dir(spec) / "stage1" / f"{int(mcs)}_{int(ms)}{tag}.npy"
    if matrix is None and path.exists():
        return np.load(path)
    TMP.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1), Scratch(TMP, 0, copies=0) as scratch:
        started = time.perf_counter()
        d = matrix if matrix is not None else np.load(_dir(spec) / "fused.npy", mmap_mode="r")
        labels = dense_hdbscan(d, int(mcs), int(ms), scratch, "eom")
        seconds = time.perf_counter() - started
    if matrix is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, labels)
        path.with_suffix(".json").write_text(json.dumps(dict(seconds=seconds)))
    return labels


def stage1_seconds(spec, mcs, ms):
    return json.loads((_dir(spec) / "stage1" / f"{int(mcs)}_{int(ms)}.json").read_text())["seconds"]


def null_core_frac(spec, mcs, ms, seed=0):
    """Permutation-null как ``_null_max_core_frac`` stage 2, но HDBSCAN stage 1 (eom): максимальная доля ядер
    в перемешанной матрице (B = 5 при N > 3000, иначе 9), учитываются разбиения с ≥ 2 кластерами."""
    path = _dir(spec) / "stage1" / f"null_{int(mcs)}_{int(ms)}.json"
    if path.exists():
        return json.loads(path.read_text())["best"]
    started = time.perf_counter()
    fused = np.load(_dir(spec) / "fused.npy", mmap_mode="r")
    n = fused.shape[0]
    B = 5 if n > 3000 else 9
    rng = np.random.default_rng(seed)
    starts = np.r_[0, np.cumsum(np.arange(n - 1, 0, -1))]          # начало строки i в верхнем треугольнике
    vals = np.concatenate([np.asarray(fused[i, i + 1:], dtype=np.float64) for i in range(n - 1)])
    best = 0.0
    for _ in range(B):
        rng.shuffle(vals)
        dn = np.zeros((n, n))
        for i in range(n - 1):
            dn[i, i + 1:] = vals[starts[i]:starts[i + 1]]
        for a in range(0, n, 512):                                     # dn += dn.T блоками
            dn[a:a + 512, :a + 512] = np.maximum(dn[a:a + 512, :a + 512], dn[:a + 512, a:a + 512].T)
        sub = stage1_only(spec, mcs, ms, matrix=dn)
        if len(set(sub) - {-1}) >= 2:
            best = max(best, float((sub != -1).mean()))
        del dn
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(best=best, seconds=time.perf_counter() - started)))
    return best


def null_seconds(spec, mcs, ms):
    return json.loads((_dir(spec) / "stage1" / f"null_{int(mcs)}_{int(ms)}.json").read_text())["seconds"]


def ms_log2(n):
    return max(3, int(round(np.log2(n))))


def grid_lo5(n):
    """Добавлено после dev (в отбор не входит): сетка mcs как ``_mcs_grid``, но нижняя граница всегда 5, а не N/100."""
    return np.unique(np.geomspace(5, max(6, n // 3), 5 if n > 3000 else 7).astype(int))


def plateau_choice(spec, ms, n_jobs=1, grid_fn=_mcs_grid):
    """Сетка mcs stage 2 (_mcs_grid) при фиксированном ms: разбиения stage 1, согласие соседей, середина
    самого длинного плато. Возвращает dict(mcs, plateau, stability, grid, partitions)."""
    n = meta(spec)["n"]
    grid = [int(g) for g in grid_fn(n)]
    parts = run_parallel([(stage1_only, (spec, g, ms)) for g in grid], n_jobs)
    stability = [_pair_ari(parts[j], parts[j + 1]) for j in range(len(parts) - 1)]
    idx, plateau = _plateau_index(stability)
    return dict(mcs=grid[idx], ms=ms, plateau=plateau, stability=stability, grid=grid, partition=parts[idx],
                mean_stab=float(np.mean(stability)) if stability else 0.0)


# --- Внутренние критерии (C1, C2) ----------------------------------------------------------------------------------
def twonn_dimension(d):
    """Внутренняя размерность по двум ближайшим соседям (TwoNN, Facco et al. 2017, MLE): d = N / Σ log(r2/r1).
    Нулевые расстояния (дубликаты) пропускаются."""
    d = np.asarray(d, dtype=np.float64)
    logs = []
    for a in range(0, len(d), 512):
        block = d[a:a + 512].copy()
        block[np.arange(len(block)), np.arange(a, a + len(block))] = np.inf
        block[block <= 0] = np.inf
        two = np.partition(block, 1, axis=1)[:, :2]
        ok = np.isfinite(two).all(axis=1) & (two[:, 0] > 0)
        logs.append(np.log(two[ok, 1] / two[ok, 0]))
    logs = np.concatenate(logs)
    return float(len(logs) / max(logs.sum(), 1e-12))


def dbcv(d, labels, dim):
    """DBCV (Moulavi et al. 2014) на матрице расстояний. Шум (метка < 0) в вычислениях не участвует, но входит в
    знаменатель весов |C|/N, как в статье. Возвращает (DBCV, {кластер: V_C}); меньше двух кластеров — (nan, {})."""
    labels = np.asarray(labels)
    ids = [c for c in np.unique(labels) if c >= 0]
    if len(ids) < 2:
        return np.nan, {}
    n_total = len(labels)
    members = {c: np.flatnonzero(labels == c) for c in ids}
    core, internal, dsc = {}, {}, {}
    for c, idx in members.items():
        dc = np.asarray(d[np.ix_(idx, idx)], dtype=np.float64)
        m = len(idx)
        # all-points core distance: (Σ_{j≠i} (1/d_ij)^dim / (m−1))^(−1/dim), в логарифмах (без переполнения)
        with np.errstate(divide="ignore"):
            logd = np.log(np.maximum(dc, 1e-12))
        np.fill_diagonal(logd, np.inf)
        a = -dim * logd                                         # log (1/d)^dim
        amax = np.max(np.where(np.isfinite(a), a, -np.inf), axis=1, keepdims=True)
        lse = amax[:, 0] + np.log(np.sum(np.exp(np.where(np.isfinite(a), a - amax, -np.inf)), axis=1))
        cd = np.exp(-(lse - np.log(m - 1)) / dim)
        core[c] = cd
        mr = np.maximum(dc, np.maximum(cd[:, None], cd[None, :]))
        np.fill_diagonal(mr, 0)
        mst = minimum_spanning_tree(mr + 1e-15 * (mr == 0) * (1 - np.eye(m))).tocoo()   # нули — тоже рёбра
        deg = np.bincount(np.r_[mst.row, mst.col], minlength=m)
        inner = deg > 1
        w = mst.data
        both = inner[mst.row] & inner[mst.col]
        dsc[c] = float(w[both].max()) if both.any() else float(w.max()) if len(w) else 0.0
        internal[c] = np.flatnonzero(inner) if inner.any() else np.arange(m)
    # DSPC: минимум mutual reachability между внутренними узлами двух кластеров
    nodes = np.concatenate([members[c][internal[c]] for c in ids])
    owner = np.concatenate([np.full(len(internal[c]), k) for k, c in enumerate(ids)])
    ncore = np.concatenate([core[c][internal[c]] for c in ids])
    starts = np.r_[0, np.cumsum([len(internal[c]) for c in ids])[:-1]]
    k = len(ids)
    dspc = np.full((k, k), np.inf)
    for a in range(0, len(nodes), 1024):
        rows = slice(a, a + 1024)
        block = np.asarray(d[np.ix_(nodes[rows], nodes)], dtype=np.float64)
        mr = np.maximum(block, np.maximum(ncore[rows][:, None], ncore[None, :]))
        per = np.minimum.reduceat(mr, starts, axis=1)          # (строки, кластеры)
        for o in np.unique(owner[rows]):
            sel = owner[rows] == o
            dspc[o] = np.minimum(dspc[o], per[sel].min(axis=0))
    np.fill_diagonal(dspc, np.inf)
    total, per_cluster = 0.0, {}
    for i, c in enumerate(ids):
        sep = dspc[i].min()
        v = (sep - dsc[c]) / max(sep, dsc[c]) if max(sep, dsc[c]) > 0 else 0.0
        per_cluster[c] = v
        total += len(members[c]) / n_total * v
    return float(total), per_cluster


def silhouette_coverage(d, labels):
    """Силуэт по объектам с кластером (precomputed), умноженный на их долю; < 2 кластеров — nan."""
    labels = np.asarray(labels)
    a = np.flatnonzero(labels >= 0)
    if len(np.unique(labels[a])) < 2:
        return np.nan
    s = silhouette_score(np.asarray(d[np.ix_(a, a)], dtype=np.float64), labels[a], metric="precomputed")
    return float(s * len(a) / len(labels))


def internal_scores(spec, mcs, ms, dim):
    """C1 (DBCV) и C2 (силуэт × покрытие) по меткам stage 1 точки сетки; кэшируются."""
    path = _dir(spec) / "internal" / f"{int(mcs)}_{int(ms)}.json"
    if path.exists():
        return json.loads(path.read_text())
    stage1 = fit_point(spec, mcs, ms)["stage1"]
    with threadpool_limits(1):
        fused = np.load(_dir(spec) / "fused.npy", mmap_mode="r")
        t0 = time.perf_counter()
        c1 = dbcv(fused, stage1, dim)[0]
        t1 = time.perf_counter()
        c2 = silhouette_coverage(fused, stage1)
        t2 = time.perf_counter()
    out = dict(dbcv=None if np.isnan(c1) else c1, sil_cov=None if np.isnan(c2) else c2,
               t_dbcv=t1 - t0, t_sil=t2 - t1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def dimension(spec):
    path = _dir(spec) / "twonn.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.perf_counter()
    dim = twonn_dimension(np.load(_dir(spec) / "fused.npy", mmap_mode="r"))
    out = dict(dim=dim, seconds=time.perf_counter() - t0)
    path.write_text(json.dumps(out))
    return out


# --- Устойчивость на подвыборках (B) --------------------------------------------------------------------------------
def stability_row(spec, mcs, ms):
    """Устойчивость точки: ari_all между прогонами на 90% строк (на общих объектах), разброс числа классов.
    Метки y не используются: ari_all здесь сравнивает два ответа модели между собой."""
    from itertools import combinations
    n = meta(spec)["n"]
    runs, ks, seconds = [], [], 0.0
    for r in range(B_RUNS):
        rows = subsample_rows(spec, r)
        p = fit_point(spec, mcs, ms, run=r)
        lab = np.full(n, -3)
        lab[rows] = p["labels"]
        runs.append(lab)
        ks.append(int(np.unique(p["labels"][p["labels"] >= 0]).size))
        seconds += p["seconds"]
    pairs = []
    for a, b in combinations(runs, 2):
        m = (a != -3) & (b != -3)
        pairs.append(ari_all(a[m], b[m]))
    return dict(stab=float(np.median(pairs)), stab_min=float(np.min(pairs)), k_min=min(ks), k_max=max(ks),
                seconds=seconds)


# --- Кандидаты: только выбор (mcs, ms), без меток ------------------------------------------------------------------
def cand_plateau(spec, ms_options, grid_fn=_mcs_grid):
    """A (ms_options = [log2 N]) и A2 (ms_options = {1, 3, log2 N}): середина самого длинного плато по сетке mcs
    stage 2; при нескольких ms — ms с самым длинным плато (ничья — больший ms). Затем permutation-null: если доля
    ядер выбранной точки не больше, чем в перемешанной матрице, или кластеров < 2 — «структуры нет» → 30/10.
    Нужны готовые stage1_only для всех точек (иначе считаются здесь)."""
    choices = [plateau_choice(spec, ms, grid_fn=grid_fn) for ms in ms_options]
    best = max(choices, key=lambda c: (c["plateau"], c["ms"]))
    part = best["partition"]
    k = len(set(part) - {-1})
    core = float((part != -1).mean())
    null = null_core_frac(spec, best["mcs"], best["ms"])
    reliable = k >= 2 and core > null
    seconds = sum(stage1_seconds(spec, g, c["ms"]) for c in choices for g in c["grid"]) + \
        null_seconds(spec, best["mcs"], best["ms"])
    point = (best["mcs"], best["ms"]) if reliable else DEFAULT
    return dict(point=point, reliable=reliable, plateau=best["plateau"], core=core, null=null, k_stage1=k,
                proposed=(best["mcs"], best["ms"]), select_seconds=seconds,
                curves={c["ms"]: (c["grid"], c["stability"]) for c in choices})


def cand_stability(spec):
    """B: по 5 прогонов на 90% строк в каждой точке опорной сетки; отбросить вырожденные (< 2 классов на полном
    наборе) и хрупкие (stab_min < 0.9 или число классов между прогонами гуляет больше чем на 1); среди
    оставшихся — максимум медианной устойчивости (ничья — больший ms, затем больший mcs). Никто не остался → 30/10."""
    rows, seconds = [], 0.0
    for mcs, ms in GRID:
        full = fit_point(spec, mcs, ms)
        k = int(np.unique(full["labels"][full["labels"] >= 0]).size)
        st = stability_row(spec, mcs, ms)
        seconds += full["seconds"] + st["seconds"]
        ok = k >= 2 and st["stab_min"] >= B_STAB_MIN and st["k_max"] - st["k_min"] <= B_K_SPREAD
        rows.append(dict(mcs=mcs, ms=ms, k=k, ok=ok, **{k_: v for k_, v in st.items() if k_ != "seconds"}))
    good = [r for r in rows if r["ok"]]
    if good:
        pick = max(good, key=lambda r: (r["stab"], r["ms"], r["mcs"]))
        point = (pick["mcs"], pick["ms"])
    else:
        point = DEFAULT
    return dict(point=point, n_ok=len(good), select_seconds=seconds, table=rows)


def cand_internal(spec, which):
    """C1 (which='dbcv') и C2 (which='sil_cov'): максимум внутреннего критерия по меткам stage 1 точек опорной
    сетки (ничья — больший ms, затем больший mcs). Критерий не определён ни в одной точке → 30/10."""
    dim = dimension(spec)
    rows, seconds = [], dim["seconds"] if which == "dbcv" else 0.0
    for mcs, ms in GRID:
        sc = internal_scores(spec, mcs, ms, dim["dim"])
        seconds += fit_point(spec, mcs, ms)["seconds"] + sc["t_dbcv" if which == "dbcv" else "t_sil"]
        rows.append(dict(mcs=mcs, ms=ms, value=sc[which]))
    valid = [r for r in rows if r["value"] is not None]
    if valid:
        pick = max(valid, key=lambda r: (r["value"], r["ms"], r["mcs"]))
        point = (pick["mcs"], pick["ms"])
    else:
        point = DEFAULT
    return dict(point=point, select_seconds=seconds, table=rows, dim=dim["dim"])


def evaluate_choice(spec, point):
    """Оценка выбранной точки (здесь читаются метки) и время итогового fit."""
    p = fit_point(spec, *point)
    return score(spec, p["labels"]), p["seconds"]


def grid_scores(spec):
    """Метрика в каждой точке опорной сетки: {(mcs, ms): значение}."""
    return {pt: score(spec, fit_point(spec, *pt)["labels"]) for pt in GRID}


BIG_N = 5000                    # наборы больше — меньше процессов одновременно (матрицы N×N и граф HDBSCAN в памяти)


def run_jobs(jobs, n_small, n_big):
    """jobs: [(функция, (spec, ...))]. Задания больших наборов идут в n_big процессов, остальные — в n_small.
    Возвращает результаты в порядке jobs."""
    big = [i for i, (_, a) in enumerate(jobs) if meta(a[0])["n"] > BIG_N]
    small = [i for i in range(len(jobs)) if i not in set(big)]
    out = [None] * len(jobs)
    for idx, n_jobs in ((big, n_big), (small, n_small)):
        if idx:
            for i, r in zip(idx, run_parallel([jobs[i] for i in idx], n_jobs)):
                out[i] = r
    return out
