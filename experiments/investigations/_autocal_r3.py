"""Раунд 3 автокалибровки DistFuse: PLSCAN (Persistent Multiscale Density-based Clustering, arXiv:2512.16558),
независимый выбор порогов по каналам в правиле фона, автовыбор допуска сдвига L в stage 2 без меток и проверка
на T/D-скейлинге и реальных датасетах.

Метки y читаются только в функциях оценки (score / evaluate). Все правила выбора порогов и сдвига работают
исключительно по матрицам расстояний и самим рядам.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fast_plscan import PLSCAN
from joblib import Parallel, delayed
from scipy.stats import binomtest, wilcoxon
from sklearn.cluster._hdbscan.hdbscan import _brute_mst, _process_mst, tree_to_labels
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from distfuse import DistLagFuse, FusedDistance, SpearmanDistance
from distfuse.cluster._background import assign_unlabelled, background_rule, labelled
from distfuse.cluster._stage2 import Stage2, engine_auto, knn_propagate, prepare_groups
from distfuse.datasets.synthetic import SHAPES, TYPE_NAMES, aggregate, make_scaling, noisy
from distfuse.distances import DistanceMatrices
from distfuse.metrics import ari_all, ari_strict

import _autocal as A
import _autocal_r2 as R

R3_CANDIDATES = ["A5m", "PL_ms3_dist", "PL_ms5_size", "PL_35log_dist"]


def build_mst_tree(d, ms):
    """Дерево single linkage по mutual reachability (как в distfuse._stage1) + рёбра MST для PLSCAN и core-дистанции."""
    n = len(d)
    graph = np.array(d, dtype=np.float64)
    if ms > 1:
        core = np.partition(graph, ms - 1, axis=1)[:, ms - 1].copy()
        np.maximum(graph, core[:, None], out=graph)
        np.maximum(graph, core[None, :], out=graph)
    else:
        core = np.partition(graph, 2, axis=1)[:, 2].copy()
    mst = _brute_mst(graph, min_samples=ms)
    tree = _process_mst(mst)
    edges = np.column_stack([tree["left_node"], tree["right_node"], tree["value"]]).astype(np.float64)
    return edges, tree, core


def plscan_on_tree(edges, tree, n, ms, pm="distance", method="eom"):
    """Выбор оптимального min_cluster_size по персистентности листьев PLSCAN на готовом MST."""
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
        opt_mcs, max_p = 30, 0.0
    if method == "leaf":
        labs = c.labels_.astype(np.int64)
    else:
        labs = tree_to_labels(tree, opt_mcs, "eom", False, 0.0, None)[0]
    return opt_mcs, max_p, labs, tr


def select_plscan_matrix(d, rule="ms3_dist", method="eom"):
    """Выбрать (opt_mcs, ms) и разбиение stage 1 на матрице d по правилу PLSCAN:
    - 'ms3_dist'   : фиксированный ms = 3, persistence_measure='distance' (1 дерево)
    - 'ms5_size'   : фиксированный ms = 5, persistence_measure='size' (1 дерево)
    - '35log_dist' : ms из {3, 5, round(log2 N)} по максимуму персистентности 'distance'
    """
    t0 = time.perf_counter()
    n = len(d)
    if rule == "ms3_dist":
        ms, pm = 3, "distance"
        edges, tree, core = build_mst_tree(d, ms)
        opt_mcs, max_p, labs, _ = plscan_on_tree(edges, tree, n, ms, pm, method)
    elif rule == "ms5_size":
        ms, pm = 5, "size"
        edges, tree, core = build_mst_tree(d, ms)
        opt_mcs, max_p, labs, _ = plscan_on_tree(edges, tree, n, ms, pm, method)
    elif rule == "35log_dist":
        pm = "distance"
        lg = max(3, int(round(np.log2(n))))
        pool = sorted({3, 5, lg})
        best = None
        for m in pool:
            edges, tree, core_m = build_mst_tree(d, m)
            omcs, mp, lb, _ = plscan_on_tree(edges, tree, n, m, pm, method)
            if best is None or (mp, m) > (best[1], best[0]):
                best = (m, mp, omcs, lb, core_m)
        ms, max_p, opt_mcs, labs, core = best
    else:
        raise ValueError(f"Неизвестное правило PLSCAN: {rule!r}")
    q95_q50 = float(np.quantile(core, 0.95) / max(np.quantile(core, 0.50), 1e-8))
    return dict(
        min_cluster_size=int(opt_mcs),
        min_samples=int(ms),
        persistence=float(max_p),
        persistence_measure=pm,
        labels=labs,
        q95_q50=q95_q50,
        seconds=time.perf_counter() - t0,
    )


def eval_spec_r3(s):
    """Оценка A5m и трёх правил PLSCAN (с независимым PLSCAN по каналам в правиле фона) на кэшированном наборе s."""
    cache_file = A._dir(s) / "plscan_r3_v1.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    with threadpool_limits(1):
        pdist = A.load(s)
        x, d = pdist.panel, np.asarray(pdist.fused)
        n = len(d)
        dim = x.shape[2]
        lg = A.ms_log2(n)
        ms_pool = sorted({3, 5, lg})

        t0 = time.perf_counter()
        trees_d = {ms: build_mst_tree(d, ms) for ms in ms_pool}
        t_tree = (time.perf_counter() - t0) / len(ms_pool)

        pl_d = {
            (3, "distance"): plscan_on_tree(*trees_d[3][:2], n, 3, "distance"),
            (5, "size"):     plscan_on_tree(*trees_d[5][:2], n, 5, "size"),
        }
        for ms in ms_pool:
            if (ms, "distance") not in pl_d:
                pl_d[(ms, "distance")] = plscan_on_tree(*trees_d[ms][:2], n, ms, "distance")

        best_ms_35 = max(ms_pool, key=lambda m: (pl_d[(m, "distance")][1], m))
        core3 = trees_d[3][2]
        qratio = float(np.quantile(core3, 0.95) / max(np.quantile(core3, 0.50), 1e-8))

        needed_bg = {(3, "distance"), (5, "size"), (best_ms_35, "distance")}
        view_unanimous = {}
        if s.mode == "bg":
            v_trees = {ms: [build_mst_tree(np.asarray(v), ms) for v in pdist.views.values()]
                       for ms in {m for m, _ in needed_bg}}
            for ms, pm in needed_bg:
                u = np.ones(n, dtype=bool)
                for vt in v_trees[ms]:
                    _, _, v_lab, _ = plscan_on_tree(*vt[:2], n, ms, pm)
                    u &= (v_lab == -1)
                view_unanimous[(ms, pm)] = u

        st2 = Stage2.from_distance(None, dim, None)
        s2_cache = {}

        def run_full(ms, pm, n_trees):
            t_s = time.perf_counter()
            opt_mcs, _, coarse, _ = pl_d[(ms, pm)]
            k = coarse.tobytes()
            if k not in s2_cache:
                prep = prepare_groups(x, coarse, st2, 8000)
                s2_cache[k] = labelled(prep, n, 0.8)
            lab, src = s2_cache[k][0].copy(), s2_cache[k][1].copy()
            if s.mode == "nobg":
                lab = assign_unlabelled(d, lab)
            else:
                lab, src = background_rule(lab, src, view_unanimous[(ms, pm)], "LR")
            dt = n_trees * t_tree + (time.perf_counter() - t_s)
            return dict(point=[int(opt_mcs), int(ms)], score=float(A.score(s, lab)), seconds=float(dt))

        a5m_res = A.cand_plateau(s, R.ms_multi(n), R.grid_A5)
        a5m_val, t_final = A.evaluate_choice(s, a5m_res["point"])

        out = dict(
            uid=R.uid(s),
            q95_q50=qratio,
            cands={
                "A5m": dict(point=[int(a5m_res["point"][0]), int(a5m_res["point"][1])],
                            score=float(a5m_val), seconds=float(a5m_res["select_seconds"] + t_final)),
                "PL_ms3_dist":   run_full(3, "distance", 1),
                "PL_ms5_size":   run_full(5, "size", 1),
                "PL_35log_dist": run_full(best_ms_35, "distance", len(ms_pool)),
            },
        )
        cache_file.write_text(json.dumps(out))
        return out


def evaluate_specs_r3(specs, n_small=8, n_big=2):
    """Запустить eval_spec_r3 на списке specs (с кэшированием) и вернуть (DataFrame результатов, сводная таблица)."""
    tbl = R.grid_table(specs)
    summ = R.grid_summary(specs, tbl)
    small = [s for s in specs if A.meta(s)["n"] <= 4800]
    big = [s for s in specs if A.meta(s)["n"] > 4800]
    r_small = Parallel(n_jobs=n_small, backend="loky")(delayed(eval_spec_r3)(s) for s in small)
    r_big = Parallel(n_jobs=n_big, backend="loky")(delayed(eval_spec_r3)(s) for s in big)
    by_uid = {r["uid"]: r for r in (r_small + r_big)}

    rows = []
    for s in specs:
        u = R.uid(s)
        base = summ.loc[u]
        info = by_uid[u]
        for cname in R3_CANDIDATES:
            c = info["cands"][cname]
            val = c["score"]
            rows.append(dict(
                кандидат=cname, uid=u, тест=s.test, семейство=s.family, seed=s.seed, режим=s.mode,
                N=base.N, чувствительный=bool(base.чувствительный), q95_q50=info["q95_q50"],
                точка=f"{c['point'][0]}/{c['point'][1]}", метрика=val,
                Δ_медиана=val - base.медиана, Δ_умолчание=val - base.умолчание,
                Δ_оракул=val - base.оракул, секунд=c["seconds"],
            ))
    res_df = pd.DataFrame(rows)
    sel_tbl = R.selection_table(res_df, order=R3_CANDIDATES)
    # Добавим p-value знакового теста и критерия Уилкоксона на чувствительных наборах
    p_signs, p_wilcs, wins = [], [], []
    for cname in R3_CANDIDATES:
        d_sens = res_df[(res_df["кандидат"] == cname) & res_df["чувствительный"]]["Δ_медиана"].values
        sr = significance_row(d_sens)
        wins.append(f"+{sr['pos']} / 0:{sr['zero']} / -{sr['neg']}")
        p_signs.append(sr["p_sign"])
        p_wilcs.append(sr["p_wilcoxon"])
    sel_tbl["+/0/- (чувств.)"] = wins
    sel_tbl["sign test p"] = p_signs
    sel_tbl["wilcoxon p"] = p_wilcs
    return res_df, sel_tbl, summ


def select_stage2_lag_auto(x_group, candidate_lags=(0, 3, 10, 25), denoise_window=7):
    """Выбор допуска сдвига L в stage 2 внутри грубой группы без меток:
    максимизируется silhouette_core * core_frac * log2(K) по сетке L (масштабируется пропорционально T / 500).
    """
    n, length, dim = x_group.shape
    grp = np.arange(n)
    scaled_lags = sorted({0 if l == 0 else max(1, int(round(l * length / 500))) for l in candidate_lags})
    best = None
    table = []
    for L in scaled_lags:
        sp = SpearmanDistance(lag=L if L > 0 else None, denoise_window=denoise_window, preprocess=None)
        D = np.mean([sp.pairwise(x_group[:, :, c]) for c in range(dim)], axis=0)
        np.fill_diagonal(D, 0.0)
        rng = np.random.default_rng(100000)
        info = engine_auto(grp, D, rng)
        sub0 = info["sub0"]
        core_mask = sub0 >= 0
        n_cl = len(set(sub0[core_mask]))
        if info["reliable"] and n_cl >= 2 and core_mask.sum() > n_cl:
            sil = float(silhouette_score(D[np.ix_(core_mask, core_mask)], sub0[core_mask], metric="precomputed"))
            crit = sil * float(info["core_frac"]) * float(np.log2(max(2, n_cl)))
        else:
            sil, crit = 0.0, -1.0
        table.append(dict(lag=L, reliable=bool(info["reliable"]), n_clusters=n_cl,
                          core_frac=float(info["core_frac"]), sil_core=sil, criterion=crit))
        if best is None or crit > best[0]:
            best = (crit, L, info, D)
    _, best_L, best_info, best_D = best
    return dict(lag=best_L, info=best_info, D=best_D, table=table)


def significance_row(deltas):
    """Знаковый тест и критерий Уилкоксона для вектора Δ на чувствительных наборах."""
    d = np.asarray(deltas, dtype=float)
    pos = int((d > 1e-6).sum())
    neg = int((d < -1e-6).sum())
    zero = len(d) - pos - neg
    p_sign = float(binomtest(pos, pos + neg, 0.5, alternative="greater").pvalue) if (pos + neg) > 0 else 1.0
    nz = d[np.abs(d) > 1e-6]
    p_wilc = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) > 5 else 1.0
    return dict(pos=pos, zero=zero, neg=neg, median=float(np.median(d)), mean=float(np.mean(d)),
                p_sign=p_sign, p_wilcoxon=p_wilc)
