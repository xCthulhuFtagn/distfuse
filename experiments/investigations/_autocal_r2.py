"""Помощники ноутбука ``stage1_autocalibration_r2.ipynb`` (раунд 2) поверх ``_autocal.py`` раунда 1.

Раунд 1 не меняется: здесь только новые сетки (A5, A5m), запуск кандидатов пачками и правило отбора раунда 2. Кэш —
тот же (``AUTOCAL_CACHE``); новые наборы holdout раунда 2 лежат в своей папке ``holdout2``.

Метки ``y`` читаются только в ``_autocal.score`` (оценка) и в ``_autocal.labels_true`` (описание стенда и отбор
чувствительных наборов). Функции выбора порогов (``A.cand_plateau``, ``A.cand_internal``) меток не получают.
"""
import numpy as np
import pandas as pd
from distfuse.cluster._stage2 import _mcs_grid

import _autocal as A

# --- Протокол раунда 2: всё, что влияет на результат ---------------------------------------------------------------
A5_K_SMALL, A5_K_BIG, A5_BIG_N = 7, 9, 3000      # число точек сетки mcs у A5 / A5m: 7 при N ≤ 3000, иначе 9
SENSITIVE_RANGE = 0.05                           # чувствительный набор: max − min метрики по опорной сетке ≥ 0.05
DISQ_WORST = 0.30                                # дисквалификация: хуже медианы сетки > 0.30 хоть на одном наборе
DISQ_BAD, DISQ_BAD_FRAC = 0.05, 0.10             # … или хуже > 0.05 более чем на 10% наборов
TIE_EPS = 0.005                                  # в пределах 0.005 от лучшего — решает время
CANDIDATES = ["A", "A5", "A5m", "C1", "C2"]


def n_of(spec):
    return A.meta(spec)["n"]


def grid_A5(n):
    """Сетка mcs A5 / A5m: от 5 до max(6, N/3), 7 точек при N ≤ 3000, иначе 9 (геометрическая, целые, без повторов)."""
    return np.unique(np.geomspace(5, max(6, n // 3), A5_K_SMALL if n <= A5_BIG_N else A5_K_BIG).astype(int))


def ms_single(n):
    """A, A5: ms = max(3, round(log2 N))."""
    return [A.ms_log2(n)]


def ms_multi(n):
    """A5m: ms ∈ {1, 3, max(3, round(log2 N))}."""
    return sorted({1, 3, A.ms_log2(n)})


PLATEAU_RULES = {                                  # имя → (сетка mcs, варианты ms)
    "A": (_mcs_grid, ms_single),
    "A5": (grid_A5, ms_single),
    "A5m": (grid_A5, ms_multi),
}


def run_plateau(specs, name, n_small, n_big):
    """A / A5 / A5m на наборах: HDBSCAN stage 1 во всех точках сеток (кэш), выбор + null, итоговый fit."""
    grid_fn, ms_fn = PLATEAU_RULES[name]
    jobs = sorted({(s, int(g), int(ms)) for s in specs for ms in ms_fn(n_of(s)) for g in grid_fn(n_of(s))},
                  key=lambda j: (j[0].split, j[0].key, j[1], j[2]))
    A.run_jobs([(A.stage1_only, j) for j in jobs], n_small, n_big)
    res = A.run_jobs([(A.cand_plateau, (s, ms_fn(n_of(s)), grid_fn)) for s in specs], n_small, n_big)
    A.run_jobs([(A.fit_point, (s, *r["point"])) for s, r in zip(specs, res)], n_small, n_big)
    return {(s.split, s.key): r for s, r in zip(specs, res)}


def run_grid(specs, n_small, n_big):
    A.run_jobs([(A.fit_point, (s, *pt)) for s in specs for pt in A.GRID], n_small, n_big)


def run_internal(specs, n_small, n_big, names=("C1", "C2")):
    """C1 (DBCV) и C2 (силуэт × покрытие) по меткам stage 1 точек опорной сетки (сетка должна быть посчитана)."""
    A.run_jobs([(A.dimension, (s,)) for s in specs], n_small, n_big)
    A.run_jobs([(A.internal_scores, (s, *pt, A.dimension(s)["dim"])) for s in specs for pt in A.GRID],
               n_small, n_big)
    which = {"C1": "dbcv", "C2": "sil_cov"}
    return {name: {(s.split, s.key): A.cand_internal(s, which[name]) for s in specs} for name in names}


def run_candidate(specs, name, n_small, n_big):
    if name in PLATEAU_RULES:
        return run_plateau(specs, name, n_small, n_big)
    return run_internal(specs, n_small, n_big, names=(name,))[name]


# --- Таблицы ----------------------------------------------------------------------------------------------------------
def uid(spec):
    """Уникальное имя набора на стенде раунда 2 (ключ раунда 1 + папка: dev / holdout / holdout2)."""
    return f"{spec.split}/{spec.key}"


def grid_table(specs):
    """Набор × точка сетки → метрика."""
    return pd.DataFrame({uid(s): {f"{m}/{k}": v for (m, k), v in A.grid_scores(s).items()} for s in specs}).T


def grid_summary(specs, table):
    rows = []
    for s in specs:
        r = table.loc[uid(s)]
        rows.append(dict(uid=uid(s), тест=s.test, семейство=s.family, seed=s.seed, режим=s.mode, N=n_of(s),
                         умолчание=r["30/10"], медиана=r.median(), оракул=r.max(), минимум=r.min(),
                         размах=r.max() - r.min(), точка_оракула=r.idxmax()))
    out = pd.DataFrame(rows).set_index("uid")
    out["чувствительный"] = out["размах"] >= SENSITIVE_RANGE     # отбор стенда по меткам, не правило
    return out


def results(specs, cands, summary):
    """cands: {имя: {(split, key): результат кандидата}}. Метрика выбранной точки (здесь читаются метки) и время."""
    rows = []
    for s in specs:
        base = summary.loc[uid(s)]
        for name, per in cands.items():
            r = per[(s.split, s.key)]
            value, t_final = A.evaluate_choice(s, r["point"])
            seconds = r["select_seconds"] + (t_final if name in PLATEAU_RULES else 0.0)
            rows.append(dict(кандидат=name, uid=uid(s), тест=s.test, семейство=s.family, seed=s.seed, режим=s.mode,
                             N=base.N, чувствительный=bool(base.чувствительный),
                             точка=f"{r['point'][0]}/{r['point'][1]}", метрика=value,
                             Δ_медиана=value - base.медиана, Δ_умолчание=value - base.умолчание,
                             Δ_оракул=value - base.оракул, секунд=seconds))
    return pd.DataFrame(rows)


# --- Правило отбора раунда 2 ------------------------------------------------------------------------------------------
def selection_table(res, order=None):
    """По каждому кандидату: худший Δ, доля наборов хуже на > 0.05, дисквалификация (п. 1), основной критерий —
    медиана Δ к медиане сетки по чувствительным наборам (п. 2), время (сумма секунд одного процесса)."""
    rows = {}
    for name, d in res.groupby("кандидат"):
        dm = d.Δ_медиана
        worst, bad = dm.min(), (dm < -DISQ_BAD).mean()
        rows[name] = {
            "медиана Δ, чувствительные": d.loc[d.чувствительный, "Δ_медиана"].median(),
            "среднее Δ, чувствительные": d.loc[d.чувствительный, "Δ_медиана"].mean(),
            "медиана Δ, все": dm.median(),
            "худший Δ": worst,
            "доля хуже на >0.05": bad,
            "дисквалифицирован": bool(worst < -DISQ_WORST or bad > DISQ_BAD_FRAC),
            "медиана Δ к 30/10": d.Δ_умолчание.median(),
            "медиана Δ к оракулу": d.Δ_оракул.median(),
            "время, s (сумма)": d.секунд.sum(),
        }
    t = pd.DataFrame(rows).T
    t = t.reindex(order or CANDIDATES)
    for c in t.columns:
        if c != "дисквалифицирован":
            t[c] = t[c].astype(float)
    t["дисквалифицирован"] = t["дисквалифицирован"].astype(bool)
    return t


def select(table):
    """П. 2: среди недисквалифицированных — максимум медианы Δ по чувствительным наборам; в пределах 0.005 от
    лучшего — самый дешёвый. П. 3: никто не остался — победителя нет, возвращается лучший по п. 2 (флаг False)."""
    crit = "медиана Δ, чувствительные"
    ok = table[~table["дисквалифицирован"]]
    if len(ok):
        best = ok[crit].max()
        near = ok[ok[crit] >= best - TIE_EPS]
        return near["время, s (сумма)"].idxmin(), True
    return table[crit].idxmax(), False
