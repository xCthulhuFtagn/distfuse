"""Общий код ноутбуков experiments/benchmarks: прогон трёх моделей distfuse, базовые линии, таблицы и графики.

Модели и метрики — из пакета ``distfuse`` (корень репозитория, ``pip install -e .``). Здесь только то, что нужно
для сравнения на реальных данных:
    * ``run_models``      — DistLagFuse, DistLagFuse со сдвигом в stage 1 («Shift1»), DistLabelLagFuse с общими
                            параметрами;
    * ``kshape``          — k-Shape (tslearn): лучшая «классика» в обзорах кластеризации рядов, ему дают истинное k;
    * ``kmeans_znorm``    — k-means на z-нормированных рядах с истинным k: базовая линия опубликованных таблиц;
    * ``hdbscan_znorm``   — HDBSCAN на z-нормированных рядах: плотностная базовая линия без наших шагов;
    * ``score_table``     — метрики всех методов на одних метках;
    * ``read_ts``         — чтение файлов .ts архива UCR/UEA.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import HDBSCAN

from distfuse import DistLabelLagFuse, DistLagFuse, PanelDistances, evaluate
from distfuse.distances import FusedDistance, OrdinalDistance, ScatteringDistance, SpearmanDistance

warnings.filterwarnings("ignore", message="Signal support is too small")
warnings.filterwarnings("ignore", message="h5py not installed")
warnings.filterwarnings("ignore", message=".*default value of `copy`.*")
DATA = Path(__file__).parent / "data"

BLUE, ORANGE, AQUA, YELLOW, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7b4bc4", "#d23c3c"
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e3e2dd"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "figure.dpi": 110,
})

MODELS = ("DistLagFuse", "DistLagFuseShift1", "DistLabelLagFuse")


def shift1_distance():
    """Общая матрица варианта «DistLagFuse+O+сдвиг1»: Spearman с допуском сдвига уже в stage 1."""
    return FusedDistance([("sp", SpearmanDistance(lag="auto")), ("sc", ScatteringDistance()), ("ord", OrdinalDistance())])


def make_model(name, precomputed=False, **params):
    """Модель по имени из ноутбуков. «DistLagFuseShift1» — DistLagFuse со сдвигом в stage 1; правило фона у него, как
    в ноутбуках, голосует по матрицам каналов без сдвига. На готовых матрицах (``precomputed``) расстояния берутся из
    них, параметры расстояний не передаются."""
    if name == "DistLabelLagFuse":
        params.pop("background_rule", None)
        params.pop("background_min_cluster_size", None)
        params.pop("background_min_samples", None)
        return DistLabelLagFuse(**({"distance": "precomputed"} if precomputed else {}), **params)
    if precomputed:
        return DistLagFuse(distance="precomputed", **params)
    if name == "DistLagFuseShift1":
        params.setdefault("distance", shift1_distance())
        if params.get("background_rule", "LR"):
            params.setdefault("background_distance", FusedDistance())
    return DistLagFuse(**params)


def run_models(x, min_cluster_size=30, min_samples=10, models=MODELS, **params):
    """Модели на одной панели (или на готовых матрицах ``PanelDistances``). ``min_cluster_size`` / ``min_samples``
    задают HDBSCAN stage 1 и в общей матрице, и в матрицах каналов для правила фона. С ``noise="assign"`` правило фона
    выключается само (``background_rule=None``). Возвращает {имя: обученная модель}.

    На готовых матрицах «DistLagFuse» и «DistLagFuseShift1» — одна и та же модель: сдвиг задаётся при построении
    матриц (``DistanceMatrices(shift1_distance(), background_distance=FusedDistance(), views=True)``), поэтому
    передавайте ``models=`` под те матрицы, что построены."""
    out = {}
    precomputed = isinstance(x, PanelDistances)
    for name in models:
        kwargs = dict(min_cluster_size=min_cluster_size, min_samples=min_samples, **params)
        kwargs.setdefault("background_min_cluster_size", min_cluster_size)
        kwargs.setdefault("background_min_samples", min_samples)
        if params.get("noise") == "assign":
            kwargs.setdefault("background_rule", None)
        out[name] = make_model(name, precomputed, **kwargs).fit(x)
    return out


def _znorm(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return (x - mu) / np.where(sd > 0, sd, 1.0)


def kshape(x, k, seed=0):
    """k-Shape на z-нормированных рядах (многоканальный — все каналы сразу). Возвращает метки и время."""
    from tslearn.clustering import KShape
    started = time.perf_counter()
    labels = KShape(n_clusters=k, n_init=1, random_state=seed).fit_predict(_znorm(np.asarray(x, dtype=np.float64)))
    return np.asarray(labels, dtype=np.int64), time.perf_counter() - started


def kmeans_znorm(x, k, seed=0, n_init=10):
    """k-means на z-нормированных рядах (евклидово расстояние) с истинным k — стандартная базовая линия
    опубликованных сравнений («Euclid», «k-AVG»). Возвращает метки и время."""
    from sklearn.cluster import KMeans
    started = time.perf_counter()
    z = _znorm(np.asarray(x, dtype=np.float64)).reshape(len(x), -1)
    labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(z)
    return np.asarray(labels, dtype=np.int64), time.perf_counter() - started


def hdbscan_znorm(x, min_cluster_size=30, min_samples=10):
    """HDBSCAN на z-нормированных рядах, евклидово расстояние; шум −1. Возвращает метки и время."""
    started = time.perf_counter()
    z = _znorm(np.asarray(x, dtype=np.float64)).reshape(len(x), -1)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, copy=True).fit_predict(z)
    return np.asarray(labels, dtype=np.int64), time.perf_counter() - started


def _foreign_mask(labels, foreign):
    """Метки и булева маска чужих; маска — 0/1 той же длины, что метки (позиции чужих не подходят)."""
    labels, raw = np.asarray(labels), np.asarray(foreign)
    if raw.shape != labels.shape or not np.isin(raw, (0, 1)).all():
        raise ValueError("foreign — булева маска (0/1) той же длины, что labels")
    return labels, raw.astype(bool)


def mixing(labels, foreign):
    """Сколько «чужих» объектов попало в классы, где есть и «свои» (а не в классы только из чужих)."""
    labels, foreign = _foreign_mask(labels, foreign)
    mixed = {k for k in np.unique(labels[labels >= 0]) if foreign[labels == k].any() and (~foreign[labels == k]).any()}
    in_mixed = foreign & np.isin(labels, list(mixed))
    in_own = foreign & (labels >= 0) & ~in_mixed
    return dict(mixed=int(in_mixed.sum()), own=int(in_own.sum()), unassigned=int((foreign & (labels < 0)).sum()))


def mixing_majority(labels, foreign):
    """Смешение «своих» и «чужих» по большинству в классе.

    Каждый класс (метка ≥ 0) получает тип по большинству: класс своих (своих больше), класс чужих (чужих больше) или
    «поровну». Ошибки — объекты в классе другого типа: ``foreign_in_host`` (чужие в классах своих) и
    ``host_in_foreign`` (свои в классах чужих). Чужие распределяются полностью: ``foreign_in_host`` +
    ``foreign_in_foreign`` + ``foreign_unassigned`` (метка < 0: фон или воздержание) + ``foreign_in_tie`` = число чужих.
    В классе «поровну» своих столько же, сколько чужих, поэтому ``foreign_in_tie`` — и число своих в таких классах.

    В отличие от ``mixing``, одно случайное своё в большом классе чужих не делает ошибкой весь класс."""
    labels, foreign = _foreign_mask(labels, foreign)
    host_major, foreign_major, tie = [], [], []
    for k in np.unique(labels[labels >= 0]):
        n_foreign = int(foreign[labels == k].sum())
        n_host = int((labels == k).sum()) - n_foreign
        (host_major if n_host > n_foreign else foreign_major if n_foreign > n_host else tie).append(k)
    in_host, in_foreign, in_tie = (np.isin(labels, ks) for ks in (host_major, foreign_major, tie))
    return dict(foreign_in_host=int((foreign & in_host).sum()), foreign_in_foreign=int((foreign & in_foreign).sum()),
                foreign_unassigned=int((foreign & (labels < 0)).sum()), foreign_in_tie=int((foreign & in_tie).sum()),
                host_in_foreign=int((~foreign & in_foreign).sum()))


def score_table(results, y, mask=None):
    """results: {метод: (метки, секунды)} или {метод: обученная модель distfuse}. Таблица метрик на метках y."""
    rows = {}
    for name, item in results.items():
        if hasattr(item, "labels_"):
            labels, seconds = item.labels_, item.timings_["всего"]
        else:
            labels, seconds = item
        m = evaluate(y, labels, mask)
        rows[name] = {"классов": m["n_clusters"], "ARI все": m["ari_all"], "ARI строгий": m["ari_strict"],
                      "попарный F1": m["pair_f1"], "покрытие": m["coverage"], "фон": m["background_share"],
                      "воздержание": m["abstain_share"], "F1 фона": m["background_f1"],
                      "фон в классах": m["background_leak"], "время, с": seconds}
    table = pd.DataFrame(rows).T
    return table.dropna(axis=1, how="all")


def style(table):
    pct = [c for c in ("покрытие", "фон", "воздержание", "фон в классах") if c in table.columns]
    num = [c for c in ("ARI все", "ARI строгий", "попарный F1", "F1 фона") if c in table.columns]
    return table.style.format({**{c: "{:.1%}" for c in pct}, **{c: "{:.3f}" for c in num},
                               "классов": "{:.0f}", "время, с": "{:.0f}"}, na_rep="—")


def composition(labels, meta, top=12):
    """Состав крупнейших классов по метке-метаданным: доля каждого значения внутри класса."""
    s = pd.Series(labels, name="класс")
    keep = s[s >= 0].value_counts().index[:top]
    table = pd.crosstab(s[s.isin(keep)], pd.Series(meta, name="метка"), normalize="index")
    table.insert(0, "объектов", s[s.isin(keep)].value_counts().reindex(table.index))
    return table.loc[keep]


def plot_profiles(x, labels, title, channel=0, top=8, ncols=4):
    """Средний профиль крупнейших классов (ряды нормированы делением на медиану, чтобы масштаб не мешал)."""
    s = pd.Series(labels)
    keep = s[s >= 0].value_counts().index[:top]
    rows = int(np.ceil(len(keep) / ncols))
    fig, axes = plt.subplots(rows, ncols, figsize=(3.4 * ncols, 2.2 * rows), squeeze=False)
    v = np.asarray(x[:, :, channel], dtype=np.float64)
    scale = np.median(np.abs(v), axis=1, keepdims=True)
    v = v / np.where(scale > 0, scale, 1.0)
    for ax, label in zip(axes.flat, keep):
        members = v[np.asarray(labels) == label]
        lo, mid, hi = np.percentile(members, [25, 50, 75], axis=0)
        ax.fill_between(np.arange(v.shape[1]), lo, hi, color=BLUE, alpha=0.25, lw=0)
        ax.plot(mid, color=BLUE, lw=1)
        ax.set_title(f"класс {label}: {len(members)}", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(keep):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.show()


def read_ts(path):
    """Файл .ts архива UCR/UEA (ряды равной длины): возвращает X (n, T, D) и метки (строки)."""
    rows, labels, in_data = [], [], False
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if not in_data or line.startswith("@"):
            continue
        *dims, label = line.split(":")
        rows.append([[float(v) if v not in ("?", "NaN") else np.nan for v in d.split(",")] for d in dims])
        labels.append(label)
    x = np.array(rows, dtype=np.float64).transpose(0, 2, 1)
    return x.astype(np.float32), np.array(labels)
