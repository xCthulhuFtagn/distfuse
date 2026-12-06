"""Входы для сверки с distfuse 0.2.0 (``reference_v020.json``): только numpy и pandas, чтобы их строил и старый пакет.

Здесь всё, что эталоны ноутбуков (``test_equivalence``) не задевают: плоские окна (округлённые и разреженные ряды),
постоянные ряды, D = 11 с весами 1 : 2 : 0, пороги правила фона по умолчанию, раздача шума, Spearman без сдвига в
stage 2, путь большого N, giant-путь stage 2; таблицы событий того вида, на котором получены числа dataset-testing.
"""
import numpy as np
import pandas as pd


def _classes(rng, n_per_class, length, dimension, n_classes=4):
    """Классы — синусы своих периодов с шумом в каждом канале плюс 20% фона (случайное блуждание)."""
    t = np.arange(length)
    rows = []
    for k in range(n_classes):
        period = 6 + 5 * k
        phase = rng.uniform(0, 2 * np.pi, size=(n_per_class, 1, 1))
        base = np.sin(2 * np.pi * t[None, :, None] / period + phase + np.arange(dimension)[None, None, :])
        rows.append(3 + base + 0.4 * rng.normal(size=(n_per_class, length, dimension)))
    n_bg = max(2, n_classes * n_per_class // 5)
    rows.append(3 + np.cumsum(rng.normal(size=(n_bg, length, dimension)), axis=1) / 4)
    return np.concatenate(rows)


def panels():
    """{имя: панель float32 (n, T, D)}."""
    rng = np.random.default_rng(20261008)
    out = {}
    smooth = _classes(rng, 24, 160, 3)
    out["rounded"] = np.round(smooth * 1.5)                         # плоские окна у всех рядов
    sparse = smooth.copy()
    sparse[rng.random(sparse.shape) < 0.55] = 0.0                    # серии нулей, как у разреженных счётчиков
    out["sparse"] = sparse
    const = smooth.copy()
    const[:6, :, 0] = 2.5                                           # постоянный канал у части объектов
    const[6:9, :, 1] = 0.0
    const[9, :, :] = 1.0                                            # объект, постоянный во всех каналах
    out["const"] = const
    out["d11"] = _classes(rng, 6, 96, 11)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in out.items()}


# Конфигурации кластеризаторов: имя → параметры в терминах 0.2.0. Перевод на 0.3 — в test_v020.py.
CLUSTER_CONFIGS = {
    "dlf": dict(model="DistLagFuse", min_cluster_size=10, min_samples=3),
    "dlf_L_own_bg": dict(model="DistLagFuse", min_cluster_size=10, min_samples=3, channel_min_cluster_size=10,
                         channel_min_samples=3, background_rule="L"),
    "shift1": dict(model="DistLagFuseShift1", min_cluster_size=10, min_samples=3, channel_min_cluster_size=10,
                   channel_min_samples=3),
    "label": dict(model="DistLabelLagFuse", min_cluster_size=10, min_samples=3),
    "w120_assign": dict(model="DistLagFuse", weights=(1, 2, 0), noise="assign", background_rule=None,
                        min_cluster_size=10, min_samples=3),
    "stage2_lag0": dict(model="DistLagFuse", lag=0, background_rule=None, min_cluster_size=10, min_samples=3),
    "dlf_R": dict(model="DistLagFuse", background_rule="R", min_cluster_size=10, min_samples=3,
                  channel_min_cluster_size=10, channel_min_samples=3),
    "dlf_float32": dict(model="DistLagFuse", exact_max_n=50, min_cluster_size=10, min_samples=3,
                        channel_min_cluster_size=10, channel_min_samples=3),      # путь большого N: float32, ECDF по выборке
    "dlf_giant": dict(model="DistLagFuse", stage2_max_group=20, background_rule=None, min_cluster_size=10,
                      min_samples=3),                                               # giant-путь stage 2
    "label_giant": dict(model="DistLabelLagFuse", stage2_max_group=20, exact_max_n=50, min_cluster_size=10,
                        min_samples=3),
    "shift1_lag0": dict(model="DistLagFuseShift1", lag=0, min_cluster_size=10, min_samples=3,
                        channel_min_cluster_size=10, channel_min_samples=3),
    "shift1_lag5": dict(model="DistLagFuseShift1", lag=5, background_rule=None, min_cluster_size=10, min_samples=3),
    "label_lag3_denoise5": dict(model="DistLabelLagFuse", lag=3, denoise_window=5, min_cluster_size=10,
                                min_samples=3),
}

CLUSTER_PANELS = ("rounded", "sparse", "const")

MATRIX_CONFIGS = {
    "w121": dict(weights=(1, 2, 1), stage1_shift=False),
    "w120": dict(weights=(1, 2, 0), stage1_shift=False),
    "w311_shift": dict(weights=(3, 1, 1), stage1_shift=True),
    "w121_float32": dict(weights=(1, 2, 1), stage1_shift=False, exact_max_n=50),
    "w111_shift_float32": dict(weights=(1, 1, 1), stage1_shift=True, exact_max_n=50),
    "w121_shift_lag0": dict(weights=(1, 2, 1), stage1_shift=True, lag=0),
    "w121_shift_lag7": dict(weights=(1, 2, 1), stage1_shift=True, lag=7),
}


def events():
    """Таблица событий, какие бывают в исследовании и в dataset-testing: строки по времени, только рабочие дни, повторы
    в одном периоде, NaN, постоянные объекты (в том числе 0.1 × n — std из-за округления не 0). Входы, на которых
    0.2.0 ошибался (выходные при freq="B", строки не по времени, значение до начала сетки для ffill, бесконечности),
    проверяет test_preprocessing.py — там 0.3.0 намеренно ведёт себя иначе."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-01-01", "2024-03-29")
    rows = []
    for e in range(14):
        for day in days[rng.random(len(days)) < 0.7]:
            for hour in np.sort(rng.integers(0, 24, size=rng.integers(1, 3))):
                rows.append(dict(entity=f"e{e}", time=day + pd.Timedelta(hours=int(hour)),
                                 ch_a=float(rng.gamma(2.0, 50.0)), level=float(1000 + 10 * e + rng.normal())))
    for day in days:
        rows.append(dict(entity="flat", time=day, ch_a=0.1, level=5.0))
        rows.append(dict(entity="zero", time=day, ch_a=0.0, level=0.0))
    rows.append(dict(entity="early", time=pd.Timestamp("2024-01-01"), ch_a=7.0, level=3.0))
    rows.append(dict(entity="early", time=pd.Timestamp("2024-02-09"), ch_a=1.0, level=4.0))
    frame = pd.DataFrame(rows)
    frame.loc[rng.random(len(frame)) < 0.03, "ch_a"] = np.nan
    return frame.sort_values("time", kind="stable").reset_index(drop=True)


PANEL_CONFIGS = {
    "D_sum": dict(values=["ch_a", "level"], freq="D"),
    "D_last_ffill": dict(values=["ch_a", "level"], freq="D", agg={"ch_a": "sum", "level": "last"},
                         fill_value={"ch_a": 0.0, "level": "ffill"}),
    "D_first_count": dict(values=["ch_a", "level"], freq="D", agg={"ch_a": "count", "level": "first"}),
    "W_mean_all": dict(values=["ch_a", "level"], freq="W", agg="mean", drop_constant="all"),
    "B_max": dict(values="ch_a", freq="B", agg="max", drop_constant=None),
    "B_sum_active": dict(values=["ch_a", "level"], freq="B", min_active=40, max_length=50),
    "D_active_share": dict(values="ch_a", freq="D", min_active=0.5, end="2024-03-15"),
}

SERIES_METHODS = {
    "none": None, "log1p": "log1p", "znorm": "znorm", "diff": "diff", "mixed": ["znorm", "diff"],
}


def series_panel():
    """Панель для SeriesTransformer: положительные ряды, один постоянный (znorm), два канала."""
    rng = np.random.default_rng(3)
    x = 1.0 + rng.gamma(2.0, 1.0, size=(12, 40, 2))
    x[0, :, 0] = 0.1                                               # постоянный: std из-за округления не 0
    x[1, :, :] = 2.0
    return x.astype(np.float32)
