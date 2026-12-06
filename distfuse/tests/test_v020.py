"""Эквивалентность с distfuse 0.2.0 (main до 0.3.0) там, где числа определены исследованием и опубликованы: с
параметрами по умолчанию и с конфигурациями 0.2.0, переведёнными на новый API, пакет даёт побитово те же матрицы,
метки, источники отказа и панели.

Эталон ``reference_v020.json`` посчитан кодом 0.2.0 (``make_reference_v020.py``, git archive 5938e78), а не этим
пакетом. Входы — ``_v020_cases.py``: всё, чего нет в эталонах ноутбуков (``test_equivalence``) — плоские окна,
постоянные и разреженные ряды, D = 11 с весами 1 : 2 : 0, путь большого N (float32, ECDF по выборке), giant-путь
stage 2, правило фона R, раздача шума, Shift1 с явным допуском, таблицы событий вида dataset-testing.

Где 0.2.0 ошибался на входах, которых нет ни в исследовании, ни в опубликованных числах (выходные при freq="B",
строки не по времени для last/first, значение до начала сетки для ffill, бесконечности, znorm почти постоянного
ряда), 0.3.0 ведёт себя иначе намеренно; это проверяет test_preprocessing.py. Где 0.2.0 падал, сравнивать не с
чем: проверяется только, что 0.3.0 не падает.
"""
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from distfuse import DistLabelLagFuse, DistLagFuse, PanelPreprocessor, SeriesTransformer, aggregate_panel, check_panel
from distfuse.distances import DistanceMatrices, FusedDistance, OrdinalDistance, ScatteringDistance, SpearmanDistance
from distfuse.tests import _v020_cases as cases

REFERENCE = json.loads((Path(__file__).parent / "reference_v020.json").read_text())
PANELS = cases.panels()


def digest(a):
    a = np.ascontiguousarray(a)
    return f"{a.dtype}{list(a.shape)}:" + hashlib.sha256(a.view(np.uint8)).hexdigest()


def fused(weights=(1, 2, 1), shift=False, lag="auto"):
    """Смесь 0.2.0 с весами (Spearman, scattering, ordinal); ``shift`` — Spearman со сдвигом ``lag`` (stage1_shift)."""
    return FusedDistance([("sp", SpearmanDistance(lag=lag if shift else None)), ("sc", ScatteringDistance()),
                          ("ord", OrdinalDistance())], weights=dict(zip(("sp", "sc", "ord"), weights)))


def stage2(lag="auto", denoise_window=7):
    """Stage 2 из 0.2.0: Spearman по сглаженным рядам; ``lag=0`` в 0.2.0 — обычный Spearman (lag=None)."""
    return SpearmanDistance(lag=None if lag == 0 else lag, denoise_window=denoise_window, preprocess=None)


def new_model(cfg):
    """Параметры 0.2.0 → кластеризатор 0.3.0 (таблица «Что изменилось в 0.3.0» в README)."""
    cfg = dict(cfg)
    model = cfg.pop("model")
    params = {}
    weights = cfg.pop("weights", None)
    if weights is not None:
        params["distance"] = fused(weights)
    lag = cfg.pop("lag", "auto")
    denoise_window = cfg.pop("denoise_window", 7)
    if lag != "auto" or denoise_window != 7:
        params["stage2"] = stage2(lag, denoise_window)
    for old, new in (("channel_min_cluster_size", "background_min_cluster_size"),
                     ("channel_min_samples", "background_min_samples")):
        if old in cfg:
            params[new] = cfg.pop(old)
    params.update(cfg)
    if model == "DistLagFuseShift1":
        params["distance"] = fused(shift=True, lag=lag)
        if params.get("background_rule", "LR"):              # правило фона голосует по каналам без сдвига
            params["background_distance"] = FusedDistance()
        model = "DistLagFuse"
    return {"DistLagFuse": DistLagFuse, "DistLabelLagFuse": DistLabelLagFuse}[model](**params)


@pytest.mark.parametrize("key", list(REFERENCE["matrices"]))
def test_matrices(key):
    expected = REFERENCE["matrices"][key]
    name, config = key.split("/")
    cfg = dict(cases.MATRIX_CONFIGS[config])
    weights, shift, lag = cfg.pop("weights"), cfg.pop("stage1_shift"), cfg.pop("lag", "auto")
    builder = DistanceMatrices(fused(weights, shift, lag), background_distance=FusedDistance(
        weights=dict(zip(("sp", "sc", "ord"), weights))), views=True, **cfg)
    with builder.transform(PANELS[name]) as dist:
        assert digest(np.array(dist.fused)) == expected["fused"]
        assert [digest(np.array(m)) for m in dist.views.values()] == expected["views"]


@pytest.mark.parametrize("key", list(REFERENCE["clusters"]))
def test_clusterers(key):
    expected = REFERENCE["clusters"][key]
    name, config = key.split("/")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = new_model(cases.CLUSTER_CONFIGS[config]).fit(PANELS[name])
    if "error" in expected:                     # 0.2.0 падал: достаточно, что теперь работает
        assert len(est.labels_) == len(PANELS[name])
        return
    assert digest(np.asarray(est.partition_, dtype=np.int64)) == expected["partition"]
    assert digest(np.asarray(est.labels_, dtype=np.int64)) == expected["labels"]
    assert digest(np.asarray(est.source_).astype("U2")) == expected["source"]
    assert est.n_clusters_ == expected["n_clusters"]


@pytest.mark.parametrize("key", list(REFERENCE["panels"]))
def test_panel_preprocessor(key):
    expected = REFERENCE["panels"][key]
    frame = cases.events()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre = PanelPreprocessor(**cases.PANEL_CONFIGS[key])
        x = pre.fit_transform(frame)
        again = pre.transform(frame)
    assert digest(x) == expected["panel"] and digest(again) == expected["transform"]
    assert [str(e) for e in pre.entities_] == expected["entities"]
    assert [str(p) for p in pre.periods_] == expected["periods"]
    assert pre.dropped_ == expected["dropped"]


def test_series_and_panel_helpers():
    xs = cases.series_panel()
    for key, method in cases.SERIES_METHODS.items():
        assert digest(SeriesTransformer(method).fit_transform(xs)) == REFERENCE["series"][key], key
        one = method if not isinstance(method, list) else method[0]
        assert digest(SeriesTransformer(one).fit_transform(xs[:, :, 0])) == REFERENCE["series"][key + "/2d"], key
    for how in ("sum", "mean"):
        assert digest(aggregate_panel(xs, 3, how)) == REFERENCE["aggregate"][how]
    assert digest(check_panel(xs[:, :, 0].astype(np.float64))) == REFERENCE["aggregate"]["check_panel"]


def test_reference_is_from_v020():
    assert REFERENCE["version"] == "0.2.0"


@pytest.fixture(autouse=True)
def _one_thread():
    with threadpool_limits(1):                  # эталон снят с BLAS в один поток
        yield
