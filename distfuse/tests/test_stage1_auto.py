"""Автокалибровка порогов stage 1: ``min_cluster_size="auto"``, ``min_samples="auto"`` (правило A5m).

Сверка с кодом исследования (``experiments/investigations/_autocal.py``, ``_autocal_r2.py``): эталон ниже снят оттуда, из кэша
ноутбука ``stage1_autocalibration_r2.ipynb`` (``_autocal.cand_plateau(spec, ms_multi(N), grid_A5)`` — выбранная и
предложенная точки, длина плато, null; ``_autocal.fit_point`` в выбранной точке — sha256 меток). Наборы строятся
генератором пакета заново, поэтому кэш для тестов не нужен. Эталон не пересчитывается из пакета.

Полная сверка выбора на всех 109 наборах кэша исследования — ``test_all_cached_sets_match_research``: запускается,
только если задана переменная ``DISTFUSE_AUTOCAL_CACHE`` (папка кэша, обычно ``~/.cache/distfuse_autocal``).
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from distfuse import DistLabelLagFuse, DistLagFuse
from distfuse.cluster._stage1 import dense_hdbscan, dense_hdbscan_grid
from distfuse.cluster._stage1_auto import FALLBACK, mcs_grid, ms_options, select_thresholds
from distfuse.datasets import synthetic as S
from distfuse.distances import DistanceMatrices
from distfuse.distances._storage import Scratch

A5M = dict(min_cluster_size="a5m", min_samples="a5m")
AUTO = dict(min_cluster_size="auto", min_samples="auto")

# (split, D, сценарий, seed, объектов на класс, режим) → эталон кода исследования
RESEARCH = {
    "dev/shared2_n5_s202609701_bg": dict(
        job=(2, "shared", 202609701, 5, "bg"), n=120, point=(10, 3), plateau=4, null=0.49166666666666664,
        labels="34ee84ee6f3f987a1b82687cbe5930d89a9317ab59756b6c5bef4b0b0512d735"),
    "dev/shared2_n10_s202609702_nobg": dict(
        job=(2, "shared", 202609702, 10, "nobg"), n=200, point=(11, 8), plateau=4, null=0.0,
        labels="6c1312601148f775ec643b9fbad0e541c6dc683a9d3c322c4ac0ef67dc250512"),
    "dev/shared1_n40_s202609701_bg": dict(
        job=(1, "shared", 202609701, 40, "bg"), n=960, point=(20, 1), plateau=5, null=0.5270833333333333,
        labels="959abfdd6a0b91d4edf67c540f2c2dcccb497965cd215fe0f3a1c0ae9b5b03f1"),
    "dev/distractor2_n40_s202609701_bg": dict(
        job=(2, "distractor", 202609701, 40, "bg"), n=960, point=(10, 3), plateau=2, null=0.7,
        labels="e92322c7b4652432b8dcac2412dd26bbdf79c8ec810e99dad6e221628fe9112b"),
    "holdout2/shared2_n5_s202609704_bg": dict(
        job=(2, "shared", 202609704, 5, "bg"), n=120, point=(10, 7), plateau=4, null=0.0,
        labels="d0804c385f99ab8483a97bc5659b6984dfa84b4b1462e25a56dc1fe450bf7683"),
    "holdout2/shared2_n10_s202609705_nobg": dict(
        job=(2, "shared", 202609705, 10, "nobg"), n=200, point=(11, 8), plateau=4, null=0.0,
        labels="38f28790023762643009c6a4c72a357e19b5fdaf03dce00db157cac4b4510f34"),
    "dev/shared2_n20_s202609701_nobg": dict(
        job=(2, "shared", 202609701, 20, "nobg"), n=400, point=(14, 9), plateau=5, null=0.09,
        labels="a84ed86af05e8b2ce429f41cabfed1ab21ddedd49b741b140bc7b5e536822330"),
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def research_data(job):
    """Как ``_autocal.make_data``: без фона — фоновые объекты (y = −1) удалены."""
    d, scenario, seed, npc, mode = job
    x, y = S.make_scaling(d, scenario, seed, n_per_class=npc)
    if mode == "nobg":
        keep = y >= 0
        x, y = x[keep], y[keep]
    return x, y


def research_model(mode, **kw):
    """Модель исследования раунда 2 (A5m): с фоном — пороги правила фона = пороги stage 1; без фона — раздача шума."""
    if mode == "nobg":
        return DistLagFuse(noise="assign", background_rule=None, **kw)
    return DistLagFuse(background_min_cluster_size="a5m", background_min_samples="a5m", **kw)


_DATA = {}


def data(name):
    if name not in _DATA:
        _DATA[name] = research_data(RESEARCH[name]["job"])
    return _DATA[name]


@pytest.fixture(scope="module")
def small():
    """5 объектов на класс: на этом наборе 30/10 не находит ничего, а правило выбирает 10/3."""
    return data("dev/shared2_n5_s202609701_bg")


def test_frozen_grid_and_ms_options():
    """Сетка и варианты ms — константы замороженного правила (раздел 5 ноутбука раунда 2)."""
    assert ms_options(100) == [1, 3, 7] and ms_options(960) == [1, 3, 10] and ms_options(20000) == [1, 3, 14]
    assert ms_options(8) == [1, 3]
    assert mcs_grid(120) == [5, 7, 10, 14, 20, 28, 40]
    assert mcs_grid(960) == [5, 10, 20, 40, 80, 160, 320]
    assert mcs_grid(20000) == [5, 12, 30, 74, 182, 448, 1103, 2711, 6666]
    for n in (100, 960, 3000, 3001, 20000):
        k = 7 if n <= 3000 else 9
        assert mcs_grid(n) == [int(g) for g in np.unique(np.geomspace(5, max(6, n // 3), k).astype(int))]


def test_shared_tree_matches_single_runs(small):
    """``dense_hdbscan_grid`` (одно дерево на ms) даёт те же метки, что ``dense_hdbscan`` в каждой точке."""
    x, _ = small
    with DistanceMatrices().fit_transform(x) as dist, Scratch(None, len(x), copies=2) as scratch:
        for ms in (1, 3, 7, 12):
            grid = dense_hdbscan_grid(dist.fused, [5, 10, 20, 40], ms, scratch)
            for mcs, labels in zip([5, 10, 20, 40], grid):
                assert np.array_equal(labels, dense_hdbscan(dist.fused, mcs, ms, scratch))


@pytest.mark.parametrize("name", list(RESEARCH))
def test_matches_research_code(name):
    """Те же пороги, плато и null, что у кода исследования раунда 2 (A5m), и те же метки ``DistLagFuse``."""
    ref = RESEARCH[name]
    x, _ = data(name)
    assert len(x) == ref["n"]
    est = research_model(ref["job"][-1], **A5M).fit(x)
    auto = est.stage1_auto_
    assert (est.min_cluster_size_, est.min_samples_) == ref["point"]
    assert auto["proposed"] == ref["point"] and auto["reliable"] and auto["plateau"] == ref["plateau"]
    assert auto["null_core_fraction"] == ref["null"]
    assert digest(est.labels_) == ref["labels"], "метки отличаются от кода исследования"
    if ref["job"][-1] == "bg":
        assert (est.background_min_cluster_size_, est.background_min_samples_) == ref["point"]
    else:
        assert est.background_min_cluster_size_ is None and (est.labels_ >= 0).all()


def test_auto_equals_fixed_chosen_point(small):
    """a5m = числовые пороги, равные выбранным: выбор порогов не меняет остального конвейера."""
    x, _ = small
    auto = DistLagFuse(**A5M, background_min_cluster_size="a5m", background_min_samples="a5m").fit(x)
    mcs, ms = auto.min_cluster_size_, auto.min_samples_
    fixed = DistLagFuse(min_cluster_size=mcs, min_samples=ms, background_min_cluster_size=mcs,
                        background_min_samples=ms).fit(x)
    assert fixed.stage1_auto_ is None and (fixed.min_cluster_size_, fixed.min_samples_) == (mcs, ms)
    assert np.array_equal(auto.labels_, fixed.labels_) and np.array_equal(auto.stage1_labels_, fixed.stage1_labels_)


def test_background_thresholds_follow_choice(small):
    """В режиме A5m: по умолчанию 30/10; None или "a5m" — выбранные пороги. В режиме "auto" (PLSCAN) правило фона
    автоматически запускает поштучный PLSCAN по каналам без ловушки 30/10."""
    x, _ = small
    default_bg = DistLagFuse(**A5M).fit(x)
    assert (default_bg.background_min_cluster_size_, default_bg.background_min_samples_) == (30, 10)
    follow = DistLagFuse(**A5M, background_min_cluster_size=None, background_min_samples=None).fit(x)
    same = DistLagFuse(**A5M, background_min_cluster_size="a5m", background_min_samples="a5m").fit(x)
    chosen = (follow.min_cluster_size_, follow.min_samples_)
    assert (follow.background_min_cluster_size_, follow.background_min_samples_) == chosen
    assert np.array_equal(follow.labels_, same.labels_)
    only_bg = DistLagFuse(background_min_cluster_size="a5m", background_min_samples="a5m").fit(x)
    assert (only_bg.min_cluster_size_, only_bg.min_samples_) == (30, 10)
    assert (only_bg.background_min_cluster_size_, only_bg.background_min_samples_) == chosen
    # В новом "auto" (PLSCAN) правило фона само настраивается по каналам без ручного background_*="auto":
    pl_auto = DistLagFuse(**AUTO).fit(x)
    assert pl_auto.background_auto_ is not None and len(pl_auto.background_auto_) == x.shape[2]
    assert (pl_auto.background_min_cluster_size_, pl_auto.background_min_samples_) != (30, 10)


@pytest.mark.parametrize("cls", [DistLagFuse, DistLabelLagFuse])
def test_deterministic(cls, small):
    x, _ = small
    a = cls(**AUTO).fit(x)
    b = clone(a).fit(x)
    assert np.array_equal(a.labels_, b.labels_)
    assert np.array_equal(a.min_cluster_size_, b.min_cluster_size_)
    assert np.array_equal(a.min_samples_, b.min_samples_)
    pa = a.stage1_auto_ if isinstance(a.stage1_auto_, list) else [a.stage1_auto_]
    pb = b.stage1_auto_ if isinstance(b.stage1_auto_, list) else [b.stage1_auto_]
    for da, db in zip(pa, pb):
        assert {k: v for k, v in da.items() if k != "seconds"} == {k: v for k, v in db.items() if k != "seconds"}


def test_precomputed_matches_fit(small):
    x, _ = small
    raw_lf = DistLagFuse(**AUTO).fit(x)
    raw_dlf = DistLabelLagFuse(**AUTO).fit(x)
    with DistanceMatrices(views=True).fit_transform(x) as dist:
        pre_lf = DistLagFuse(distance="precomputed", **AUTO).fit(dist)
        pre_dlf = DistLabelLagFuse(distance="precomputed", **AUTO).fit(dist)
        assert not dist.closed                                    # готовые матрицы не удаляются
    assert np.array_equal(raw_lf.labels_, pre_lf.labels_)
    assert pre_lf.stage1_auto_["proposed"] == raw_lf.stage1_auto_["proposed"]
    assert np.array_equal(raw_dlf.labels_, pre_dlf.labels_)
    assert list(pre_dlf.min_cluster_size_) == list(raw_dlf.min_cluster_size_)
    assert list(pre_dlf.min_samples_) == list(raw_dlf.min_samples_)


def test_noise_assign(small):
    x, y = small
    keep = y >= 0
    for cls, kw in ((DistLagFuse, dict(background_rule=None)), (DistLabelLagFuse, {})):
        est = cls(**AUTO, noise="assign", **kw).fit(x[keep])
        assert (est.labels_ >= 0).all() and est.stage1_auto_ is not None
    with pytest.raises(ValueError):
        DistLagFuse(**AUTO, noise="assign").fit(x)             # правило фона с раздачей шума — как раньше


def test_dlf_attributes(small):
    x, _ = small
    est = DistLabelLagFuse(**AUTO).fit(x)
    assert est.min_cluster_size_.shape == (2,) and est.min_samples_.shape == (2,)
    assert len(est.stage1_auto_) == 2 and "автокалибровка stage 1" in est.timings_
    fixed = DistLabelLagFuse(min_cluster_size=15, min_samples=5).fit(x)
    assert fixed.stage1_auto_ is None and list(fixed.min_cluster_size_) == [15, 15]


def test_numeric_defaults_untouched(small):
    x, _ = small
    est = DistLagFuse().fit(x)
    assert est.stage1_auto_ is None and "автокалибровка stage 1" not in est.timings_
    assert (est.min_cluster_size_, est.min_samples_) == (30, 10)
    assert (est.background_min_cluster_size_, est.background_min_samples_) == (30, 10)
    assert DistLagFuse(background_rule=None).fit(x).background_min_cluster_size_ is None


def test_fallback_without_structure():
    """Нет структуры (все расстояния равны): кластеров нет, точка отвергается, пороги — 30/10."""
    n = 90
    d = np.ones((n, n))
    np.fill_diagonal(d, 0.0)
    with Scratch(None, n, copies=4) as scratch:
        out = select_thresholds(d, scratch)
    assert not out["reliable"] and out["n_clusters"] < 2 and out["null_core_fraction"] is None
    assert (out["min_cluster_size"], out["min_samples"]) == FALLBACK


def test_decision_on_random_matrix():
    """Случайная матрица без структуры: решение согласовано с null (доля ядер > null), отказ — это 30/10."""
    rng = np.random.default_rng(3)
    n = 150
    d = rng.random((n, n))
    d = np.triu(d, 1)
    d = d + d.T
    with Scratch(None, n, copies=4) as scratch:
        out = select_thresholds(d, scratch)
    if out["n_clusters"] >= 2:
        assert out["reliable"] == (out["core_fraction"] > out["null_core_fraction"])
    if not out["reliable"]:
        assert (out["min_cluster_size"], out["min_samples"]) == FALLBACK


@pytest.mark.parametrize("cls", [DistLagFuse, DistLabelLagFuse])
def test_invalid_auto_params(cls, small):
    x, _ = small
    for kw in (dict(min_cluster_size="auto"), dict(min_samples="auto"), dict(min_cluster_size="avto", min_samples=3)):
        with pytest.raises(ValueError):
            cls(**kw).fit(x)
    if cls is DistLagFuse:
        for kw in (dict(background_min_cluster_size="auto"), dict(background_min_cluster_size=None,
                                                                    background_min_samples="auto")):
            with pytest.raises(ValueError):
                cls(**kw).fit(x)


@pytest.mark.parametrize("mode", ["auto", "distance", "size", "plscan_size", "plscan_35log"])
def test_plscan_modes_and_auto_background(mode, small):
    """PLSCAN в stage 1 (по умолчанию по расстоянию, опция по размеру) и автоматический поштучный PLSCAN по каналам
    в правиле фона (без ловушки 30/10)."""
    x, y = small
    est = DistLagFuse(min_cluster_size=mode, min_samples=mode).fit(x)
    assert est.stage1_auto_ is not None
    expected_pm = "size" if "size" in mode else "distance"
    assert est.stage1_auto_["persistence_measure"] == expected_pm
    assert est.n_clusters_ >= 10
    assert est.background_auto_ is not None and len(est.background_auto_) == x.shape[2]
    # persistence_measure="size" при min_cluster_size="auto" даёт тот же результат, что и режим "size" / "plscan_size"
    if mode == "size":
        via_param = DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="size").fit(x)
        assert np.array_equal(est.labels_, via_param.labels_)
        with pytest.raises(ValueError):
            DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="unknown").fit(x)
    # precomputed совпадает с прямым fit по панели
    with DistanceMatrices(views=True).fit_transform(x) as dist:
        pre = DistLagFuse(distance="precomputed", min_cluster_size=mode, min_samples=mode).fit(dist)
    assert np.array_equal(est.labels_, pre.labels_)
    # DistLabelLagFuse с тем же режимом PLSCAN
    dlf = DistLabelLagFuse(min_cluster_size=mode, min_samples=mode).fit(x)
    assert dlf.min_cluster_size_.shape == (x.shape[2],) and len(dlf.stage1_auto_) == x.shape[2]


def test_stage2_auto_tune_lag(small):
    """SpearmanDistance(lag='auto_tune', ...) выбирает допуск сдвига L внутри каждой грубой группы за один проход."""
    from distfuse import SpearmanDistance, evaluate
    x, y = small
    s2 = SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None)
    cum = s2.cumulative_pairwise(x[:30, :, 0], candidate_lags=(0, 3, 10))
    for L in (0, 3, 10):
        ref = SpearmanDistance(lag=L if L > 0 else None, denoise_window=7, preprocess=None).pairwise(x[:30, :, 0])
        assert np.allclose(cum[L], ref, atol=1e-12)
    est = DistLagFuse(min_cluster_size="plscan", min_samples="plscan", stage2=s2).fit(x)
    assert evaluate(y, est.labels_)["ari_all"] > 0.65



@pytest.mark.skipif(not os.environ.get("DISTFUSE_AUTOCAL_CACHE"), reason="DISTFUSE_AUTOCAL_CACHE=<кэш исследования>")
def test_all_cached_sets_match_research():
    """Выбор на общей матрице каждого набора кэша = ``_autocal.cand_plateau`` с сеткой и ms A5m (все 109 наборов
    обоих раундов). ``DISTFUSE_AUTOCAL_MAX_N`` (по умолчанию 5000) ограничивает N: HIST-2D (N = 8800) — около 25 s на
    набор, HIST-3D (N = 20 000) — около 2 минут и нескольких GB памяти."""
    os.environ["AUTOCAL_CACHE"] = os.environ["DISTFUSE_AUTOCAL_CACHE"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "investigations"))
    import _autocal as A
    import _autocal_r2 as R
    max_n = int(os.environ.get("DISTFUSE_AUTOCAL_MAX_N", "5000"))
    specs = (A.hist_specs("dev", {1: 42, 2: 123, 3: 456}) + A.scaling_specs("dev", [202609701, 202609702])
             + A.hist_specs("holdout", {1: 1042, 2: 1123, 3: 1456}) + A.scaling_specs("holdout", [202609703])
             + A.hist_specs("holdout2", {1: 2042, 2: 2123, 3: 2456})
             + A.scaling_specs("holdout2", [202609704, 202609705]))
    checked = 0
    for spec in specs:
        n = A.meta(spec)["n"]
        if n > max_n:
            continue
        ref = A.cand_plateau(spec, R.ms_multi(n), R.grid_A5)
        with Scratch(None, n, copies=4) as scratch:
            got = select_thresholds(np.load(A._dir(spec) / "fused.npy", mmap_mode="r"), scratch)
        assert (got["min_cluster_size"], got["min_samples"]) == tuple(ref["point"]), spec.key
        assert got["proposed"] == tuple(ref["proposed"]) and got["plateau"] == ref["plateau"], spec.key
        assert got["core_fraction"] == ref["core"], spec.key
        if got["null_core_fraction"] is not None:
            assert got["null_core_fraction"] == ref["null"], spec.key
        checked += 1
    assert checked > 0
