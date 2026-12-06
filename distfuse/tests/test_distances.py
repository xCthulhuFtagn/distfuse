"""DistanceMatrices и PanelDistances: матрицы отдельным шагом дают те же метки, что встроенный путь; общая
матрица побитово та же, что до разбивки пакета на подмодули."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline

from distfuse import DistLabelLagFuse, DistLagFuse
from distfuse.datasets import synthetic as S
from distfuse.distances import (DistanceMatrices, FusedDistance, OrdinalDistance, PanelDistances, ScatteringDistance,
                                SpearmanDistance)
from distfuse.distances._storage import Scratch
from distfuse.distances.channels import as_channel_distance
from distfuse.distances.matrices import build_matrices
from distfuse.tests.test_equivalence import REFERENCE, data, digest, legacy

MATRICES = json.loads((Path(__file__).parent / "reference_matrices.json").read_text())
CASES = {
    "DistLagFuse+O · фон LR": (lambda: DistLagFuse(distance="precomputed"), dict(views=True)),
    "DistLagFuse+O+сдвиг1 · фон LR": (lambda: DistLagFuse(distance="precomputed"),
                                      dict(distance=legacy("auto"), background_distance=legacy(), views=True)),
    "DistLabelLagFuse+O": (lambda: DistLabelLagFuse(distance="precomputed"), dict(fused=False, views=True)),
}


@pytest.mark.parametrize("variant", list(CASES))
def test_pipeline_matches_notebook(variant):
    """shared D = 2: метки через DistanceMatrices совпадают с эталоном ноутбука побитово, и одни и те же матрицы
    можно отдать кластеризатору дважды."""
    name = "shared D=2/202609701"
    x, _ = data(name)
    make, params = CASES[variant]
    params = {"distance": legacy(), **params}
    with DistanceMatrices(**params).transform(x) as dist:
        est = make().fit(dist)
        again = make().fit(dist)                    # те же матрицы второй раз: они не меняются и не удаляются
    expected = REFERENCE[name]["variants"][variant]
    assert digest(est.partition_) == expected["labels"]
    assert digest(est.labels_) == expected["three_valued"]
    assert np.array_equal(again.labels_, est.labels_)


@pytest.mark.parametrize("key", list(MATRICES))
def test_fused_matrix_bits(key):
    """Общая матрица при D = 3 и 5 и «неудобных» весах — та же, что считал код 0.2.0 (сверка с прежним пакетом, не с
    ноутбуками). Эталонные наборы ноутбуков (D = 1, 2, 8, веса 1:2:1, сумма весов 4) неверную формулу веса не
    замечают: делить на 4·D и на 4, потом на D — одно и то же при этих D."""
    case = MATRICES[key]
    seed, npc = (7, 10) if case["D"] == 3 else (11, 6)
    x, _ = S.make_scaling(case["D"], case["scenario"], seed, n_per_class=npc)
    x = np.ascontiguousarray(x, dtype=np.float32)
    fused = FusedDistance([("sp", SpearmanDistance(lag="auto" if case["shift"] else None)), ("sc", ScatteringDistance()),
                           ("ord", OrdinalDistance())], weights=dict(zip(("sp", "sc", "ord"), case["weights"])))
    with Scratch(n=len(x)) as scratch, threadpool_limits(1):        # эталон снят с BLAS в один поток
        matrix, _, _, _ = build_matrices(x, scratch, 10000, as_channel_distance(fused).resolve(case["D"]).fused_plan())
        assert hashlib.sha256(np.array(matrix).view(np.uint8)).hexdigest() == case["sha256"]


@pytest.fixture(scope="module")
def small():
    return S.make_scaling(2, "shared", 7, n_per_class=20)


def test_pipeline_and_custom_weights(small):
    x, _ = small
    params = dict(min_cluster_size=15, min_samples=5, background_rule=None)
    spearman = FusedDistance(weights={"sc": 0, "ord": 0})
    pipe = make_pipeline(DistanceMatrices(spearman), DistLagFuse(distance="precomputed", **params))
    labels = pipe.fit_predict(x)
    direct = DistLagFuse(distance=spearman, **params).fit(x)
    assert np.array_equal(labels, direct.labels_)
    pipe.set_output(transform="pandas")             # шаг с не-табличным выходом не мешает set_output пайплайна
    assert np.array_equal(pipe.fit_predict(x), labels)


def test_lifecycle_and_checks(small):
    x, _ = small
    dist = DistanceMatrices().transform(x)
    assert isinstance(dist, PanelDistances) and dist.views is None and dist.fused is not None
    folder = dist.directory
    assert folder.exists() and any(folder.iterdir())
    with pytest.raises(ValueError, match="views=True"):
        DistLagFuse(distance="precomputed", min_cluster_size=15, min_samples=5).fit(dist)   # правилу фона нужны записи
    with pytest.raises(ValueError, match="views=True"):
        DistLabelLagFuse(distance="precomputed").fit(dist)
    dist.close()
    assert dist.closed and not folder.exists()
    with pytest.raises(ValueError, match="закрыт"):
        DistLagFuse(distance="precomputed", background_rule=None).fit(dist)
    with pytest.raises(ValueError):
        DistanceMatrices(fused=False).transform(x)


def test_pickle_and_pipeline_memory(small, tmp_path):
    """PanelDistances переживает pickle (кэш Pipeline(memory=...)): матрицы копируются в память."""
    x, _ = small
    params = dict(min_cluster_size=15, min_samples=5, background_rule=None)
    with DistanceMatrices().transform(x) as dist:
        copy = pickle.loads(pickle.dumps(dist))
        assert not copy.closed and copy.directory is None
        a = DistLagFuse(distance="precomputed", **params).fit(dist)
        b = DistLagFuse(distance="precomputed", **params).fit(copy)
    assert np.array_equal(a.labels_, b.labels_)
    pipe = make_pipeline(DistanceMatrices(), DistLagFuse(distance="precomputed", **params), memory=str(tmp_path))
    first = pipe.fit_predict(x)
    second = pipe.fit_predict(x)                    # второй раз матрицы берутся из кэша
    assert np.array_equal(first, second) and np.array_equal(first, a.labels_)


def test_noise_assign_on_distances(small):
    x, _ = small
    with DistanceMatrices(fused=False, views=True).transform(x) as dist:
        est = DistLabelLagFuse(distance="precomputed", min_cluster_size=15, min_samples=5, noise="assign").fit(dist)
    direct = DistLabelLagFuse(min_cluster_size=15, min_samples=5, noise="assign").fit(x)
    assert (est.labels_ >= 0).all()
    assert np.array_equal(est.labels_, direct.labels_)
