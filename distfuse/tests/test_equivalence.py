"""Метки шести вариантов двух кластеризаторов (DistLagFuse, DistLabelLagFuse) совпадают с ноутбуками combinations.ipynb / combination_promo.ipynb (протокол v2)
побитово. Эталон — sha256 меток из кэша ноутбуков (reference_labels.json), поэтому кэш для тестов не нужен.

Наборы покрывают все пути кода: один и много каналов, D = 8 с посторонними каналами, N = 3840 и N = 8800,
длины 250 и 2000 (допуск сдвига 5 и 40). HIST-2D (N = 8800) идёт несколько минут; он запускается, только если
задана переменная окружения DISTFUSE_SLOW=1.

Все модели здесь — с ``preprocess="legacy"`` у Spearman и scattering: в ноутбуках ряд с отрицательным 80-м
процентилем делился на этот процентиль и переворачивался, а в синтетических наборах такие ряды есть (2–4%). По
умолчанию в пакете переворота нет, поэтому эталон воспроизводится только старой предобработкой. Эталон не
пересчитывается из пакета: тест проверяет совпадение с ноутбуками, а не пакета с самим собой.

Вариант «+сдвиг1» — Spearman с допуском сдвига в общей матрице stage 1; правило фона в ноутбуках голосовало по
матрицам каналов без сдвига, отсюда ``background_distance``.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from distfuse import DistLabelLagFuse, DistLagFuse
from distfuse.datasets import synthetic as S
from distfuse.distances import FusedDistance, OrdinalDistance, ScatteringDistance, SpearmanDistance

REFERENCE = json.loads((Path(__file__).parent / "reference_labels.json").read_text())
SLOW = {"HIST-2D/123"}


def legacy(lag=None):
    """Смесь stage 1 ноутбуков: Spearman (со сдвигом при lag), scattering и ordinal 1 : 2 : 1, старая предобработка."""
    return FusedDistance([("sp", SpearmanDistance(lag=lag, preprocess="legacy")),
                          ("sc", ScatteringDistance(preprocess="legacy")),
                          ("ord", OrdinalDistance())])


ESTIMATORS = {
    "DistLagFuse+O · фон LR": lambda: DistLagFuse(distance=legacy()),
    "DistLagFuse+O · фон L": lambda: DistLagFuse(distance=legacy(), background_rule="L"),
    "DistLagFuse+O": lambda: DistLagFuse(distance=legacy(), background_rule=None),
    "DistLagFuse+O+сдвиг1 · фон LR": lambda: DistLagFuse(distance=legacy("auto"), background_distance=legacy()),
    "DistLagFuse+O+сдвиг1": lambda: DistLagFuse(distance=legacy("auto"), background_rule=None),
    "DistLabelLagFuse+O": lambda: DistLabelLagFuse(distance=legacy()),
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def make(job):
    if job[0] == "HIST":
        return S.make_hist(job[1], job[2])
    sweep, scenario, d, n_per_class, seed, length = job
    if sweep == "T":
        x, y = S.make_scaling(d, scenario, seed, n_per_class, scale=4)
        return S.aggregate(x, length), y
    return S.make_scaling(d, scenario, seed, n_per_class)


_DATA = {}


def data(name):
    if name not in _DATA:
        _DATA[name] = make(REFERENCE[name]["job"])
    return _DATA[name]


def sets():
    for name in REFERENCE:
        marks = [pytest.mark.skipif(not os.environ.get("DISTFUSE_SLOW"), reason="DISTFUSE_SLOW=1")] if name in SLOW else []
        yield pytest.param(name, marks=marks, id=name)


@pytest.mark.parametrize("name", list(sets()))
def test_generator_matches_notebook(name):
    x, y = data(name)
    assert digest(x) == REFERENCE[name]["x"]
    assert digest(np.asarray(y, dtype=np.int64)) == REFERENCE[name]["y"]


@pytest.mark.parametrize("variant", list(ESTIMATORS))
@pytest.mark.parametrize("name", list(sets()))
def test_labels_match_notebook(name, variant):
    x, _ = data(name)
    est = ESTIMATORS[variant]().fit(x)
    expected = REFERENCE[name]["variants"][variant]
    assert est.variant_name_ == variant
    assert digest(est.partition_) == expected["labels"], "разбиение отличается от ноутбука"
    assert digest(est.labels_) == expected["three_valued"], "фон / воздержание отличаются от ноутбука"
    assert est.n_clusters_ == expected["n_clusters"]
