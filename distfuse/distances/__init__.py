"""Расстояния между рядами и матрицы расстояний.

Три уровня, каждый следующий нужен, только если нужен:

    SpearmanDistance, ScatteringDistance, OrdinalDistance, свой BaseDistance   одно расстояние на одном канале
    FusedDistance([...], weights={...})                                        смесь расстояний на одном канале
    ChannelDistance([(имя, расстояние, каналы), ...], weights={канал: вес})     своё расстояние на своих каналах

Кластеризаторы принимают любой уровень в ``distance=``: расстояние одного канала применяется к каждому каналу.
``DistanceMatrices`` строит матрицы отдельным шагом (``PanelDistances``) для нескольких кластеризаторов.
"""
from .base import BaseDistance
from .channels import ChannelDistance, channel_selector
from .fused import DEFAULT_WEIGHTS, FusedDistance, default_components
from .matrices import DistanceMatrices, PanelDistances
from .ordinal import OrdinalDistance
from .scattering import ScatteringDistance
from .spearman import SpearmanDistance

__all__ = ["BaseDistance", "ChannelDistance", "DEFAULT_WEIGHTS", "DistanceMatrices", "FusedDistance",
           "OrdinalDistance", "PanelDistances", "ScatteringDistance", "SpearmanDistance", "channel_selector",
           "default_components"]
