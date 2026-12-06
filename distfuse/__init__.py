"""distfuse — кластеризация панелей временных рядов с фоном, в стиле scikit-learn.

    from distfuse import DistLagFuse, DistLabelLagFuse
    labels = DistLagFuse().fit_predict(X)     # X: (n_objects, n_timestamps[, n_channels]) или таблица «канал__период»

``labels``: k ≥ 0 — класс, −1 — фон, −2 — воздержание. Подмодули:

    distfuse.preprocessing   PanelPreprocessor, SeriesTransformer, широкая таблица «канал__период»
    distfuse.distances       расстояния: SpearmanDistance, ScatteringDistance, OrdinalDistance, свой BaseDistance,
                             FusedDistance (смесь на канале), ChannelDistance (по каналам), DistanceMatrices
    distfuse.cluster         DistLagFuse, DistLabelLagFuse
    distfuse.features        признаки для ColumnTransformer: DistanceFeatures, ScatteringFeatures, OrdinalFeatures
    distfuse.metrics         ARI, F1 фона и сводка evaluate
    distfuse.datasets        синтетика из ноутбуков

Подробности и примеры — в ``distfuse/README.md``.
"""
from .cluster import BaseDistFuse, DistLabelLagFuse, DistLagFuse, variant_name
from .distances import (BaseDistance, ChannelDistance, DistanceMatrices, FusedDistance, OrdinalDistance,
                        PanelDistances, ScatteringDistance, SpearmanDistance, channel_selector, default_components)
from .features import DistanceFeatures, OrdinalFeatures, ScatteringFeatures
from .metrics import encode_labels, evaluate
from .preprocessing import PanelPreprocessor, PanelToWide, SeriesTransformer, aggregate_panel, check_panel, \
    from_wide, to_wide

__all__ = ["BaseDistFuse", "BaseDistance", "ChannelDistance", "DistLabelLagFuse", "DistLagFuse", "DistanceFeatures",
           "DistanceMatrices", "FusedDistance", "OrdinalDistance", "OrdinalFeatures", "PanelDistances",
           "PanelPreprocessor", "PanelToWide", "ScatteringDistance", "ScatteringFeatures", "SeriesTransformer",
           "SpearmanDistance", "aggregate_panel", "channel_selector", "check_panel", "default_components",
           "encode_labels", "evaluate", "from_wide", "to_wide", "variant_name"]
__version__ = "0.4.1"
