"""Признаки из рядов для обычных моделей sklearn: шаги ``ColumnTransformer`` на широкой таблице «канал__период».

Кластеризаторы работают на одном наборе: матрицы считаются между его объектами. Признаки — наоборот: ``fit`` на
обучающих строках, ``transform`` на любых, выход — таблица (n, k) с именами колонок.

    from sklearn.compose import ColumnTransformer, make_column_selector as cols
    features = ColumnTransformer([
        ("ch_a_sc",  ScatteringFeatures(),                cols(pattern=r"^ch_a__")),
        ("ch_a_ord", OrdinalFeatures(lags=(1, 4, 13)),    cols(pattern=r"^ch_a__")),
        ("signals",  DistanceFeatures(references=32),     cols(pattern=r"^(?:ch_a|ch_b)__")),
    ]).set_output(transform="pandas")

    ScatteringFeatures   коэффициенты scattering каждого канала (z-норма по обучающим строкам)
    OrdinalFeatures      частоты порядковых паттернов каждого канала
    DistanceFeatures     расстояния до опорных рядов: медоидов обучающих строк, представителей классов или
                         заданных рядов — клиентов из таблицы (wide.loc[["c42"]]) и эталонных форм ({"рост": ряд})
"""
from .embeddings import OrdinalFeatures, ScatteringFeatures
from .reference import DistanceFeatures

__all__ = ["DistanceFeatures", "OrdinalFeatures", "ScatteringFeatures"]
