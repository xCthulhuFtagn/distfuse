"""Предобработка: таблица событий → панель или широкая таблица «канал__период», преобразования рядов."""
from .panel import PanelPreprocessor, aggregate_panel, check_panel
from .series import SERIES_METHODS, SeriesTransformer
from .wide import PanelToWide, as_panel, from_wide, to_wide

__all__ = ["PanelPreprocessor", "PanelToWide", "SERIES_METHODS", "SeriesTransformer", "aggregate_panel", "as_panel", "check_panel",
           "from_wide", "to_wide"]
