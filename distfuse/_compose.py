"""Именованные списки вложенных объектов с параметрами вида «имя__параметр», как у ``Pipeline`` и ``FeatureUnion``.

Код повторяет приватный ``sklearn.utils.metaestimators._BaseComposition``: он не входит в публичный API sklearn и может
поменяться без предупреждения, поэтому здесь своя копия.
"""
from contextlib import suppress

from sklearn.base import BaseEstimator


class NamedComposition(BaseEstimator):
    """Основа для объектов со списком ``[(имя, объект), ...]`` в атрибуте ``_items_attr``.

    ``get_params(deep=True)`` добавляет к параметрам сами объекты по именам и их параметры с префиксом
    «имя__»; ``set_params(имя=объект)`` заменяет объект в списке, ``set_params(имя__параметр=...)`` меняет его
    параметр."""

    _items_attr = None
    _params_attr = None             # параметр конструктора со списком, если он не совпадает с _items_attr

    def get_params(self, deep=True):
        out = super().get_params(deep=deep)
        if not deep:
            return out
        try:
            items = list(getattr(self, self._items_attr))
            out.update(items)
        except (TypeError, ValueError):          # None или неверный формат: вложенных параметров нет
            return out
        for name, item in items:
            if hasattr(item, "get_params"):
                for key, value in item.get_params(deep=True).items():
                    out[f"{name}__{key}"] = value
        return out

    def set_params(self, **params):
        attr = self._items_attr
        for key in {attr, self._params_attr or attr}:
            if key in params:                    # сначала весь список, потом его элементы
                setattr(self, key, params.pop(key))
        items = getattr(self, attr)
        if isinstance(items, (list, tuple)) and items:
            with suppress(TypeError):
                names, _ = zip(*items)
                for name in list(params):
                    if "__" not in name and name in names:
                        self._replace_item(name, params.pop(name))
        super().set_params(**params)
        return self

    def _replace_item(self, name, value):
        items = list(getattr(self, self._items_attr))
        for i, (item_name, _) in enumerate(items):
            if item_name == name:
                items[i] = (name, value)
                break
        setattr(self, self._items_attr, items)

    def _validate_names(self, names):
        names = list(names)
        if len(set(names)) != len(names):
            raise ValueError(f"Имена повторяются: {names}")
        clash = sorted(set(names) & set(super().get_params(deep=False)))
        if clash:
            raise ValueError(f"Имена совпадают с параметрами конструктора: {clash}")
        bad = [name for name in names if "__" in name]
        if bad:
            raise ValueError(f"Имена не должны содержать «__»: {bad}")
