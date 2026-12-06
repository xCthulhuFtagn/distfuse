"""Синтетические наборы, на которых проверялись все версии DistFuse."""
from . import synthetic
from .synthetic import make_hist, make_scaling

__all__ = ["make_hist", "make_scaling", "synthetic"]
