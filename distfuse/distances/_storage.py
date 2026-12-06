"""Матрицы N×N на диске.

Матрица расстояний при N = 20 000 весит 1.6 GB (float32), а на один набор их нужно несколько. Поэтому все большие
матрицы — ``np.memmap`` во временной папке, и обрабатываются они блоками по 128–256 строк. Папка своя у каждого
вызова ``fit`` и удаляется по его окончании.
"""
import gc
import itertools
import mmap
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np


class Scratch:
    """Временная папка для матриц одного вызова ``fit``. Используется как контекстный менеджер."""

    def __init__(self, directory=None, n=0, copies=8):
        self._owner = tempfile.TemporaryDirectory(prefix="distfuse_", dir=directory)
        self.path = Path(self._owner.name)
        self._counter = itertools.count()
        need = copies * n * n * 8
        free = shutil.disk_usage(self.path).free
        if need > free:
            warnings.warn(f"Для N = {n} может не хватить диска во временной папке {self.path}: нужно около "
                          f"{need / 1024**3:.1f} GiB, свободно {free / 1024**3:.1f} GiB. Задайте scratch_dir.",
                          RuntimeWarning, stacklevel=3)

    def newmap(self, name, n, dtype=np.float32):
        path = self.path / f"{next(self._counter):05d}_{name}.dat"
        return np.memmap(path, mode="w+", dtype=dtype, shape=(n, n))

    def zeros(self, name, n, dtype):
        out = self.newmap(name, n, dtype)
        out[:] = 0
        return out

    def close(self):
        gc.collect()
        self._owner.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def release(a, remove=False):
    """Закрыть матрицу на диске (и удалить файл)."""
    if isinstance(a, np.memmap):
        path = Path(a.filename)
        a.flush()
        a._mmap.close()
        if remove:
            path.unlink(missing_ok=True)
    gc.collect()


def evict(a):
    """Сбросить страницы матрицы из памяти: она остаётся на диске, память освобождается."""
    if isinstance(a, np.memmap):
        a.flush()
        try:
            a._mmap.madvise(mmap.MADV_DONTNEED)
        except (AttributeError, OSError):
            pass


def accumulate(out, part, weight):
    """out += weight · part, блоками."""
    w = part.dtype.type(weight)
    for s in range(0, len(out), 256):
        out[s:s + 256] += np.asarray(part[s:s + 256]) * w
    if isinstance(out, np.memmap):
        out.flush()


def symmetrize(out):
    """(A + Aᵀ) / 2 и нули на диагонали, блоками."""
    n = len(out)
    for a in range(0, n, 256):
        for b in range(a, n, 256):
            v = (out[a:a + 256, b:b + 256] + out[b:b + 256, a:a + 256].T) / 2
            out[a:a + 256, b:b + 256] = v
            out[b:b + 256, a:a + 256] = v.T
    np.fill_diagonal(out, 0)
    if isinstance(out, np.memmap):
        out.flush()
