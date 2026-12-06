"""Метрики для трёхзначных меток (k ≥ 0 — класс, −1 — фон, −2 — воздержание).

Истинные метки ``y``: целые ≥ 0 — классы, −1 — истинный фон. Для реальных данных с метаданными (строки,
категории, пропуски) используйте ``encode_labels``: пропуск — не фон, а «метки нет», такие объекты исключаются.
Если в ``y`` нет фона, метрики фона не определены и в ``evaluate`` возвращаются как None.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


def encode_labels(values):
    """Метаданные → (целые коды ≥ 0, маска объектов, у которых метка есть)."""
    series = pd.Series(values)
    mask = series.notna().to_numpy()
    codes = np.full(len(series), -1, dtype=np.int64)
    codes[mask] = pd.factorize(series[mask])[0]
    return codes, mask


def singletonize(labels, mask):
    """Каждый объект из mask получает собственную метку («кластер из одного»)."""
    out = np.asarray(labels, dtype=np.int64).copy()
    start = (out.max() + 1) if len(out) else 0
    out[mask] = start + np.arange(int(mask.sum()))
    return out


def ari_all(y, labels):
    """Главная метрика ноутбуков: ARI по всем объектам; каждый неназначенный объект и каждый истинный фон —
    кластер из одного. Фон, сваленный в одну кучу, — не награда, а штраф."""
    y, labels = np.asarray(y), np.asarray(labels)
    return adjusted_rand_score(singletonize(y, y < 0), singletonize(labels, labels < 0))


def ari_signal(y, labels):
    """То же только на истинных сигналах (y ≥ 0)."""
    y, labels = np.asarray(y), np.asarray(labels)
    signal = y >= 0
    ls = labels[signal]
    return adjusted_rand_score(y[signal], singletonize(ls, ls < 0)) if signal.sum() > 1 else np.nan


def ari_strict(y, labels):
    """Классический ARI: все неназначенные — один кластер, весь истинный фон — один кластер."""
    y, labels = np.asarray(y), np.asarray(labels)
    return adjusted_rand_score(y, np.where(labels < 0, -1, labels))


def _pairs(counts):
    counts = np.asarray(counts, dtype=np.float64)
    return float((counts * (counts - 1) / 2).sum())


def pair_f1(y, labels):
    """Попарный F1 по всем объектам: «вместе» в истине — два сигнала одного класса, «вместе» в ответе — одна
    метка k ≥ 0 (фон в классе тоже образует пары); неназначенный объект — ни с кем."""
    y, labels = np.asarray(y), np.asarray(labels)
    signal, assigned = y >= 0, labels >= 0
    both = signal & assigned
    tp = _pairs(np.unique(np.stack([y[both], labels[both]]), axis=1, return_counts=True)[1]) if both.any() else 0.0
    predicted = _pairs(np.unique(labels[assigned], return_counts=True)[1])
    true = _pairs(np.unique(y[signal], return_counts=True)[1])
    p, r = tp / max(predicted, 1.0), tp / max(true, 1.0)
    return 2 * p * r / (p + r) if p + r else 0.0


def background_f1(y, labels):
    """F1 заявлений «это фон» (метка −1) против истинного фона. Воздержание (−2) — не заявление."""
    y, labels = np.asarray(y), np.asarray(labels)
    claims, background = labels == -1, y < 0
    tp = int((background & claims).sum())
    fp = int((~background & claims).sum())
    fn = int((background & ~claims).sum())
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan


def evaluate(y, labels, mask=None):
    """Сводка метрик. ``mask`` — какие объекты учитывать (например, у которых есть метка)."""
    y, labels = np.asarray(y), np.asarray(labels)
    if mask is not None:
        y, labels = y[mask], labels[mask]
    has_background = bool((y < 0).any())
    signal = y >= 0
    out = dict(n=len(y), n_clusters=int(np.unique(labels[labels >= 0]).size),
               ari_all=ari_all(y, labels), ari_strict=ari_strict(y, labels), pair_f1=pair_f1(y, labels),
               coverage=float((labels[signal] >= 0).mean()) if signal.any() else np.nan,
               background_share=float((labels == -1).mean()), abstain_share=float((labels == -2).mean()))
    if has_background:
        out.update(ari_signal=ari_signal(y, labels), background_f1=background_f1(y, labels),
                   background_leak=float((labels[~signal] >= 0).mean()))
    else:
        out.update(ari_signal=None, background_f1=None, background_leak=None)
    return out
