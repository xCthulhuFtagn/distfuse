"""Источник отказа и правило фона.

Неназначенный объект бывает двух видов, и метрики фона их различают:
    −1 — «это фон» (положительное утверждение);
    −2 — «не знаю, к какому классу» (воздержание).
Чтобы отличать одно от другого, у каждого неназначенного объекта хранится источник отказа:
    S1 — шум stage 1 (не попал ни в одну плотную группу)                                     → −1
    S3 — группа stage 1 есть, но в stage 2 объект не набрал голосов при дораздаче              → −2
    C1 — DistLabelLagFuse: шум stage 1 в каждой записи                                          → −1
    CX — DistLabelLagFuse: прочие отказы (кортеж не поддержан или ошибка достройки велика)     → −2
    N1 — правило фона L: все записи по отдельности считают объект шумом                        → −1
    N2 — правило фона R: шум общей матрицы, который записи фоном не подтверждают               → −2
Запись (взгляд) — строка ``ChannelDistance``; по умолчанию каждая запись — один канал.
"""
import numpy as np

from ._stage2 import assemble_groups

BACKGROUND_CLAIMS = ("S1", "C1", "N1")      # источники, означающие «это фон»
SOURCES = ("S1", "S3", "C1", "CX", "N1", "N2")
BACKGROUND, ABSTAIN = -1, -2


def structure_buckets(n, prepared):
    """Корзина объекта по структуре stage 1 + 2: S1 (шум stage 1), S2 (группа без принятого разбиения),
    S3 (группа разбита, объект не ядро), core (ядро)."""
    bucket = np.full(n, "S1", dtype=object)
    for p in prepared:
        g = p["g"]
        if not p["reliable"]:
            bucket[g] = "S2"
        else:
            bucket[g] = "core"
            bucket[g[p["sub0"] == -1]] = "S3"
    return bucket


def unassigned_source(bucket, labels):
    """Источник отказа (S1 или S3) у каждого неназначенного объекта; '' у назначенных."""
    labels = np.asarray(labels)
    source = np.full(len(labels), "", dtype=object)
    unassigned = labels < 0
    source[unassigned] = bucket[unassigned]
    stray = unassigned & ~np.isin(source, SOURCES)
    if stray.any():
        raise AssertionError(f"{int(stray.sum())} неназначенных объектов без источника S1/S3")
    return source


def labelled(prepared, n, conf):
    """Метки DistFuse и источник каждого отказа."""
    labels = assemble_groups(prepared, n, conf)
    return labels, unassigned_source(structure_buckets(n, prepared), labels)


def three_valued(labels, source):
    """k ≥ 0 — класс, −1 — заявлен фоном, −2 — воздержание."""
    out = np.asarray(labels, dtype=np.int64).copy()
    unassigned = out < 0
    out[unassigned & ~np.isin(source, BACKGROUND_CLAIMS)] = ABSTAIN
    return out


def background_rule(labels, source, unanimous, rule):
    """Правило фона поверх меток общей матрицы. unanimous — объект шум stage 1 в КАЖДОЙ записи по отдельности.
    L: объект не шум stage 1 (в классе или воздержание), но записи единогласно считают его фоном → −1 (N1).
    R: объект — шум stage 1, но записи фоном его не считают → воздержание (N2). Метка −1 при этом остаётся,
       поэтому R меняет только то, что названо фоном (F1 фона), а не разбиение (ARI)."""
    lab, src = np.array(labels, dtype=np.int64, copy=True), np.array(source, dtype=object, copy=True)
    if rule in ("L", "LR"):
        m = unanimous & (src != "S1")
        lab[m], src[m] = -1, "N1"
    if rule in ("R", "LR"):
        src[(lab < 0) & (src == "S1") & ~unanimous] = "N2"
    return lab, src


def assign_unlabelled(distance, labels, k=15):
    """Режим ``noise="assign"``: каждый объект без класса получает класс большинства среди ``k`` ближайших объектов
    с классом по матрице ``distance`` (при равенстве голосов — меньший номер). Для данных, где фона нет и класс
    нужен каждому объекту."""
    labels = np.asarray(labels, dtype=np.int64)
    assigned = np.flatnonzero(labels >= 0)
    todo = np.flatnonzero(labels < 0)
    out = labels.copy()
    if not len(assigned) or not len(todo):
        return out
    k = min(k, len(assigned))
    for start in range(0, len(todo), 256):
        rows = todo[start:start + 256]
        block = np.asarray(distance[rows], dtype=np.float64)[:, assigned]
        nearest = np.argpartition(block, k - 1, axis=1)[:, :k]
        for row, votes in zip(rows, labels[assigned][nearest]):
            values, counts = np.unique(votes, return_counts=True)
            out[row] = values[counts.argmax()]
    return out
