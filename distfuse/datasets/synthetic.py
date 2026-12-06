"""Синтетика, на которой проверялись все версии DistFuse (генератор v3 из ноутбуков, ни одна константа не изменена).

Сигнал: одна из 5 форм (mono_up, mono_down, seasonal, burst, regime) × 4 варианта. Вариант — фаза мелкой ряби или
положение событий, а не масштаб. Каждый объект искажается: масштаб ×0.1…10, сдвиг во времени (jitter) до ±10
отсчётов, мультипликативный шум, спайки, «мёртвые зоны», линейный тренд. Фон — случайный полиномиальный тренд +
несколько случайных гармоник + шум, не белый шум.

В ноутбуках генератор пользовался глобальным ГСЧ numpy. Здесь тот же поток чисел берётся из собственного
``RandomState`` с тем же seed, поэтому наборы совпадают с ноутбуками побитово, а глобальное состояние numpy не
меняется.
"""
import itertools

import numpy as np

T = 500
N_TYPES, N_VARIANTS = 5, 4
HIST_SPECS = {1: (200, 800), 2: (80, 800), 3: (36, 2000)}     # HIST-D: (объектов на класс, фоновых объектов)
PHASES = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
TYPE_NAMES = ["mono_up", "mono_down", "seasonal", "burst", "regime"]
BURST_EVENTS = [(80, 220, 400, 1.0, 0.7, 1.3), (100, 380, -1, 1.2, 1.3, 0.0),
                (150, 240, 330, 1.0, 0.8, 1.2), (60, 140, 430, 1.0, 0.6, 1.5)]
REGIME_SWITCHES = [(180, 370), (130, 320), (230, 420), (100, 280)]


def _time_axis(scale):
    length = T * scale
    return np.arange(length, dtype=float), float(length)


def mono_up(variant, scale=1):
    t, L = _time_axis(scale)
    ph = PHASES[variant]
    return (0.3 * np.exp(1.5 * t / L)
            + 0.2 * np.sin(2 * np.pi * t / (80 * scale) + ph) * (1 + t / L)
            + 0.1 * np.sin(2 * np.pi * t / (13 * scale) + 1.3 * ph))


def mono_down(variant, scale=1):
    t, L = _time_axis(scale)
    ph = PHASES[variant]
    return (0.3 * np.exp(1.5 * (1 - t / L))
            + 0.2 * np.sin(2 * np.pi * t / (70 * scale) + ph) * (2 - t / L)
            + 0.1 * np.sin(2 * np.pi * t / (11 * scale) + 1.3 * ph))


def seasonal(variant, scale=1):
    t, L = _time_axis(scale)
    ph = PHASES[variant]
    return (1.0 + 0.6 * np.sin(2 * np.pi * t / (52 * scale) + ph)
            + 0.25 * np.sin(2 * np.pi * t / (26 * scale) + 0.7 * ph)
            + 0.15 * np.sin(2 * np.pi * t / (4.3 * scale)) + 0.3 * t / L)


def burst(variant, scale=1):
    t, _ = _time_axis(scale)
    p1, p2, p3, a1, a2, a3 = BURST_EVENTS[variant]
    return (0.2 + a1 * np.exp(-0.5 * ((t - p1 * scale) / (22 * scale)) ** 2)
            + a2 * np.exp(-0.5 * ((t - p2 * scale) / (30 * scale)) ** 2)
            + a3 * np.exp(-0.5 * ((t - p3 * scale) / (18 * scale)) ** 2)
            + 0.1 * np.sin(2 * np.pi * t / (10 * scale)))


def regime(variant, scale=1):
    t, _ = _time_axis(scale)
    t1, t2 = REGIME_SWITCHES[variant]
    r1 = 0.5 + 0.3 * np.sin(2 * np.pi * t / (30 * scale))
    r2 = 1.2 + 0.5 * np.sin(2 * np.pi * t / (15 * scale))
    r3 = 0.8 + 0.2 * np.sin(2 * np.pi * t / (45 * scale))
    s1 = 1 / (1 + np.exp(-(0.1 / scale) * (t - t1 * scale)))
    s2 = 1 / (1 + np.exp(-(0.1 / scale) * (t - t2 * scale)))
    return r1 * (1 - s1) + r2 * s1 * (1 - s2) + r3 * s2


SHAPES = [mono_up, mono_down, seasonal, burst, regime]


def noisy(base, rs, scale=1, noise_level=0.2, jitter=1.0):
    """Один объект класса: чистая форма ``base`` со всеми искажениями; ``rs`` — RandomState."""
    length = len(base)
    amp = np.exp(rs.uniform(np.log(0.1), np.log(10.0)))
    shift = int(round(rs.randint(-10 * scale, 10 * scale + 1) * jitter))
    s = amp * np.roll(base, shift)
    s = s * rs.lognormal(0, noise_level, length)
    s = s + rs.randn(length) * 0.05 * amp
    n_spikes = rs.binomial(length, 0.05)
    if n_spikes > 0:
        spike_idx = rs.choice(length, n_spikes, replace=False)
        s[spike_idx] += rs.choice([-1, 1], n_spikes) * rs.uniform(1, 3, n_spikes) * amp * 0.5
    for _ in range(rs.randint(0, 3)):
        start = rs.randint(0, length - 20 * scale)
        width = rs.randint(5 * scale, 20 * scale + 1)
        s[start:start + width] *= rs.uniform(0, 0.05)
    return s * (1 + rs.uniform(-0.3, 0.3) * np.linspace(-0.5, 0.5, length))


def background(rs, scale=1):
    """Фоновый объект: полиномиальный тренд + 1–4 случайные гармоники + шум."""
    t, _ = _time_axis(scale)
    length = len(t)
    amp = np.exp(rs.uniform(np.log(0.1), np.log(10.0)))
    coefficients = rs.randn(rs.randint(1, 4) + 1) * 0.5
    trend = np.polyval(coefficients, np.linspace(-1, 1, length))
    season = np.zeros(length)
    for _ in range(rs.randint(1, 5)):
        season += rs.uniform(0.1, 0.8) * np.sin(
            2 * np.pi * t / rs.uniform(5 * scale, 200 * scale) + rs.uniform(0, 2 * np.pi))
    return amp * (trend + season + rs.randn(length) * 0.3)


def hist_class_id(variant, types):
    """Класс HIST = (кортеж форм по каналам, общий вариант): variant · 5^D + номер кортежа."""
    D = len(types)
    return variant * N_TYPES ** D + sum(t * N_TYPES ** (D - 1 - d) for d, t in enumerate(types))


def make_hist(D, seed, jitter=1.0):
    """HIST-D: все 5^D кортежей форм × 4 варианта, плюс фон (метка −1). Классов 20 / 100 / 500 при D = 1 / 2 / 3.
    Возвращает (x float32 (N, 500, D), y)."""
    n_per_class, n_background = HIST_SPECS[D]
    rs = np.random.RandomState(seed)
    data, labels = [], []
    for variant in range(N_VARIANTS):
        for types in itertools.product(range(N_TYPES), repeat=D):
            for _ in range(n_per_class):
                data.append(np.column_stack([noisy(SHAPES[t](variant), rs, jitter=jitter) for t in types]))
                labels.append(hist_class_id(variant, types))
    for _ in range(n_background):
        data.append(np.column_stack([background(rs) for _ in range(D)]))
        labels.append(-1)
    data, labels = np.array(data, dtype=np.float32), np.array(labels)
    order = rs.permutation(len(data))
    return data[order], labels[order]


def make_scaling(d, scenario, seed, n_per_class=40, scale=1):
    """Наборы scaling: 20 классов по n_per_class объектов + 4·n_per_class фоновых, d каналов, длина 500·scale.
    shared — класс виден в каждом канале; distractor — только в канале 0, остальные каналы случайны."""
    y = np.r_[np.repeat(np.arange(20), n_per_class), np.full(4 * n_per_class, -1)]
    x = np.empty((len(y), T * scale, d), np.float32)
    for channel in range(d):
        rs = np.random.RandomState(seed + 1009 * channel)
        for i, label in enumerate(y):
            if label < 0:
                x[i, :, channel] = background(rs, scale)
                continue
            typ, variant = divmod(int(label), N_VARIANTS)
            if scenario == "distractor" and channel > 0:
                typ, variant = rs.randint(5), rs.randint(4)
            else:
                typ = (typ + channel) % N_TYPES
            x[i, :, channel] = noisy(SHAPES[typ](variant, scale), rs, scale)
    order = np.random.default_rng(seed + 991).permutation(len(y))
    return x[order], y[order]


def aggregate(x, length):
    """Суммы по блокам: ряд мелкой сетки → ряд длины ``length`` (как в T-sweep ноутбуков)."""
    n, fine, d = x.shape
    return x.reshape(n, length, fine // length, d).sum(axis=2, dtype=np.float64).astype(np.float32)
