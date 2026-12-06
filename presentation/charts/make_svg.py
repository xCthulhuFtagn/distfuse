"""Графики синтетики для презентации: SVG без <text>, цвета палитры колоды. Данные — из distfuse.datasets.synthetic.

Запуск: python presentation/charts/make_svg.py (нужен установленный distfuse). Файлы пишутся в charts/svg/ и вставлены
в слайды project/slides/scale.html, synth-look.html и shift.html, а chan_*, arrow и stage_* — в схемы
variant-fused.html, variant-shift1.html и variant-label.html; подписи на слайдах — обычный текст поверх SVG."""
import numpy as np
from pathlib import Path
from distfuse.datasets import synthetic as S

OUT = Path(__file__).parent / "svg"; OUT.mkdir(exist_ok=True)
INK, TERRA, TERRA_L, TAUPE, SAND, GRID, AXIS = "#1F1D1A", "#A8452A", "#D98B6F", "#8A8272", "#BDB6A8", "#DDD6C7", "#8A8272"

def q80(x): return float(np.percentile(np.abs(x), 80)) or 1e-8
def norm(x): return x / q80(x)

def poly(y, w, h, lo, hi, pad=10, step=2, x0=0, x1=None):
    """Ломаная: y -> точки в рамке w×h, значения обрезаются в [lo, hi]."""
    y = np.asarray(y)[x0:x1][::step]
    xs = np.linspace(pad, w - pad, len(y))
    ys = h - pad - (np.clip(y, lo, hi) - lo) / (hi - lo) * (h - 2 * pad)
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))

def line(points, color, width, opacity=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round" stroke-opacity="{opacity}"{d}/>')

def svg(body, w, h, label):
    return (f'<svg aria-label="{label}" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'style="width:{w}px;height:{h}px">{body}</svg>')

def frame(w, h, zero_y=None):
    out = f'<rect x="0" y="0" width="{w}" height="{h}" rx="14" fill="#FBF9F4"/>'
    if zero_y is not None:
        out += f'<line x1="10" y1="{zero_y:.1f}" x2="{w-10}" y2="{zero_y:.1f}" stroke="{GRID}" stroke-width="2"/>'
    return out

# ---------- 1. разный масштаб: один класс, пять объектов ----------
base = S.seasonal(0)
targets = [10.0, 1.0, 0.1]
picked = []
def clean_score(seed):
    s = S.noisy(base, np.random.RandomState(seed)); q = q80(s)
    med = np.convolve(np.pad(s, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    return float((np.abs(s) < 0.2 * q).mean() + 0.5 * (np.abs(s - med) > 0.7 * q).mean())
for t in targets:
    cands = []
    for seed in range(4000):
        amp = float(np.exp(np.random.RandomState(seed).uniform(np.log(0.1), np.log(10.0))))
        if abs(np.log(amp / t)) < 0.06 and seed not in [p[0] for p in picked]:
            cands.append((clean_score(seed), seed))
    picked.append((min(cands)[1], t))
series = [S.noisy(base, np.random.RandomState(seed)) for seed, _ in picked]
amps = [float(np.exp(np.random.RandomState(seed).uniform(np.log(0.1), np.log(10.0)))) for seed, _ in picked]
print("амплитуды:", [round(a, 2) for a in amps])
colors = [TERRA, TAUPE, TERRA_L]
W, H = 780, 340
hi = max(s.max() for s in series) * 1.04
body = frame(W, H, zero_y=H - 10)
for s, c in zip(series, colors):
    body += line(poly(s, W, H, 0, hi), c, 2.5)
(OUT / "scale_raw.svg").write_text(svg(body, W, H, "Три ряда одного типа в общем масштабе: у самого малого по уровню ряд сливается с нулём"))
normed = [norm(s) for s in series]
ref = norm(base)
lo2, hi2 = 0.0, 2.6   # нуль на той же высоте, что и на левом графике
body = frame(W, H, zero_y=H - 10 - (0 - lo2) / (hi2 - lo2) * (H - 20))
for s, c in zip(normed, colors):
    body += line(poly(s, W, H, lo2, hi2), c, 2.2, 0.85)
body += line(poly(ref, W, H, lo2, hi2), INK, 4.0)
(OUT / "scale_norm.svg").write_text(svg(body, W, H, "Те же три ряда после приведения к одному масштабу: форма у всех общая, чёрной линией показана форма класса"))
# ---------- 2. как выглядит синтетика: 5 форм и фон ----------
PW, PH = 533, 190
names = ["Рост", "Спад", "Сезонность", "Всплески", "Смена режима"]
for i, shape in enumerate(S.SHAPES):
    b = shape(1)
    a = S.noisy(b, np.random.RandomState(11 + i)); c = S.noisy(b, np.random.RandomState(51 + 3 * i))
    ref, na, nc = norm(b), norm(a), norm(c)
    allv = np.concatenate([ref, na, nc]); lo, hi = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
    pad = (hi - lo) * 0.08; lo, hi = lo - pad, hi + pad
    body = frame(PW, PH)
    body += line(poly(na, PW, PH, lo, hi), TERRA_L, 2.2, 0.95)
    body += line(poly(nc, PW, PH, lo, hi), TERRA, 2.2, 0.9)
    body += line(poly(ref, PW, PH, lo, hi), INK, 3.6)
    (OUT / f"shape_{i}.svg").write_text(svg(body, PW, PH, f"{names[i]}: чистая форма и два объекта с искажениями"))
bgs = [norm(S.background(np.random.RandomState(300 + k))) for k in range(3)]
allv = np.concatenate(bgs); lo, hi = np.percentile(allv, 1), np.percentile(allv, 99)
pad = (hi - lo) * 0.08; lo, hi = lo - pad, hi + pad
body = frame(PW, PH)
for s, c in zip(bgs, [SAND, TAUPE, "#6B665D"]):
    body += line(poly(s, PW, PH, lo, hi), c, 2.2, 0.95)
(OUT / "shape_bg.svg").write_text(svg(body, PW, PH, "Фон: три случайных ряда без выраженного поведения"))

# ---------- 3. сдвиг во времени: три объекта одного класса, окно вокруг события ----------
b = S.burst(0)
t_axis, _ = S._time_axis(1)
b = b - 0.1 * np.sin(2 * np.pi * t_axis / 10)   # рябь периода 10 при сдвиге ±10 совпадает сама с собой и прячет сдвиг
x0, x1 = 170, 280
W3, H3 = 780, 360
vals = [np.roll(b, sh) for sh in (-10, 0, 10)]
lo, hi = min(v[x0:x1].min() for v in vals) - 0.1, max(v[x0:x1].max() for v in vals) + 0.2
body = frame(W3, H3, zero_y=H3 - 10 - (0 - lo) / (hi - lo) * (H3 - 20) if lo < 0 else None)
for v, c, wd in zip(vals, [TERRA_L, INK, TERRA], [3.2, 3.6, 3.2]):
    body += line(poly(v, W3, H3, lo, hi, step=1, x0=x0, x1=x1), c, wd)
# вертикали на вершинах: -10, 0, +10
peak = int(np.argmax(b[x0:x1])) + x0
for sh, c in zip((-10, 0, 10), [TERRA_L, INK, TERRA]):
    xx = 10 + (peak + sh - x0) / (x1 - x0 - 1) * (W3 - 20)
    # внизу остаётся место под подписи −10 / 0 / +10: на слайде это текст поверх SVG
    body += f'<line x1="{xx:.1f}" y1="14" x2="{xx:.1f}" y2="{H3-60}" stroke="{c}" stroke-width="1.8" stroke-dasharray="5 7" stroke-opacity="0.8"/>'
(OUT / "shift.svg").write_text(svg(body, W3, H3, "Один и тот же всплеск у трёх объектов одного типа, сдвинутый на 10 точек раньше и позже"))
print({p.name: p.stat().st_size for p in sorted(OUT.glob("*.svg"))})

# ---------- 4. три ряда одного объекта (для схем «три сборки метода») ----------
CW, CH = 216, 44
chan_colors = [INK, TAUPE, "#B0A38C"]
chan_shapes = [S.seasonal(0), S.burst(0), S.regime(1)]
for i, (shape, color) in enumerate(zip(chan_shapes, chan_colors)):
    s = norm(S.noisy(shape, np.random.RandomState(700 + i), noise_level=0.12))
    lo, hi = np.percentile(s, 1), np.percentile(s, 99)
    pad = (hi - lo) * 0.1
    body = line(poly(s, CW, CH, lo - pad, hi + pad, pad=4, step=3), color, 2.4)
    (OUT / f"chan_{i}.svg").write_text(svg(body, CW, CH, f"Ряд {i + 1} объекта"))

# ---------- 5. значки этапов для схем «три сборки метода»: стрелка, сходство, группы, сдвиг, метки ----------
SOFT, MID = "#E8DCCF", "#C0583A"
(OUT / "arrow.svg").write_text(svg(
    f'<path d="M3 12 H30" fill="none" stroke="{TAUPE}" stroke-width="3.5" stroke-linecap="round"/>'
    f'<path d="M22 4 L33 12 L22 20" fill="none" stroke="{TAUPE}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>',
    40, 24, "Стрелка"))

# сходство: матрица 6×6, плотные блоки на диагонали
groups = [0, 0, 1, 1, 2, 2]
cell, gap = 15, 2
body = ""
for r in range(6):
    for c in range(6):
        strong = groups[r] == groups[c]
        body += (f'<rect x="{c * (cell + gap)}" y="{r * (cell + gap)}" width="{cell}" height="{cell}" rx="3" '
                 f'fill="{MID if strong else SOFT}" fill-opacity="{0.95 if strong else 1}"/>')
side = 6 * cell + 5 * gap
(OUT / "stage_sim.svg").write_text(svg(body, side, side, "Матрица сходства: плотные блоки вдоль диагонали"))

# группы: три плотные группы и одиночки вне них
W5, H5 = 150, 100
body = ""
for (cx, cy, color, pts) in [(34, 32, TERRA, [(-10, -6), (8, -10), (12, 8), (-8, 10), (0, 0)]),
                              (104, 36, INK, [(-9, -8), (10, -4), (6, 11), (-10, 8), (1, 0)]),
                              (62, 76, TAUPE, [(-12, -4), (9, -9), (11, 7), (-6, 10), (0, 1)])]:
    body += f'<circle cx="{cx}" cy="{cy}" r="24" fill="none" stroke="{color}" stroke-opacity="0.5" stroke-width="2" stroke-dasharray="5 6"/>'
    for dx, dy in pts:
        body += f'<circle cx="{cx + dx}" cy="{cy + dy}" r="4.5" fill="{color}"/>'
for x, y in [(8, 78), (136, 84), (84, 8), (142, 58), (8, 10)]:
    body += f'<circle cx="{x}" cy="{y}" r="3.5" fill="{SAND}"/>'
(OUT / "stage_groups.svg").write_text(svg(body, W5, H5, "Три плотные группы и объекты вне групп"))

# сдвиг: два одинаковых всплеска со сдвигом и допуск ±L
W6, H6 = 150, 64
t = np.linspace(0, 1, 120)
def bump(center): return np.exp(-0.5 * ((t - center) / 0.09) ** 2) + 0.35 * np.exp(-0.5 * ((t - center - 0.24) / 0.06) ** 2)
a, b = bump(0.33), bump(0.45)
body = line(poly(a, W6, H6, -0.05, 1.15, pad=6, step=1), TERRA_L, 3.0)
body += line(poly(b, W6, H6, -0.05, 1.15, pad=6, step=1), TERRA, 3.0)
xa, xb = 6 + 0.33 * (W6 - 12), 6 + 0.45 * (W6 - 12)
body += f'<line x1="{xa:.1f}" y1="5" x2="{xb:.1f}" y2="5" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>'
(OUT / "stage_shift.svg").write_text(svg(body, W6, H6, "Два одинаковых всплеска, сдвинутых во времени"))

# метки: класс, класс, фон, «не знаю»
W7, H7 = 150, 40
body = ""
for x, fill in [(16, TERRA), (46, TERRA), (76, INK)]:
    body += f'<circle cx="{x}" cy="20" r="9" fill="{fill}"/>'
body += f'<circle cx="106" cy="20" r="9" fill="none" stroke="{TAUPE}" stroke-width="3"/>'
body += f'<circle cx="136" cy="20" r="9" fill="none" stroke="{TAUPE}" stroke-width="3" stroke-dasharray="4 4"/>'
(OUT / "stage_labels.svg").write_text(svg(body, W7, H7, "Метки: два объекта в одном классе, один в другом, фон и «не знаю»"))

# сборка: набор меток по трём рядам = класс
W8, H8 = 150, 44
body = ""
for x, fill in [(30, INK), (75, TAUPE), (120, "#B0A38C")]:
    body += f'<circle cx="{x}" cy="22" r="10" fill="{fill}"/>'
body += f'<path d="M10 8 Q4 8 4 14 V30 Q4 36 10 36" fill="none" stroke="{TERRA}" stroke-width="3" stroke-linecap="round"/>'
body += f'<path d="M140 8 Q146 8 146 14 V30 Q146 36 140 36" fill="none" stroke="{TERRA}" stroke-width="3" stroke-linecap="round"/>'
(OUT / "stage_tuple.svg").write_text(svg(body, W8, H8, "Набор меток по трём рядам, взятый в скобки как один класс"))
