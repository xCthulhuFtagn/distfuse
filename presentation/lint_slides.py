"""Проверка слайдов по формату Slides: теги, свойства CSS и их элементы, баланс тегов, число элементов и вложенность.

    python presentation/lint_slides.py [presentation/project/slides]

Формат закрытый: всё, что в него не входит, платформа отбрасывает молча или держит слайд только для чтения. Поэтому
проверка нужна до публикации: локальный просмотрщик прощает лишние закрывающие теги и свойства не на своём элементе,
а платформа — нет. Список разрешённых свойств взят из reference/format.md типа Slides. Код возврата 1, если нашлись
замечания.
"""
import pathlib
import re
import sys
from html.parser import HTMLParser

TEXT = {"h1", "h2", "h3", "p", "ul", "ol"}
BOX = {"section", "div"}
VOID = {"br", "hr", "img"}
TAGS = {"section", "div", "h1", "h2", "h3", "p", "ul", "ol", "li", "br", "b", "i", "u", "a", "span", "img", "table", "tr", "th", "td",
        "svg", "hr", "x-shape", "x-icon", "x-connector", "x-embed", "aside"}
ANY = None
ALLOWED = {
    "position": ANY, "left": ANY, "top": ANY, "right": ANY, "bottom": ANY, "width": ANY, "height": ANY, "opacity": ANY, "transform": ANY,
    "min-width": {"div"}, "min-height": {"div"}, "max-width": {"div"}, "max-height": {"div"},
    "display": BOX, "flex-direction": BOX, "flex-wrap": {"div"}, "gap": BOX, "align-items": BOX, "justify-content": BOX,
    "justify-items": BOX, "align-self": {"div"}, "justify-self": {"div"},
    "flex": {"div"}, "flex-grow": {"div"}, "flex-shrink": {"div"}, "flex-basis": {"div"},
    "grid-template-columns": BOX, "grid-template-rows": BOX, "grid-column": {"div"}, "grid-row": {"div"}, "aspect-ratio": {"div"},
    "padding": BOX | TEXT | {"table", "td", "th"}, "overflow": {"div"},
    "font-family": TEXT | {"table"} | BOX, "font-size": TEXT | {"table"},
    "font-weight": TEXT | {"th", "span"}, "font-style": TEXT | {"span"},
    "font": TEXT, "line-height": TEXT, "letter-spacing": TEXT, "text-transform": TEXT, "white-space": TEXT, "font-variant-numeric": TEXT,
    "text-align": TEXT | {"td", "th"}, "text-decoration": TEXT | {"span"},
    "color": TEXT | {"span", "td", "th", "table", "hr"} | BOX,
    "background": BOX | TEXT | {"img", "table", "tr"},
    "border": BOX | TEXT | {"img", "table"}, "border-top": BOX | TEXT | {"img", "table"}, "border-right": BOX | TEXT | {"img", "table"},
    "border-bottom": BOX | TEXT | {"img", "table"}, "border-left": BOX | TEXT | {"img", "table"},
    "border-radius": BOX | TEXT | {"img", "table"}, "box-shadow": BOX | TEXT | {"img", "table"},
    "object-fit": {"img"}, "filter": BOX | TEXT | {"img"},
}
SVG_INNER = {"path", "rect", "circle", "line", "polyline", "polygon", "ellipse", "g", "defs", "marker", "lineargradient",
             "radialgradient", "stop", "clippath", "mask"}


class Lint(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.problems, self.stack, self.svg, self.count, self.max_div = [], [], 0, 0, 0
        self.hosts = {}  # глубина стека -> [ширина, высота, число закреплённых детей] для div с position:relative

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.svg and tag != "svg":
            if tag not in SVG_INNER:
                self.problems.append(f"<{tag}> внутри svg")
            self.stack.append(tag)
            return
        if tag == "svg":
            self.svg += 1
            if not a.get("aria-label"):
                self.problems.append("<svg> без aria-label")
        elif tag not in TAGS:
            self.problems.append(f"неизвестный тег <{tag}>")
        self.count += 1
        if "class" in a or ("id" in a and tag != "section"):
            self.problems.append(f"<{tag}> с class или id")
        style = a.get("style")
        if style:
            decls = [d.strip() for d in style.split(";") if d.strip()]
            pinned = any(d.startswith("position") and "absolute" in d for d in decls)
            props = {d.partition(":")[0].strip(): d.partition(":")[2].strip() for d in decls}
            px = lambda k: int(re.fullmatch(r"(-?\d+)(?:px)?", props[k]).group(1)) if k in props and re.fullmatch(r"-?\d+(?:px)?", props[k]) else None
            for k in ("left", "top", "right", "bottom"):
                if px(k) is not None and px(k) < 0:
                    self.problems.append(f"<{tag}>: {k}:{px(k)}px — платформа обнуляет отрицательное смещение, метка съедет")
            if pinned and self.hosts:
                depth = max(k for k in self.hosts if k < len(self.stack))
                hw, hh, n = self.hosts[depth]
                self.hosts[depth][2] = n + 1
                if n + 1 > 24:
                    self.problems.append("в одном div больше 24 закреплённых детей")
                if hw is not None and px("left") is not None and px("width") is not None and px("left") + px("width") > hw:
                    self.problems.append(f"<{tag}>: left+width = {px('left') + px('width')}px выходит за хост шириной {hw}px")
                if hh is not None and px("top") is not None and px("height") is not None and px("top") + px("height") > hh:
                    self.problems.append(f"<{tag}>: top+height = {px('top') + px('height')}px выходит за хост высотой {hh}px")
            for d in decls:
                prop, _, val = d.partition(":")
                prop, val = prop.strip(), val.strip()
                if prop not in ALLOWED:
                    self.problems.append(f"<{tag}>: свойство {prop} не входит в формат")
                    continue
                if prop in ("left", "top", "right", "bottom") and not pinned:
                    self.problems.append(f"<{tag}>: {prop} без position:absolute")
                    continue
                allowed = ALLOWED[prop]
                if allowed is not ANY and tag not in allowed:
                    self.problems.append(f"<{tag}>: {prop} не применяется к этому элементу (разрешено: {', '.join(sorted(allowed))})")
                if prop == "font-size":
                    m = re.match(r"(\d+)px", val)
                    if m and int(m.group(1)) < 24:
                        self.problems.append(f"<{tag}>: font-size {val} меньше 24px")
                if re.search(r"\d(em|rem|vw|vh)\b", val) or "var(" in val:
                    self.problems.append(f"<{tag}>: недопустимая единица в {prop}:{val[:30]}")
        if tag == "img" and a.get("alt") is None:
            self.problems.append("<img> без alt")
        if tag not in VOID:
            self.stack.append(tag)
            if tag == "div" and style and re.search(r"position:\s*relative", style):
                w = re.search(r"(?<![-\w])width:\s*(\d+)px", style); h = re.search(r"(?<![-\w])height:\s*(\d+)px", style)
                self.hosts[len(self.stack) - 1] = [int(w.group(1)) if w else None, int(h.group(1)) if h else None, 0]
        self.max_div = max(self.max_div, sum(1 for t in self.stack if t == "div"))

    def handle_endtag(self, tag):
        if self.svg and tag != "svg":
            if self.stack and self.stack[-1] == tag:
                self.stack.pop()
            return
        if tag == "svg":
            self.svg -= 1
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.problems.append(f"лишний </{tag}> (ожидался {self.stack[-1] if self.stack else 'конец файла'})")
            return
        self.stack.pop()
        self.hosts.pop(len(self.stack), None)


def check(path):
    text = pathlib.Path(path).read_text()
    lint = Lint()
    lint.feed(text)
    problems = list(lint.problems)
    if lint.stack:
        problems.append(f"не закрыты теги: {lint.stack}")
    if text.count("<section") != 1:
        problems.append("в файле должен быть ровно один <section>")
    if "<aside>" in text and not re.search(r"</aside>\s*</section>\s*$", text):
        problems.append("<aside> должен быть последним ребёнком <section>")
    if lint.count > 200:
        problems.append(f"элементов {lint.count}, а можно не больше 200")
    if lint.max_div > 15:
        problems.append(f"вложенность div {lint.max_div}, а можно не больше 15")
    return list(dict.fromkeys(problems))


def main(folder):
    total = 0
    for f in sorted(pathlib.Path(folder).glob("*.html")):
        problems = check(f)
        total += len(problems)
        if problems:
            print(f"{f.stem}:")
            for p in problems:
                print("   -", p)
    print(f"Слайдов проверено: {len(list(pathlib.Path(folder).glob('*.html')))}, замечаний: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).resolve().parent / "project" / "slides")))
