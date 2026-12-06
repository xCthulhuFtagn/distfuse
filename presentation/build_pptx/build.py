"""Собрать DistFuse.pptx из исходников колоды: слайды → PNG (Chromium) → pptx (pptxgenjs).

    python presentation/build_pptx/build.py [--out presentation/DistFuse.pptx] [--check]

Перед сборкой слайды проверяет lint_slides.py. Нужны: Chromium или Chrome (путь можно задать переменной CHROME), curl, Pillow, Node.js и пакет pptxgenjs
(`npm install pptxgenjs` рядом со скриптом). Шрифты Source Serif 4 и Inter скачиваются с Google Fonts в `.work/`.
Каждый слайд попадает в pptx картинкой 1920×1080; в заметки докладчика кладётся видимый текст слайда (по нему
работает поиск) и технические заметки из `<aside>`. С `--check` скрипт ещё сообщает, не вылезает ли содержимое слайда
за нижнее поле (y = 920).
"""
import argparse, glob, hashlib, html, json, os, pathlib, re, shutil, subprocess, sys
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent / "project"
WORK = HERE / ".work"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
FACES = {"Inter": "Inter:wght@400..700", "Source Serif 4": "Source+Serif+4:wght@300..700"}


def find_chrome():
    if os.environ.get("CHROME"):
        return os.environ["CHROME"]
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    hits = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux/chrome") + glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux/chrome")))
    if hits:
        return hits[-1]
    sys.exit("Не найден Chromium: задайте путь в переменной CHROME")


def fonts_css():
    """CSS с @font-face на локальные файлы; скачивается один раз."""
    out = WORK / "fonts.css"
    if out.exists():
        return out.read_text()
    (WORK / "fonts").mkdir(parents=True, exist_ok=True)
    css_all = ""
    for family, query in FACES.items():
        css = subprocess.run(["curl", "-sS", "-m", "60", "-A", UA, f"https://fonts.googleapis.com/css2?family={query}&display=swap"],
                             capture_output=True, text=True, check=True).stdout
        for url in sorted(set(re.findall(r"url\((https://[^)]+)\)", css))):
            name = hashlib.md5(url.encode()).hexdigest()[:10] + ".woff2"
            subprocess.run(["curl", "-sS", "-m", "120", "-o", str(WORK / "fonts" / name), url], check=True)
            css = css.replace(url, (WORK / "fonts" / name).as_uri())
        css_all += css
    out.write_text(css_all)
    return css_all


JS = """<script>
document.fonts.ready.then(() => setTimeout(() => {
  const s = document.querySelector('section'), r = s.getBoundingClientRect(); let bottom = 0;
  s.querySelectorAll('*').forEach(e => { if (e.closest('svg') && e.tagName.toLowerCase() !== 'svg') return;
    if (getComputedStyle(e).position === 'absolute') return; const b = e.getBoundingClientRect();
    if (b.height) bottom = Math.max(bottom, b.bottom - r.top); });
  document.title = JSON.stringify({bottom: Math.round(bottom)}); }, 300));
</script>"""


def page(body, css):
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}
*,*::before,*::after{{box-sizing:border-box}} html,body{{margin:0;padding:0;background:#888}} section{{width:1920px;height:1080px;position:relative;overflow:hidden}}
h1,h2,h3,p,ul,ol{{margin:0}} hr{{margin:0;border:0}} table{{border-collapse:collapse;width:100%}}
td,th{{padding:8px 14px;border-bottom:1px solid #DDD6C7;vertical-align:top}}</style></head><body>{body}{JS}</body></html>"""


def render(deck, check):
    chrome, css = find_chrome(), fonts_css()
    (WORK / "html").mkdir(exist_ok=True); (WORK / "png").mkdir(exist_ok=True)
    flags = ["--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--window-size=1920,1180", "--virtual-time-budget=6000"]
    for sid in deck["order"]:
        body = re.sub(r"<aside>.*?</aside>", "", (PROJECT / "slides" / f"{sid}.html").read_text(), flags=re.S)
        f = WORK / "html" / f"{sid}.html"; f.write_text(page(body, css))
        png = WORK / "png" / f"{sid}.png"
        subprocess.run([chrome, *flags, f"--screenshot={png}", f.as_uri()], capture_output=True, check=True)
        Image.open(png).crop((0, 0, 1920, 1080)).save(png, optimize=True)
        if check:
            dom = subprocess.run([chrome, *flags, "--dump-dom", f.as_uri()], capture_output=True, text=True).stdout
            m = re.search(r"<title>(\{.*?\})</title>", dom)
            bottom = json.loads(m.group(1).replace("&quot;", '"'))["bottom"] if m else None
            print(f"{sid:20s} низ содержимого {bottom}" + ("  <-- ниже поля 920" if bottom and bottom > 920 else ""))
        else:
            print(sid)


def notes(deck):
    starts = {v["start"]: v["description"] for v in deck["sections"].values()}
    out, section = [], None
    for sid in deck["order"]:
        s = (PROJECT / "slides" / f"{sid}.html").read_text()
        section = starts.get(sid, section)
        m = re.search(r"<h[12][^>]*>(.*?)</h[12]>", s, re.S)
        title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else deck["title"]
        a = re.search(r"<aside>(.*?)</aside>", s, re.S)
        aside = html.unescape(a.group(1)).strip() if a else ""
        body = re.sub(r"<aside>.*?</aside>|<svg.*?</svg>", "", s, flags=re.S)
        body = re.sub(r"</(td|th)>", " | ", body)
        body = re.sub(r"</(p|h[1-6]|li|tr|div|section)>|<br\s*/?>", "\n", body)
        lines = [re.sub(r"[ \t]+", " ", l).strip(" |") for l in html.unescape(re.sub(r"<[^>]+>", "", body)).split("\n")]
        text = "ТЕКСТ СЛАЙДА\n" + "\n".join(l for l in lines if l) + (f"\n\nЗАМЕТКИ ДОКЛАДЧИКА\n{aside}" if aside else "")
        out.append({"id": sid, "title": title, "notes": text, "section": section, "startsSection": sid in starts})
    (WORK / "slides.json").write_text(json.dumps({"title": deck["title"], "slides": out}, ensure_ascii=False, indent=1))


def lint():
    """Слайды сначала проверяются на соответствие формату Slides: платформа молча отбрасывает лишнее."""
    r = subprocess.run([sys.executable, str(HERE.parent / "lint_slides.py"), str(PROJECT / "slides")], capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode:
        sys.exit("Слайды не проходят проверку формата, pptx не собран")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "DistFuse.pptx"))
    ap.add_argument("--check", action="store_true", help="проверить, не выходит ли содержимое за нижнее поле")
    args = ap.parse_args()
    deck = json.loads((PROJECT / "deck.json").read_text())
    lint()
    WORK.mkdir(exist_ok=True)
    render(deck, args.check)
    notes(deck)
    subprocess.run(["node", str(HERE / "build_pptx.js"), str(WORK / "slides.json"), str(WORK / "png"), str(pathlib.Path(args.out).resolve())], check=True, cwd=HERE)


if __name__ == "__main__":
    main()
