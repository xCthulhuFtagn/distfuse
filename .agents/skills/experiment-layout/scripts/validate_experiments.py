#!/usr/bin/env python3
"""Валидатор структуры экспериментов и бенчмарков по скиллу `experiment-layout`.

Использование:
    python3 .agents/skills/experiment-layout/scripts/validate_experiments.py benchmarks
    python3 .agents/skills/experiment-layout/scripts/validate_experiments.py experiments/ablations
    python3 .agents/skills/experiment-layout/scripts/validate_experiments.py benchmarks/uea_clean --single
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SNAKE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
IGNORED_DIRS = {"common", "data", "results", "figures", "__pycache__", ".ipynb_checkpoints", "archive_v03"}
REQUIRED_SECTIONS = (
    "Цель и гипотеза",
    "Данные и протокол",
    "Ключевые результаты",
    "Выводы и ограничения",
    "Как воспроизвести",
)


def detect_status(readme_text: str) -> str:
    m = re.search(r"\*\*Статус\*\*\s*\|\s*`?([a-z_]+)`?", readme_text)
    return m.group(1) if m else "unknown"


def check_notebook(nb_path: Path, require_executed: bool) -> list[str]:
    errors: list[str] = []
    if not nb_path.is_file():
        return [f"Отсутствует обязательный демо-ноутбук: {nb_path}"]
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Некорректный JSON в {nb_path}: {exc}"]

    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return [f"Ноутбук пуст или повреждён: {nb_path}"]

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    if not code_cells:
        errors.append(f"В {nb_path} нет ни одной кодовой ячейки.")

    executed = 0
    for idx, cell in enumerate(code_cells):
        if cell.get("execution_count") is not None:
            executed += 1
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                ename = out.get("ename", "Error")
                evalue = out.get("evalue", "")
                errors.append(f"Ошибка выполнения в {nb_path} (кодовая ячейка #{idx + 1}): {ename}: {evalue}")

    if require_executed and executed == 0:
        errors.append(
            f"Ноутбук {nb_path} не выполнен (ни одной ячейки с execution_count). "
            "Выполните ноутбук перед переводом статуса в `done`."
        )
    return errors


def validate_experiment(exp_dir: Path, allow_unexecuted: bool = False) -> list[str]:
    errors: list[str] = []
    if not exp_dir.is_dir():
        return [f"Директория эксперимента не существует: {exp_dir}"]

    if not SNAKE_RE.match(exp_dir.name):
        errors.append(f"Имя директории `{exp_dir.name}` должно быть в snake_case (^[a-z][a-z0-9_]*$).")

    readme_path = exp_dir / "README.md"
    status = "unknown"
    if not readme_path.is_file():
        errors.append(f"Отсутствует обязательный файл {readme_path}")
    else:
        text = readme_path.read_text(encoding="utf-8")
        status = detect_status(text)
        for sec in REQUIRED_SECTIONS:
            if sec.lower() not in text.lower():
                errors.append(f"В {readme_path} отсутствует рекомендуемый раздел: «{sec}»")

    require_executed = (status == "done") and not allow_unexecuted
    errors.extend(check_notebook(exp_dir / "demo.ipynb", require_executed=require_executed))
    return errors


def validate_group(group_dir: Path, allow_unexecuted: bool = False) -> list[str]:
    errors: list[str] = []
    if not group_dir.is_dir():
        return [f"Групповая директория не существует: {group_dir}"]

    group_readme = group_dir / "README.md"
    readme_text = ""
    if not group_readme.is_file():
        errors.append(f"Отсутствует навигационный README группы: {group_readme}")
    else:
        readme_text = group_readme.read_text(encoding="utf-8")

    # Проверка на «сиротские» ноутбуки в корне группы
    for orphan in sorted(group_dir.glob("*.ipynb")):
        errors.append(
            f"Сиротский ноутбук в корне группы: {orphan}. "
            "Каждый эксперимент должен лежать в своей поддиректории `<name>/demo.ipynb`."
        )

    child_dirs = sorted(
        p for p in group_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in IGNORED_DIRS
    )

    for child in child_dirs:
        # Определяем: это подгруппа (есть свои поддиректории с README, но нет demo.ipynb) или конечный эксперимент
        is_subgroup = (not (child / "demo.ipynb").exists()) and any(
            sub.is_dir() and not sub.name.startswith(".") and sub.name not in IGNORED_DIRS
            for sub in child.iterdir()
        )
        if is_subgroup:
            expected_link = f"{child.name}/README.md"
            if readme_text and expected_link not in readme_text:
                errors.append(f"В {group_readme} нет ссылки на подгруппу `{expected_link}`.")
            errors.extend(validate_group(child, allow_unexecuted=allow_unexecuted))
        else:
            expected_readme_link = f"{child.name}/README.md"
            expected_demo_link = f"{child.name}/demo.ipynb"
            if readme_text and expected_readme_link not in readme_text:
                errors.append(f"В {group_readme} нет ссылки на `{expected_readme_link}`.")
            if readme_text and expected_demo_link not in readme_text:
                errors.append(f"В {group_readme} нет ссылки на `{expected_demo_link}`.")
            errors.extend(validate_experiment(child, allow_unexecuted=allow_unexecuted))

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка структуры экспериментов и бенчмарков DistFuse.")
    parser.add_argument("target", type=Path, help="Путь к групповой директории или к одному эксперименту")
    parser.add_argument("--single", action="store_true", help="Проверить target как один конечный эксперимент")
    parser.add_argument(
        "--allow-unexecuted",
        action="store_true",
        help="Не требовать выполненных ячеек в demo.ipynb даже при статусе `done`",
    )
    args = parser.parse_args()

    errors = (
        validate_experiment(args.target, allow_unexecuted=args.allow_unexecuted)
        if args.single
        else validate_group(args.target, allow_unexecuted=args.allow_unexecuted)
    )

    if errors:
        print(f"FAIL ({len(errors)} проблем) для {args.target}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"OK: структура {args.target} соответствует скиллу experiment-layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
