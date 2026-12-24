"""Every `symbol` ... file.py:LINE row of docs/*.md that names a unique baselines file points at the symbol's defining line."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SKIP_DOCS = {"eqfsa_requirements.md"}  # cites the Eq-FSA model code outside baselines
NAME = re.compile(r"`([A-Za-z_][\w.]*)(?:\([^`]*\))?`")
FILE = re.compile(r"`?([\w/.\-]+\.py):(\d+)(?!-)`?")


def _definitions(path: Path) -> dict[str, int]:
    found: dict[str, int] = {}

    def walk(body, prefix=""):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found.setdefault(prefix + node.name, node.lineno)
                if isinstance(node, ast.ClassDef):
                    walk(node.body, prefix + node.name + ".")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found.setdefault(prefix + target.id, node.lineno)

    walk(ast.parse(path.read_text()).body)
    return found


def _rows():
    sources: dict[str, list[Path]] = {}
    for path in ROOT.rglob("*.py"):
        sources.setdefault(path.name, []).append(path)
    for doc in sorted(DOCS.glob("*.md")):
        if doc.name in SKIP_DOCS:
            continue
        for number, line in enumerate(doc.read_text().splitlines(), 1):
            if not line.startswith(("|", "-")):
                continue
            file = FILE.search(line)
            names = NAME.findall(line[: file.start()]) if file else []
            if not names:
                continue
            candidates = sources.get(Path(file[1]).name, [])
            if "/" in file[1]:
                candidates = [p for p in candidates if p.as_posix().endswith("/" + file[1])]
            if len(candidates) > 1:
                candidates = [p for p in candidates if f"/{doc.stem}/" in p.as_posix()]
            if len(candidates) == 1:
                yield pytest.param(doc.name, number, names[0], candidates[0], int(file[2]), id=f"{doc.name}:{number}")


@pytest.mark.parametrize("doc,number,name,path,line", list(_rows()))
def test_row_points_at_the_defining_line(doc, number, name, path, line):
    defined = _definitions(path)
    key = name if name in defined else name.split(".")[-1]
    if key not in defined:
        pytest.skip(f"{name} is not a top-level or class-level definition of {path.name}")
    assert defined[key] == line, f"docs/{doc}:{number} {name}: documented {path.name}:{line}, defined at {defined[key]}"
