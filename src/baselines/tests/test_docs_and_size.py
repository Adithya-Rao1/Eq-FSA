"""L12: every public function of a documented package is listed in docs/<package>.md with its file:line, and files stay small."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MAX_LINES = 300
OVERSIZED_EXEMPT = {
    "slurm/campaign.py", "tests/test_dataset_loaders.py", "tests/test_seeding.py",
    "tests/test_classical.py", "tests/test_env_manifest.py",
}
DOC_ROW = re.compile(r"`(?P<name>[A-Za-z_][\w.]*)`.*?(?P<file>[\w/]+\.py):(?P<line>\d+)")


def _is_public_def(node) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_")


def public_functions(package: Path) -> dict[tuple[str, str], int]:
    found = {}
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if _is_public_def(node):
                found[(path.name, node.name)] = node.lineno
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                for sub in node.body:
                    if _is_public_def(sub):
                        found[(path.name, f"{node.name}.{sub.name}")] = sub.lineno
    return found


def documented_rows(doc: Path) -> dict[tuple[str, str], int]:
    rows = {}
    for line in doc.read_text().splitlines():
        m = DOC_ROW.search(line)
        if m:
            rows[(Path(m["file"]).name, m["name"])] = int(m["line"])
    return rows


def documented_packages() -> list[str]:
    return sorted(p.stem for p in DOCS.glob("*.md") if (ROOT / p.stem).is_dir() and any((ROOT / p.stem).rglob("*.py")))


@pytest.mark.parametrize("package", documented_packages())
def test_every_public_function_is_documented_with_correct_line(package):
    rows = documented_rows(DOCS / f"{package}.md")
    problems = []
    for (fname, name), line in public_functions(ROOT / package).items():
        if (fname, name) not in rows:
            problems.append(f"{package}/{fname}: {name} (line {line}) missing from docs/{package}.md")
        elif rows[(fname, name)] != line:
            problems.append(f"{package}/{fname}: {name} documented at line {rows[(fname, name)]}, defined at {line}")
    assert not problems, "\n".join(problems)


def test_contract_is_documented():
    assert "contract" in documented_packages()


def test_no_source_file_exceeds_the_size_limit():
    too_long = []
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        n = len(path.read_text().splitlines())
        if n > MAX_LINES and rel not in OVERSIZED_EXEMPT:
            too_long.append(f"{rel}: {n} lines")
    assert not too_long, "\n".join(too_long)


def test_exemptions_are_still_needed():
    stale = [r for r in OVERSIZED_EXEMPT if not (ROOT / r).is_file() or len((ROOT / r).read_text().splitlines()) <= MAX_LINES]
    assert not stale, f"drop from OVERSIZED_EXEMPT: {stale}"
