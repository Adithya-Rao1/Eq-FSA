# docs/standalone.md lists every public function of longrange/standalone/ with its file:line (the lint of test_docs_and_size pairs docs with top-level package directories only).
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from baselines.tests.test_docs_and_size import ROOT, documented_rows, public_functions

PACKAGE = ROOT / "longrange" / "standalone"
DOC = ROOT / "docs" / "standalone.md"


def test_every_public_function_of_the_standalone_package_is_documented_with_its_line():
    rows = documented_rows(DOC)
    problems = []
    for (fname, name), line in public_functions(PACKAGE).items():
        if (fname, name) not in rows:
            problems.append(f"{fname}: {name} (line {line}) missing from docs/standalone.md")
        elif rows[(fname, name)] != line:
            problems.append(f"{fname}: {name} documented at line {rows[(fname, name)]}, defined at {line}")
    assert not problems, "\n".join(problems)


def test_the_doc_lists_nothing_that_no_longer_exists_and_the_per_model_docs_keep_their_prose():
    stale = set(documented_rows(DOC)) - set(public_functions(PACKAGE))
    assert not stale, sorted(stale)
    assert "G5 spec" in (ROOT / "docs" / "hdnnp4g.md").read_text() and "Environment:" in (ROOT / "docs" / "lode.md").read_text()
    assert "lorem_wrapper.py" in (ROOT / "docs" / "lorem.md").read_text()
