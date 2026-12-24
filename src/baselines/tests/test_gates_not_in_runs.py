# Gates are a test-time diagnostic: no campaign, trainer or evaluation module may import them.
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_PACKAGES = ("slurm", "trainers", "evaluation", "export", "experiments", "standalone", "datasets", "splits", "contract")
PATTERN = re.compile(r"^\s*(from|import)\s+baselines\.repro|^\s*from\s+\.+repro|^\s*from\s+baselines\s+import\s+.*\brepro\b", re.M)


def test_no_run_package_imports_the_gate_runner():
    offenders = [str(p.relative_to(ROOT)) for pkg in RUN_PACKAGES if (ROOT / pkg).is_dir()
                 for p in (ROOT / pkg).rglob("*.py") if PATTERN.search(p.read_text())]
    assert offenders == []
