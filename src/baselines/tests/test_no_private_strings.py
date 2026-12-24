# Files that ship to a public repo must not carry the box address, key names, Metis paths or real host labels.
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUFFIXES = {".json", ".md", ".yaml", ".yml", ".sh", ".py", ".tmpl", ".def", ".txt"}
SKIP = {"tests/test_no_private_strings.py", "tests/test_runbook_longrange.py"}
PATTERNS = [re.compile(p) for p in (
    r"\b132[-_.]145", r"\b\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}\b", r"metis_diffusion", r"\.pem\b", r"metis-v1-storage", r"metis-test",
)]


def test_no_file_under_baselines_names_the_box_or_its_keys():
    hits = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix not in SUFFIXES or rel in SKIP or "__pycache__" in rel or not p.is_file():
            continue
        text = p.read_text(errors="ignore")
        hits += [f"{rel}: {pat.pattern}" for pat in PATTERNS if pat.search(text)]
    assert hits == []


def test_host_label_override(monkeypatch):
    from baselines.provenance.host import host_label

    monkeypatch.setenv("EQFSA_HOST_LABEL", "box")
    assert host_label() == "box"
    monkeypatch.delenv("EQFSA_HOST_LABEL")
    assert host_label()
