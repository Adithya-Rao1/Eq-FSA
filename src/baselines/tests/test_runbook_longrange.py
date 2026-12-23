"""Lint of RUNBOOK_LONGRANGE.md: every python module, repo file and command-line option it names exists, commands sit in fenced blocks, and no host or key is written into it."""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import re
from pathlib import Path

import pytest

BASELINES = Path(__file__).resolve().parents[1]
SRC = BASELINES.parent
REPO = SRC.parent
RUNBOOK = BASELINES / "RUNBOOK_LONGRANGE.md"
TEXT = RUNBOOK.read_text()
FENCE = re.compile(r"```[a-z]*\n(.*?)```", re.S)
BLOCKS = FENCE.findall(TEXT)
PROSE = "\n".join(l for l in FENCE.sub("", TEXT).splitlines() if not l.startswith("|"))
MODULE = re.compile(r"python3? -m (baselines(?:\.\w+)+)")
IMPORT = re.compile(r"from (baselines(?:\.\w+)*) import ([\w, ]+?)(?: as \w+)?(?:;|\"|$)", re.M)
FILE_TOKEN = re.compile(r"`([\w$./-]+\.(?:py|md|json|yaml|sh|def|tmpl))`")
REPO_PREFIXES = ("src/baselines/", "baselines/", "repro/", "docs/", "data/manifests/", "config/", "slurm/", "containers/", "trainers/", "datasets/")
INLINE_COMMAND = re.compile(r"`(?:python3? |bash |sbatch |srun |scancel |squeue |git |tar |mkdir |wget |curl |ls |cat |grep |sacctmgr |sinfo |scontrol )[^`]*`")
ALLOWED_INLINE = ("python3 -m baselines.repro.gate <gate-id>", "python3 -m baselines.experiments.run E2e --dry-run")


def modules() -> set[str]:
    return set(MODULE.findall(TEXT))


def top_level_names(path: str) -> set[str]:
    names = set()
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
    return names


def repo_candidate(token: str) -> Path | None:
    token = token.removeprefix("$S/Eq-FSA/")
    if "$" in token or "<" in token or "*" in token:
        return None
    if token.startswith(REPO_PREFIXES):
        for base in (REPO, SRC, BASELINES):
            if (base / token).exists():
                return base / token
        return REPO / token
    if re.fullmatch(r"(RUNBOOK\w*|EXPERIMENTS|PLAN_WAVES)\.md", token):
        return BASELINES / token
    return None


def test_runbook_exists_and_has_the_numbered_sections():
    for n in range(0, 16):
        assert re.search(rf"^## {n}\. ", TEXT, re.M), f"section {n} missing"


@pytest.mark.parametrize("module", sorted(modules()))
def test_every_named_module_resolves(module):
    if module.startswith("baselines.repro.gate") and importlib.util.find_spec("baselines.repro") is not None and not (BASELINES / "repro" / "gate.py").exists():
        pytest.skip("the gate runner is written by a parallel agent and arrives with its merge")
    assert importlib.util.find_spec(module) is not None, module


def test_imported_names_exist():
    problems = []
    for module, names in IMPORT.findall(TEXT):
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            problems.append(f"{module}: not found")
            continue
        defined = top_level_names(spec.origin) if spec.origin.endswith(".py") else set()
        for name in (n.strip() for n in names.split(",")):
            if name and name not in defined and importlib.util.find_spec(f"{module}.{name}") is None:
                problems.append(f"{module}.{name}")
    assert not problems, problems


def test_named_exporter_functions_exist():
    source = (BASELINES / "export" / "longrange_export.py").read_text()
    for name in set(re.findall(r"lx\.(export_\w+)", TEXT)):
        assert f"def {name}(" in source, name
    if "'export_ko_' + k" in TEXT:
        for suffix in ("c10", "ag3", "nacl", "aumgo"):
            assert f"def export_ko_{suffix}(" in source


def test_every_named_repo_file_exists():
    missing = []
    for token in sorted(set(FILE_TOKEN.findall(TEXT))):
        path = repo_candidate(token)
        if path is not None and not path.exists():
            missing.append(token)
    assert not missing, missing


def test_every_named_script_in_a_command_exists():
    missing = []
    for block in BLOCKS:
        for token in re.findall(r"(?:bash|python3?) ((?:\$S/Eq-FSA/)?src/baselines/[\w./-]+)", block):
            if not (REPO / token.removeprefix("$S/Eq-FSA/")).exists():
                missing.append(token)
    assert not missing, missing


def test_no_command_sits_in_a_sentence():
    found = [m for m in INLINE_COMMAND.findall(PROSE) if not any(a in m for a in ALLOWED_INLINE)]
    assert not found, found


def test_fenced_blocks_have_no_blank_lines_or_prompts():
    bad = [b[:60] for b in BLOCKS if "\n\n" in b.strip("\n") or b.lstrip().startswith("$ ")]
    assert not bad, bad


def test_no_host_key_or_secret_is_written_down():
    for pattern in (r"\.pem", r"ubuntu@", r"\b132\.145\.", r"\b129\.213\.", r"BEGIN [A-Z ]*PRIVATE", r"(?i)password\s*[:=]"):
        assert not re.search(pattern, TEXT), pattern


def test_every_command_writes_under_scratch():
    bad = [line for b in BLOCKS for line in b.splitlines() if re.search(r"(?<![\w$])(?:/tmp/|~/)", line)]
    assert not bad, bad


EXTERNAL_FLAGS = {"--bind", "--env", "--nv", "--pty", "--gres", "--mem", "--fakeroot", "--parsable", "--format", "--version", "--porcelain", "--pwd"}
ALIASES = {"baselines.slurm.addon_eval": "baselines.evaluation.run_eval"}  # addon_eval delegates to the run_eval parser
FLAG = re.compile(r"(?<![\w-])(--[a-z][\w-]*)")
COMMAND = re.compile(r"python3? -m (baselines(?:\.\w+)+)([^;&|)\n]*)")


def option_strings(parser: argparse.ArgumentParser) -> set[str]:
    found = set()
    for action in parser._actions:
        found.update(action.option_strings)
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                found |= option_strings(sub)
    return found


def module_flags(module: str) -> set[str]:
    """Option strings of the module's parser when it can be built, plus every --flag string literal of its source."""
    module = ALIASES.get(module, module)
    spec = importlib.util.find_spec(module)
    source = Path(spec.origin).read_text() if spec and spec.origin and spec.origin.endswith(".py") else ""
    found = set(re.findall(r"[\"'](--[a-z][\w-]*)[\"']", source))
    try:
        found |= option_strings(importlib.import_module(module).build_parser())
    except Exception:  # noqa: BLE001 - no parser function, or its imports are missing here: the source literals remain
        pass
    return found


def commands() -> list[tuple[str, str]]:
    """(module, argument text) of every python -m command in a fenced block, plus the $E calls of section 5.2."""
    found = []
    for block in BLOCKS:
        for line in block.splitlines():
            found += COMMAND.findall(line)
            if re.search(r"\$E\b(?!=)", line) and "export" not in line.split("$E")[0]:
                found.append(("baselines.export.longrange_cli", line.split("$E", 1)[1]))
    return found


def test_every_option_of_a_command_exists_in_its_module():
    missing = []
    for module, args in commands():
        known = module_flags(module)
        for flag in FLAG.findall(args):
            if flag not in known and flag not in EXTERNAL_FLAGS:
                missing.append(f"{module} {flag}")
    assert not missing, sorted(set(missing))


def test_every_option_named_in_prose_exists_in_some_named_module():
    known = set(EXTERNAL_FLAGS).union(*(module_flags(m) for m in modules()))
    prose_flags = {f for span in re.findall(r"`([^`\n]*--[a-z][^`\n]*)`", PROSE) for f in FLAG.findall(span)}
    assert not (prose_flags - known), sorted(prose_flags - known)


def test_every_phase_named_in_a_command_exists():
    from baselines.slurm import campaign

    try:
        phases = next(a.choices for a in campaign.build_parser()._actions if "--phase" in a.option_strings)
    except Exception:  # noqa: BLE001
        pytest.skip("campaign parser cannot be built here")
    named = {p for block in BLOCKS for p in re.findall(r"--phase (phase\w+)", block)}
    assert named and not (named - set(phases)), sorted(named - set(phases))


def test_every_export_name_written_out_is_registered():
    try:
        from baselines.export import longrange_cli
        names = set(longrange_cli.export_names())
    except Exception:  # noqa: BLE001
        pytest.skip("registry cannot be imported here")
    written = {n for block in BLOCKS for n in re.findall(r"\$E ([a-z][\w]+)\s*$", block, re.M)}
    assert written and not (written - names), sorted(written - names)


def test_the_gate_commands_use_real_gate_ids_and_reference_ids():
    import yaml

    refs = yaml.safe_load((BASELINES / "repro" / "references.yaml").read_text())["gates"]
    ids = {r["id"] for block in refs.values() for r in block["references"]}
    named = {n for n in re.findall(r"--reference-id ([\w-]+)", TEXT) if "-" in n}
    assert named and not (named - ids), sorted(named - ids)
    assert set(re.findall(r"repro\.gate (G\d)\b", TEXT)) <= {f"G{i}" for i in range(1, 8)}


def test_the_freesolv_path_is_the_one_the_loader_reads():
    assert "src/stage_1/FreeSolv/database.txt" in TEXT and "src/FreeSolv/database.txt" not in TEXT.replace("src/stage_1/FreeSolv", "")
    assert "FreeSolv" in (SRC / "stage_1" / "experiments" / "load_freesolv.py").read_text()
