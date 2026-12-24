# Tests for src/baselines/provenance/env_manifest.py: collected fields and the subprocess probes
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.provenance import env_manifest
from baselines.tests.env_manifest_fixtures import EXPECTED_KEYS, EXPECTED_SLURM_KEYS, FAKE_COMMIT, fake_run_factory


def test_collect_returns_json_serialisable_dict_with_expected_keys(monkeypatch):
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({
        "rev-parse": FAKE_COMMIT, "status": "", "nvidia-smi": "550.54.15", "pip": "numpy==1.26.4\ntorch==2.3.0",
    }))
    manifest = env_manifest.collect()
    assert set(manifest) == EXPECTED_KEYS
    assert json.loads(json.dumps(manifest)) == manifest


def test_collect_field_types():
    manifest = env_manifest.collect()
    # platform.python_version() may append a build suffix (e.g. "3.12.3+"), so compare the numeric prefix.
    assert manifest["python_version"].startswith(".".join(str(v) for v in sys.version_info[:3]))
    assert isinstance(manifest["hostname"], str) and manifest["hostname"]
    assert isinstance(manifest["cuda_available"], bool)
    assert isinstance(manifest["gpus"], list)
    assert isinstance(manifest["pip_freeze"], list)
    assert set(manifest["git"]) == {"commit", "dirty"}
    assert set(manifest["slurm"]) == EXPECTED_SLURM_KEYS


def test_collect_reports_probe_results_from_run_helper(monkeypatch):
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({
        "rev-parse": FAKE_COMMIT, "status": " M file.py", "nvidia-smi": "550.54.15", "pip": "numpy==1.26.4\ntorch==2.3.0",
    }))
    manifest = env_manifest.collect()
    assert manifest["git"] == {"commit": FAKE_COMMIT, "dirty": True}
    assert manifest["nvidia_driver_version"] == "550.54.15"
    assert manifest["pip_freeze"] == ["numpy==1.26.4", "torch==2.3.0"]


def test_git_info_clean_tree_is_dirty_false(monkeypatch):
    # `git status --porcelain` prints nothing for a clean tree; that is "known clean", not "unknown".
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({"rev-parse": FAKE_COMMIT, "status": ""}))
    assert env_manifest._git_info() == {"commit": FAKE_COMMIT, "dirty": False}


def test_git_info_uses_given_repo_dir_in_both_git_commands(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({"rev-parse": FAKE_COMMIT, "status": ""}, calls))
    env_manifest._git_info("/some/repo")
    assert ["git", "-C", "/some/repo", "rev-parse", "HEAD"] in calls
    assert ["git", "-C", "/some/repo", "status", "--porcelain"] in calls


def test_git_info_default_dir_is_the_provenance_package_dir(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({}, calls))
    env_manifest._git_info()
    expected_dir = os.path.dirname(os.path.abspath(env_manifest.__file__))
    assert all(cmd[2] == expected_dir for cmd in calls)


def test_collect_passes_repo_dir_through_to_git(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({}, calls))
    env_manifest.collect(repo_dir="/another/repo")
    assert any(cmd[:3] == ["git", "-C", "/another/repo"] for cmd in calls)


def test_nvidia_smi_query_command(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({"nvidia-smi": "550.54.15"}, calls))
    assert env_manifest._driver_version() == "550.54.15"
    assert calls == [["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]]


def test_pip_freeze_uses_current_interpreter_and_splits_lines(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({"pip": "a==1\nb==2"}, calls))
    assert env_manifest._pip_freeze() == ["a==1", "b==2"]
    assert calls == [[sys.executable, "-m", "pip", "freeze"]]


@pytest.mark.parametrize("pip_output", [None, ""])
def test_pip_freeze_empty_when_unavailable(monkeypatch, pip_output):
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({"pip": pip_output}))
    assert env_manifest._pip_freeze() == []


def test_collect_degrades_gracefully_when_subprocess_binaries_are_missing(monkeypatch):
    def raise_file_not_found(*args, **kwargs):
        raise FileNotFoundError("no such executable")

    platform.platform()  # warm platform's internal cache, which may itself shell out on some systems
    monkeypatch.setattr(subprocess, "run", raise_file_not_found)
    manifest = env_manifest.collect()
    assert set(manifest) == EXPECTED_KEYS
    assert manifest["nvidia_driver_version"] is None
    assert manifest["git"] == {"commit": None, "dirty": None}
    assert manifest["pip_freeze"] == []
    json.dumps(manifest)


def test_collect_degrades_gracefully_when_run_helper_returns_none(monkeypatch):
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    manifest = env_manifest.collect()
    assert manifest["nvidia_driver_version"] is None
    assert manifest["git"] == {"commit": None, "dirty": None}
    assert manifest["pip_freeze"] == []
    assert manifest["hostname"]


@pytest.mark.parametrize("error", [
    FileNotFoundError("missing"),
    subprocess.CalledProcessError(returncode=128, cmd=["git"]),
    subprocess.TimeoutExpired(cmd=["nvidia-smi"], timeout=15),
    PermissionError("denied"),
])
def test_run_returns_none_on_any_subprocess_failure(monkeypatch, error):
    def failing_run(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", failing_run)
    assert env_manifest._run(["anything"]) is None


def test_run_returns_stripped_stdout_and_passes_safe_arguments(monkeypatch):
    seen: dict = {}

    def fake_subprocess_run(cmd, **kwargs):
        seen["cmd"], seen["kwargs"] = cmd, kwargs
        return SimpleNamespace(stdout="  abc123 \n")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    assert env_manifest._run(["git", "rev-parse", "HEAD"]) == "abc123"
    assert seen["cmd"] == ["git", "rev-parse", "HEAD"]
    assert seen["kwargs"]["check"] is True
    assert seen["kwargs"]["capture_output"] is True
    assert seen["kwargs"]["text"] is True
    assert seen["kwargs"]["timeout"] == 15


def test_run_real_subprocess_success_and_failure_and_missing_binary():
    assert env_manifest._run([sys.executable, "-c", "print('hello')"]) == "hello"
    assert env_manifest._run([sys.executable, "-c", "import sys; sys.exit(3)"]) is None
    assert env_manifest._run(["definitely-not-a-real-binary-xyz"]) is None
