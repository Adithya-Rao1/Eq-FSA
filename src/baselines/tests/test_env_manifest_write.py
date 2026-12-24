# Tests for src/baselines/provenance/env_manifest.py: GPU info, container digest, Slurm context, write(), and the image definitions that write the digest
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.provenance import env_manifest
from baselines.tests.env_manifest_fixtures import EXPECTED_KEYS, EXPECTED_SLURM_KEYS, FAKE_COMMIT, clear_slurm_env, fake_run_factory


def test_gpu_info_empty_without_devices(monkeypatch):
    monkeypatch.setattr(env_manifest.torch.cuda, "device_count", lambda: 0)
    assert env_manifest._gpu_info() == []


def test_gpu_info_reports_each_device(monkeypatch):
    fake_props = {
        0: SimpleNamespace(name="Fake A100", total_memory=40 * 2**30, multi_processor_count=108),
        1: SimpleNamespace(name="Fake H100", total_memory=80 * 2**30, multi_processor_count=132),
    }
    monkeypatch.setattr(env_manifest.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(env_manifest.torch.cuda, "get_device_properties", lambda i: fake_props[i])
    assert env_manifest._gpu_info() == [
        {"index": 0, "name": "Fake A100", "total_memory_bytes": 40 * 2**30, "multi_processor_count": 108},
        {"index": 1, "name": "Fake H100", "total_memory_bytes": 80 * 2**30, "multi_processor_count": 132},
    ]


def test_container_digest_read_and_stripped_when_present(monkeypatch, tmp_path):
    digest_file = tmp_path / "image_digest.txt"
    digest_file.write_text("sha256:deadbeef\n")
    monkeypatch.setattr(env_manifest, "_CONTAINER_DIGEST_FILE", str(digest_file))
    assert env_manifest._container_digest() == "sha256:deadbeef"
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    assert env_manifest.collect()["container_image_digest"] == "sha256:deadbeef"


def test_container_digest_none_when_file_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(env_manifest, "_CONTAINER_DIGEST_FILE", str(tmp_path / "does_not_exist.txt"))
    assert env_manifest._container_digest() is None
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    assert env_manifest.collect()["container_image_digest"] is None


def test_container_digest_none_when_path_is_a_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(env_manifest, "_CONTAINER_DIGEST_FILE", str(tmp_path))
    assert env_manifest._container_digest() is None


def test_container_digest_default_path_is_the_image_build_location():
    assert env_manifest._CONTAINER_DIGEST_FILE == "/opt/image_digest.txt"


def test_slurm_context_reflects_environment(monkeypatch):
    clear_slurm_env(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "424242")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpu")
    monkeypatch.setenv("SLURMD_NODENAME", "node07")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "4")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    expected = {
        "SLURM_JOB_ID": "424242", "SLURM_JOB_PARTITION": "gpu", "SLURMD_NODENAME": "node07",
        "SLURM_CPUS_PER_TASK": "16", "SLURM_GPUS_ON_NODE": "4", "SLURM_NTASKS": "1",
    }
    assert env_manifest._slurm_context() == expected
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    assert env_manifest.collect()["slurm"] == expected


def test_slurm_context_all_none_outside_slurm(monkeypatch):
    clear_slurm_env(monkeypatch)
    assert env_manifest._slurm_context() == {name: None for name in EXPECTED_SLURM_KEYS}


def test_slurm_context_partial_environment(monkeypatch):
    clear_slurm_env(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    context = env_manifest._slurm_context()
    assert context["SLURM_JOB_ID"] == "7"
    assert context["SLURM_NTASKS"] is None


def test_write_creates_valid_json_at_run_dir_env_manifest_json(monkeypatch, tmp_path):
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({"rev-parse": FAKE_COMMIT, "status": ""}))
    run_dir = str(tmp_path / "run")
    returned = env_manifest.write(run_dir)
    path = os.path.join(run_dir, "env_manifest.json")
    assert os.path.isfile(path)
    with open(path) as f:
        on_disk = json.load(f)
    assert set(on_disk) == EXPECTED_KEYS
    assert on_disk == json.loads(json.dumps(returned, default=str))
    assert on_disk["git"] == {"commit": FAKE_COMMIT, "dirty": False}


def test_write_creates_missing_nested_run_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    run_dir = str(tmp_path / "a" / "b" / "c")
    env_manifest.write(run_dir)
    assert os.path.isfile(os.path.join(run_dir, "env_manifest.json"))


def test_write_overwrites_existing_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    run_dir = str(tmp_path)
    (tmp_path / "env_manifest.json").write_text("stale")
    env_manifest.write(run_dir)
    with open(tmp_path / "env_manifest.json") as f:
        assert set(json.load(f)) == EXPECTED_KEYS


def test_write_stringifies_non_json_native_values_instead_of_raising(monkeypatch, tmp_path):
    monkeypatch.setattr(env_manifest, "_run", lambda cmd: None)
    monkeypatch.setattr(env_manifest, "_container_digest", lambda: Path("/opt/odd"))
    env_manifest.write(str(tmp_path))
    with open(tmp_path / "env_manifest.json") as f:
        assert json.load(f)["container_image_digest"] == "/opt/odd"


def test_write_passes_repo_dir_through(monkeypatch, tmp_path):
    calls: list[list[str]] = []
    monkeypatch.setattr(env_manifest, "_run", fake_run_factory({}, calls))
    env_manifest.write(str(tmp_path), repo_dir="/pinned/repo")
    assert any(cmd[:3] == ["git", "-C", "/pinned/repo"] for cmd in calls)


_CONTAINERS = Path(__file__).resolve().parents[1] / "containers"
_IMAGES = ("mlip-legacy", "mlip-mpnn", "mlip-transformer", "mlip-classical", "mlip-lode", "mlip-lorem")


@pytest.mark.parametrize("image", _IMAGES)
def test_every_image_definition_writes_the_placeholder_digest_where_the_manifest_reads_it(image):
    text = (_CONTAINERS / f"{image}.def").read_text()
    assert f'echo "UNVERIFIED-BUILD" > {env_manifest._CONTAINER_DIGEST_FILE}' in text and "PYTHONPATH=/work/src" in text


def test_build_script_covers_exactly_the_images_with_a_definition_except_the_unbuilt_foundation_one():
    import re

    built = re.search(r"^IMAGES=\((.*)\)$", (_CONTAINERS / "build_and_verify.sh").read_text(), re.M).group(1).split()
    defined = sorted(p.stem for p in _CONTAINERS.glob("*.def"))
    assert sorted(built) == sorted(_IMAGES) and sorted(set(defined) - set(built)) == ["mlip-foundation"]
