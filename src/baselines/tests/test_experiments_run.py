"""CLI: --list, --dry-run line format and failure exit codes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments import registry
from baselines.experiments.run import main


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_list_shows_every_id(capsys):
    code, out, _ = run(capsys, "--list")
    assert code == 0 and [line.split(" | ")[0] for line in out.splitlines()] == list(registry.EXPERIMENTS)


@pytest.mark.parametrize("exp_id", list(registry.EXPERIMENTS))
def test_every_id_dry_runs_with_one_line_per_task(capsys, exp_id):
    code, out, _ = run(capsys, exp_id, "--dry-run")
    lines = out.splitlines()
    assert code == 0 and lines[0].startswith(f"# {exp_id}:")
    assert len(lines) - 1 == len(registry.expand(exp_id))
    assert all(line.count(" | ") >= 5 for line in lines[1:])


def test_dry_run_line_names_model_dataset_split_seed_resource(capsys):
    _, out, _ = run(capsys, "E2c", "--dry-run")
    assert out.splitlines()[1].startswith("E2c | mace | random_charges_random_80_10_10 | random_80_10_10 | seed 0 | gpu_medium |")


def test_json_records_round_trip(capsys):
    _, out, _ = run(capsys, "E4", "--dry-run", "--json")
    records = [json.loads(line) for line in out.splitlines()]
    assert len(records) == 240 and {"task_id", "model", "dataset", "seed"} <= set(records[0])


def test_unknown_and_dropped_ids_exit_2(capsys):
    code, _, err = run(capsys, "E7", "--dry-run")
    assert code == 2 and "unknown experiment id 'E7'" in err
    code, _, err = run(capsys, "E2h", "--dry-run")
    assert code == 2 and "dropped" in err


def test_missing_id_and_missing_dry_run_exit_2(capsys):
    assert run(capsys)[0] == 2
    code, _, err = run(capsys, "E2c")
    assert code == 2 and "--dry-run" in err


def test_deferred_header(capsys):
    _, out, _ = run(capsys, "E5", "--dry-run")
    assert "deferred" in out.splitlines()[0]


def test_manifest_missing_entry_exits_2(capsys, tmp_path):
    manifest = registry.load_manifest()
    manifest["entries"] = [e for e in manifest["entries"] if e["id"] != "E2b"]
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    code, _, err = run(capsys, "E2b", "--dry-run", "--manifest", str(path))
    assert code == 2 and "data manifest" in err
