# The requested batch size is capped at the number of train frames (E2a has 9) and the effective value is recorded; wrappers receive the clamped value.
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("ase")
pytest.importorskip("yaml")

import yaml  # noqa: E402

from baselines.evaluation import run_eval  # noqa: E402
from baselines.export import export_splits as es  # noqa: E402
from baselines.tests.test_nequip_wrapper import FakeDS  # noqa: E402
from baselines.trainers import batch_clamp as bc  # noqa: E402
from baselines.trainers import nequip_wrapper as nw  # noqa: E402


def _export(tmp_path, monkeypatch):
    ds = tuple(FakeDS(n, True, False, i) for i, n in enumerate((9, 1, 3)))  # the E2a sizes
    monkeypatch.setattr(es, "load_splits", lambda *a: ds)
    out = str(tmp_path / "data")
    es.export_splits("x", "s", "root", out)
    return out


def test_clamp_caps_at_n_train_records_both_values_and_leaves_smaller_requests_alone(tmp_path, monkeypatch, capsys):
    data = _export(tmp_path, monkeypatch)
    kw = {"batch_size": 32}
    assert bc.clamp_batch_size(kw, 5, data, str(tmp_path / "r")) == 9 and kw["batch_size"] == 9
    assert bc.read_batch_size(str(tmp_path / "r")) == {"requested": 32, "effective": 9, "n_train": 9, "n_val": 1}
    assert "exceeds the 9 train frames" in capsys.readouterr().err
    kw = {}
    assert bc.clamp_batch_size(kw, 5, data, str(tmp_path / "s")) == 5 and bc.read_batch_size(str(tmp_path / "s"))["requested"] == 5


def test_no_export_means_no_clamp_and_no_file(tmp_path):
    kw = {"batch_size": 32}
    assert bc.clamp_batch_size(kw, 5, str(tmp_path / "missing"), str(tmp_path / "r")) == 32 and bc.read_batch_size(str(tmp_path / "r")) is None


def test_train_fraction_subset_is_what_the_batch_is_capped_at(tmp_path, monkeypatch):
    data = _export(tmp_path, monkeypatch)
    assert nw.run("nequip", data, str(tmp_path / "r"), 0, dry_run=True, train_fraction=0.25, batch_size=10) == 0
    assert bc.read_batch_size(str(tmp_path / "r")) == {"requested": 10, "effective": 3, "n_train": 3, "n_val": 1}
    assert yaml.safe_load(open(tmp_path / "r" / "config.yaml"))["batch_size"] == 3


def test_nequip_and_allegro_get_the_clamped_batch(tmp_path, monkeypatch):
    data = _export(tmp_path, monkeypatch)
    for model in ("nequip", "allegro"):
        assert nw.run(model, data, str(tmp_path / model), 0, dry_run=True, batch_size=32) == 0
        cfg = yaml.safe_load(open(tmp_path / model / "config.yaml"))
        assert cfg["batch_size"] == 9 and cfg["validation_batch_size"] == 9


def test_mace_family_commands_carry_the_clamped_batch(tmp_path, monkeypatch, capsys):
    data = _export(tmp_path, monkeypatch)
    from baselines.trainers import mace_wrapper as mw

    assert mw.run(data, str(tmp_path / "m"), 0, dry_run=True, batch_size=32) == 0
    cmd = capsys.readouterr().out
    assert "--batch_size 9 " in cmd and "--valid_batch_size 9 " in cmd
    for name in ("mace_les", "mace_rsa", "mace_ewald"):
        try:
            mod = __import__(f"baselines.trainers.{name}", fromlist=["run"])
        except ImportError:
            continue
        assert mod.run(data, str(tmp_path / name), 0, dry_run=True, batch_size=10) == 0
        assert "--batch_size 9" in capsys.readouterr().out and bc.read_batch_size(str(tmp_path / name))["effective"] == 9


def test_lorem_options_carry_the_clamped_batch(tmp_path, monkeypatch):
    from baselines.trainers import lorem_wrapper as lw

    data = _export(tmp_path, monkeypatch)
    assert lw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--device", "cpu", "--batch-size", "32", "--dry-run"]) == 0
    assert yaml.safe_load(open(tmp_path / "r" / lw.OPTIONS_FILE))["architecture"]["training"]["batch_size"] == 9


def test_fairchem_config_carries_the_clamped_batch(tmp_path, monkeypatch):
    from baselines.trainers import fairchem_wrapper as fw

    data = _export(tmp_path, monkeypatch)
    assert fw.run(data, str(tmp_path / "r"), 0, dry_run=True, cutoff=3.0, device="cpu", batch_size=32) == 0
    cfg = yaml.safe_load(open(tmp_path / "r" / "config.yml"))
    assert cfg["optim"]["batch_size"] == 9 and cfg["optim"]["eval_batch_size"] == 9


def test_hdnnp4g_dry_run_prints_the_clamped_batch_and_creates_nothing(tmp_path, monkeypatch, capsys):
    from baselines.trainers import hdnnp4g_wrapper as hw

    data = _export(tmp_path, monkeypatch)
    run = tmp_path / "r"
    assert hw.main(["--data-dir", data, "--run-dir", str(run), "--batch-size", "32", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["train"]["batch_size"] == 9 and not run.exists()


def test_schnetpack_family_gets_the_clamped_batch(tmp_path, monkeypatch):
    from baselines.trainers import schnetpack_wrapper as sw
    from baselines.trainers.spk_launch import ensure_schnetpack_importable

    ensure_schnetpack_importable()
    pytest.importorskip("schnetpack")
    data = _export(tmp_path, monkeypatch)
    assert sw.run("schnet", data, str(tmp_path / "r"), 0, dry_run=True, batch_size=10) == 0
    assert bc.read_batch_size(str(tmp_path / "r"))["effective"] == 9
    assert "batch_size: 9" in "".join(open(p).read() for p in _yaml_files(tmp_path / "r"))


def _yaml_files(root):
    return [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith((".yaml", ".yml"))]


def test_metrics_provenance_config_reports_the_effective_batch(tmp_path, monkeypatch):
    from baselines.tests.test_run_eval_train_fraction import _export as export_tiny, Zero

    export_tiny(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / bc.BATCH_FILE).write_text(json.dumps({"requested": 32, "effective": 3, "n_train": 3, "n_val": 2}))
    monkeypatch.setattr(run_eval, "build_calculator", lambda *a: Zero())
    out = run_dir / "metrics.json"
    run_eval.evaluate_run("mace", str(tmp_path), str(run_dir), "cpu", seed=1, out_path=str(out))
    assert json.loads(out.read_text())["provenance"]["config"]["batch_size"]["effective"] == 3
