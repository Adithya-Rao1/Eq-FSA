"""--train-fraction: the shared subset helper and, per wrapper, that the command or config trains on exactly ceil(fraction * n) frames."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

pytest.importorskip("ase")
yaml = pytest.importorskip("yaml")

from baselines.export.extxyz import read_extxyz  # noqa: E402
from baselines.tests.test_nequip_wrapper import _export  # noqa: E402  (fake dataset -> exported splits, 9 train / 3 val / 3 test)
from baselines.trainers import train_fraction as tf  # noqa: E402

FRACTION, N_SUB = 0.5, 5  # ceil(0.5 * 9)


def _frames(path):
    return len(read_extxyz(path))


def _same_text_blocks(subset_path, full_path, indices):
    full = open(full_path).read().splitlines()
    blocks, i = [], 0
    while i < len(full):
        n = int(full[i])
        blocks.append("\n".join(full[i:i + n + 2]))
        i += n + 2
    return open(subset_path).read().strip("\n") == "\n".join(blocks[j] for j in indices)


@pytest.mark.parametrize("n,fraction,expected", [(9, 0.5, 5), (30, 0.1, 3), (100, 0.01, 1), (3, 1.0, 3), (10, 0.25, 3), (1, 0.1, 1), (0, 0.5, 0)])
def test_subset_size_is_ceil_with_at_least_one(n, fraction, expected):
    idx = tf.subset_indices(n, fraction, 0)
    assert len(idx) == expected == (0 if n == 0 else max(1, math.ceil(round(fraction * n, 9)))) and idx == sorted(idx) and len(set(idx)) == len(idx)


def test_subsets_are_deterministic_seed_dependent_and_nested():
    a = tf.subset_indices(200, 0.2, 3)
    assert a == tf.subset_indices(200, 0.2, 3) and a != tf.subset_indices(200, 0.2, 4)
    fractions = [0.05, 0.1, 0.2, 0.5, 1.0]
    sets = [set(tf.subset_indices(200, f, 3)) for f in fractions]
    assert all(small <= big for small, big in zip(sets, sets[1:])) and sets[-1] == set(range(200))


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan")])
def test_fraction_outside_the_unit_interval_is_rejected(bad):
    with pytest.raises(ValueError, match="fraction"):
        tf.check_fraction(bad)


def test_fraction_one_changes_nothing(tmp_path, monkeypatch):
    data = _export(tmp_path, monkeypatch)
    run = tmp_path / "run"
    assert tf.prepare_data_dir(data, str(run), 1.0, 0) == data and not run.exists() and tf.record_fields(str(run), 1.0) == {}


def test_prepared_directory_holds_a_text_identical_subset_and_untouched_val_and_test(tmp_path, monkeypatch):
    data = _export(tmp_path, monkeypatch)
    run = str(tmp_path / "run")
    out = tf.prepare_data_dir(data, run, FRACTION, 2)
    idx = tf.subset_indices(9, FRACTION, 2)
    assert _frames(os.path.join(out, "train.xyz")) == N_SUB == len(idx) and _same_text_blocks(os.path.join(out, "train.xyz"), os.path.join(data, "train.xyz"), idx)
    for name in ("val", "test"):
        assert os.path.realpath(os.path.join(out, f"{name}.xyz")) == os.path.realpath(os.path.join(data, f"{name}.xyz"))
    rec = json.load(open(os.path.join(out, "split.json")))
    assert rec["splits"]["train"]["n"] == N_SUB and rec["splits"]["val"]["n"] == 3 and rec["species"] and rec["train_subset"]["n_train_source"] == 9
    assert tf.record_fields(run, FRACTION) == {"train_fraction": FRACTION, "seed": 2, "n_train": N_SUB, "n_train_source": 9}
    assert len(json.load(open(os.path.join(data, "split.json")))["splits"]) == 3 and _frames(os.path.join(data, "train.xyz")) == 9


def test_a_restarted_run_gets_the_identical_subset_without_rewriting_it(tmp_path, monkeypatch):
    data = _export(tmp_path, monkeypatch)
    run = str(tmp_path / "run")
    out = tf.prepare_data_dir(data, run, FRACTION, 1)
    first, stamp = open(os.path.join(out, "train.xyz")).read(), os.stat(os.path.join(out, "train.xyz")).st_mtime_ns
    assert tf.prepare_data_dir(data, run, FRACTION, 1) == out
    assert open(os.path.join(out, "train.xyz")).read() == first and os.stat(os.path.join(out, "train.xyz")).st_mtime_ns == stamp
    other = tf.prepare_data_dir(data, run, FRACTION, 2)  # a different seed in the same run directory replaces it
    assert other == out and open(os.path.join(out, "train.xyz")).read() != first


def test_frame_count_mismatch_with_split_json_is_an_error(tmp_path, monkeypatch):
    data = _export(tmp_path, monkeypatch)
    meta = json.load(open(os.path.join(data, "split.json")))
    meta["splits"]["train"]["n"] = 10
    json.dump(meta, open(os.path.join(data, "split.json"), "w"))
    with pytest.raises(ValueError, match="split.json says"):
        tf.prepare_data_dir(data, str(tmp_path / "run"), 0.5, 0)


def _train_file_from_mace_output(capsys):
    cmd = capsys.readouterr().out.split()
    return cmd[cmd.index("--train_file") + 1]


def test_mace_command_reads_the_subset(tmp_path, monkeypatch, capsys):
    from baselines.trainers import mace_wrapper as mw

    data = _export(tmp_path, monkeypatch)
    assert mw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", "--train-fraction", str(FRACTION)]) == 0
    assert _frames(_train_file_from_mace_output(capsys)) == N_SUB
    assert mw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r2"), "--dry-run"]) == 0
    assert _train_file_from_mace_output(capsys) == os.path.join(data, "train.xyz") and not (tmp_path / "r2" / tf.SUBSET_DIR).exists()


@pytest.mark.parametrize("module", ["mace_les", "mace_rsa", "mace_ewald"])
def test_mace_addons_read_the_subset(tmp_path, monkeypatch, capsys, module):
    pytest.importorskip("mace")
    import importlib

    mod = importlib.import_module(f"baselines.trainers.{module}")
    data = _export(tmp_path, monkeypatch)
    assert mod.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", "--train-fraction", str(FRACTION)]) == 0
    assert _frames(_train_file_from_mace_output(capsys)) == N_SUB


@pytest.mark.parametrize("model", ["nequip", "allegro"])
def test_nequip_config_points_at_the_subset(tmp_path, monkeypatch, model):
    from baselines.trainers import nequip_wrapper as nw

    data = _export(tmp_path, monkeypatch)
    assert nw.main(["--model", model, "--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", "--train-fraction", str(FRACTION)]) == 0
    cfg = yaml.safe_load(open(tmp_path / "r" / "config.yaml"))
    assert (cfg["n_train"], cfg["n_val"]) == (N_SUB, 3) and _frames(cfg["dataset_file_name"]) == N_SUB
    assert cfg["validation_dataset_file_name"].endswith("val.xyz") and _frames(cfg["validation_dataset_file_name"]) == 3


@pytest.mark.parametrize("module,model", [("schnetpack_wrapper", ["--model", "schnet"]), ("schnetpack_wrapper", ["--model", "painn"]), ("painn_les", []), ("painn_rsa", []),
                                          ("painn_ewald", [])])
def test_schnetpack_family_builds_the_database_from_the_subset(tmp_path, monkeypatch, module, model):
    import importlib

    from baselines.trainers.spk_launch import ensure_schnetpack_importable

    ensure_schnetpack_importable()
    pytest.importorskip("schnetpack")
    mod = importlib.import_module(f"baselines.trainers.{module}")
    data = _export(tmp_path, monkeypatch)
    run = tmp_path / "r"
    assert mod.main([*model, "--data-dir", data, "--run-dir", str(run), "--dry-run", "--train-fraction", str(FRACTION)]) == 0
    split = np.load(run / "spk_data" / "split.npz")
    assert (len(split["train_idx"]), len(split["val_idx"]), len(split["test_idx"])) == (N_SUB, 3, 3)
    meta = json.load(open(run / "wrapper.json"))
    assert meta["train_fraction"] == FRACTION and meta["n_train"] == N_SUB and meta["n_train_source"] == 9


def test_fairchem_databases_are_built_from_the_subset(tmp_path, monkeypatch):
    ase_db = pytest.importorskip("ase.db")
    from baselines.trainers import fairchem_wrapper as fw

    data = _export(tmp_path, monkeypatch)
    assert fw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", "--train-fraction", str(FRACTION), "--cutoff", "3.0"]) == 0
    counts = {n: ase_db.connect(str(tmp_path / "r" / "fc_data" / f"{n}.db")).count() for n in ("train", "val", "test")}
    assert counts == {"train": N_SUB, "val": 3, "test": 3}
    assert json.load(open(tmp_path / "r" / "wrapper.json"))["n_train"] == N_SUB


def test_lorem_options_point_at_the_subset(tmp_path, monkeypatch):
    from baselines.trainers import lorem_wrapper as lw

    data = _export(tmp_path, monkeypatch)
    assert lw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", "--device", "cpu", "--train-fraction", str(FRACTION)]) == 0
    opts = yaml.safe_load(open(tmp_path / "r" / "options.yaml"))
    assert _frames(opts["training_set"]["systems"]["read_from"]) == N_SUB and _frames(opts["validation_set"]["systems"]["read_from"]) == 3
    assert json.load(open(tmp_path / "r" / "wrapper.json"))["n_train"] == N_SUB


def test_lode_dry_run_loads_the_subset(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    from baselines.trainers import lode_wrapper as lw

    data = _export(tmp_path, monkeypatch)
    small = ["--device", "cpu", "--r-cut", "3.0", "--n-radial-sr", "3", "--l-max", "1", "--n-radial-lr", "2", "--hidden", "8"]
    assert lw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", *small, "--train-fraction", str(FRACTION)]) == 0
    assert f"{N_SUB} train / 3 val frames" in capsys.readouterr().out


def test_hdnnp4g_dry_run_records_the_subset(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    from baselines.trainers import hdnnp4g_wrapper as hw

    data = _export(tmp_path, monkeypatch)
    assert hw.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", "--train-fraction", str(FRACTION)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["train_fraction"] == FRACTION and out["n_train"] == N_SUB


@pytest.mark.parametrize("bad", ["0", "1.2", "x"])
def test_cli_rejects_a_bad_fraction(tmp_path, monkeypatch, bad):
    from baselines.trainers import mace_wrapper as mw

    with pytest.raises(SystemExit):
        mw.main(["--data-dir", "D", "--run-dir", str(tmp_path), "--train-fraction", bad])
