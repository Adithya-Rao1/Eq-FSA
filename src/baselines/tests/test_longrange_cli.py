# Exporter CLI: name table, missing-input errors and dispatch to the right exporter with the runbook's arguments (exporters stubbed; real data counts are checked on the box).
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

pytest.importorskip("ase")
pytest.importorskip("torch")

from baselines.export import longrange_cli as cli  # noqa: E402
from baselines.export import longrange_export as lx  # noqa: E402

EXPECTED = {
    "dimer_CC_fixed_train_test", "dimer_CA_fixed_train_test", "dimer_PA_fixed_train_test", "dimer_CP_fixed_train_test", "dimer_PP_fixed_train_test",
    "dimer_AA_fixed_train_test", "sn2_dissimilar_90_10", "random_charges_random_80_10_10", "nacl_liquid_mlab_80_10_10", "ko_c10_random_90_10",
    "ko_ag3_random_90_10", "ko_nacl_random_90_10", "ko_aumgo_random_90_10", "water_random_80_10_10", "water_rpbe_test_50", "dipeptides_glu_arg_test",
    "dipeptides_crosscheck",
}
FAKE = {"splits": {"train": {"n": 1}, "val": {"n": 2}, "test": {"n": 3}}}


def _touch_inputs(root: Path, name: str) -> None:
    for rel in cli.export_names()[name]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")


def test_every_exporter_has_a_name_and_list_prints_them(capsys):
    assert set(cli.export_names()) == EXPECTED
    assert cli.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in EXPECTED) and "spice/SPICE.hdf5" in out


def test_missing_input_file_is_named(tmp_path, capsys):
    assert cli.main(["ko_c10_random_90_10", "--data-root", str(tmp_path), "--out", str(tmp_path / "o")]) == 2
    assert f"missing input file for ko_c10_random_90_10: {tmp_path / 'longrange/e2e_ko/both.xyz'}" in capsys.readouterr().err


def test_unknown_name_and_no_name_fail(tmp_path, capsys):
    assert cli.main(["nope", "--data-root", str(tmp_path)]) == 2 and "unknown export name" in capsys.readouterr().err
    assert cli.main([]) == 2


@pytest.mark.parametrize("name, func, check", [
    ("sn2_dissimilar_90_10", "export_sn2", lambda a, k: a[0].endswith("longrange/e2b/sn2_reactions.npz")),
    ("random_charges_random_80_10_10", "export_random_charges", lambda a, k: a[0].endswith("longrange/e2c_random_charge/random_charge.xyz")),
    ("nacl_liquid_mlab_80_10_10", "export_nacl", lambda a, k: True),
    ("water_random_80_10_10", "export_water", lambda a, k: True),
    ("water_rpbe_test_50", "export_water_rpbe", lambda a, k: True),
    ("dipeptides_glu_arg_test", "export_dipeptides_spice", lambda a, k: True),
    ("dipeptides_crosscheck", "export_dipeptides_xyz", lambda a, k: True),
    ("dimer_PA_fixed_train_test", "export_dimers", lambda a, k: k["dimer_cfg"].classes == {3: "PA"}),
    ("ko_ag3_random_90_10", "export_ko", lambda a, k: a[0] == "ko_ag3"),
    ("ko_aumgo_random_90_10", "export_ko", lambda a, k: a[0] == "ko_aumgo"),
])
def test_dispatch_and_seed(tmp_path, monkeypatch, capsys, name, func, check):
    calls = []
    monkeypatch.setattr(lx, func, lambda *a, **k: calls.append((a, k)) or FAKE)
    _touch_inputs(tmp_path / "data", name)
    assert cli.main([name, "--data-root", str(tmp_path / "data"), "--out", str(tmp_path / "o"), "--seed", "7"]) == 0
    (args, kwargs), = calls
    cfg = next(v for v in (*args, *kwargs.values()) if isinstance(v, lx.ExportConfig))
    assert cfg.seed == 7 and check(args, kwargs)
    assert f"{name}: {{'train': 1, 'val': 2, 'test': 3}}" in capsys.readouterr().out


def test_default_out_is_exports_beside_the_data_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lx, "export_water", lambda out, *a, **k: FAKE)
    _touch_inputs(tmp_path / "data", "water_random_80_10_10")
    assert cli.main(["water_random_80_10_10", "--data-root", str(tmp_path / "data")]) == 0
    assert f"-> {tmp_path / 'exports' / 'water_random_80_10_10'}" in capsys.readouterr().out
