from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
torch = pytest.importorskip("torch")

from baselines.datasets import ko_sets as ko  # noqa: E402
from baselines.datasets.water import data_root, load_manifest  # noqa: E402
from baselines.export import longrange_export as lx  # noqa: E402
from baselines.export.extxyz import CHARGES_KEY, FORCES_KEY, format_frame, frame_charge, read_extxyz, write_extxyz  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_data import CHARGES_KEY as HDNNP_CHARGES_KEY  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_data import load_frames  # noqa: E402

OLD_FULL = ('2\nLattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0" Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=-1.5 pbc="T T T" total_charge=0.0 a=b\n'
            'O 0.0000000000 0.0000000000 0.0000000000 0.1000000000 0.0000000000 0.0000000000\nH 0.9600000000 0.0000000000 0.1000000000 -0.1000000000 0.0000000000 0.0000000000\n')
OLD_BARE = '2\nProperties=species:S:1:pos:R:3 REF_energy=-1.5 pbc="F F F"\nO 0.0000000000 0.0000000000 0.0000000000\nH 0.9600000000 0.0000000000 0.1000000000\n'
POS = np.array([[0, 0, 0], [0.96, 0, 0.1]], dtype=float)
FORCES = np.array([[0.1, 0, 0], [-0.1, 0, 0]])


def test_frames_without_charges_are_byte_identical_to_the_old_format():
    assert format_frame([8, 1], POS, -1.5, FORCES, {"a": "b"}, 0.0, np.eye(3) * 5, [True] * 3) == OLD_FULL
    assert format_frame([8, 1], POS, -1.5) == OLD_BARE


def test_charges_round_trip_and_match_the_hdnnp_reader_key(tmp_path):
    assert CHARGES_KEY == HDNNP_CHARGES_KEY
    q = np.array([-0.3141592653, 0.3141592653])
    path = str(tmp_path / "a.xyz")
    write_extxyz(path, [{"atomic_numbers": [8, 1], "positions": POS, "energy": -1.5, "forces": FORCES, "charge": 0.0, "charges": q, "cell": np.eye(3) * 5,
                         "pbc": [True] * 3}])
    atoms = read_extxyz(path)[0]
    assert np.array_equal(atoms.arrays[CHARGES_KEY], q) and FORCES_KEY in atoms.arrays and atoms.pbc.all()
    frame = load_frames(path)[0]
    assert np.array_equal(frame.charges, q) and frame.charge == 0.0 and frame.cell.shape == (3, 3)


def test_charge_shape_is_checked():
    with pytest.raises(ValueError, match="charges"):
        format_frame([8, 1], POS, 0.0, charges=np.zeros(3))


def _text(symbols, rng, charges, array, lattice, pbc, extra="", e=-10.0):
    n = len(symbols)
    pos, force = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    head = f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3:{array}:R:1 simulation_info=input energy={e!r} {extra}pbc="{pbc}"'
    rows = [f"{s} " + " ".join(f"{x:.8f}" for x in (*pos[i], *force[i], charges[i])) for i, s in enumerate(symbols)]
    return "\n".join([str(n), head, *rows]) + "\n"


def _charges(rng, n, total):
    q = rng.normal(size=n) * 0.2
    return q - q.mean() + total / n


def _write(root: Path, name: str, frames: list[str]) -> dict:
    spec = ko.KO_SPECS[name]
    path = root / spec.rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(frames))
    return {spec.rel: {"sha256": "", "frames": len(frames)}}


def _make(root: Path, name: str, n: int = 20) -> dict:
    rng = np.random.default_rng(3)
    frames = []
    for i in range(n):
        if name == "ko_c10":
            cation = i % 2 == 1
            sym = ["C"] * 10 + ["H"] * (3 if cation else 2)
            frames.append(_text(sym, rng, _charges(rng, len(sym), float(cation)), "initial_charges", "20.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0", "F F F", e=-10000.0 + i))
        elif name == "ko_ag3":
            tot = -1.0 if i % 3 else 1.0
            frames.append(_text(["Ag"] * 3, rng, _charges(rng, 3, tot), "initial_charges", "12.0 0.0 0.0 0.0 12.0 0.0 0.0 0.0 12.0", "F F F", f"tot_charge={tot!r} ", -4e5 + i))
        elif name == "ko_nacl":
            sym = ["Na"] * (8 + i % 2) + ["Cl"] * 8
            frames.append(_text(sym, rng, _charges(rng, len(sym), 1.0), "charge", "40.0 0.0 0.0 0.0 15.0 0.0 0.0 0.0 15.0", "F F F", e=-1.4e5 + i))
        else:
            sym = ["Au", "Au", "Mg", "Mg", "O", "O"]
            frames.append(_text(sym, rng, _charges(rng, 6, 0.0), "charge", "9.0 0.0 0.0 0.0 9.0 0.0 0.0 0.0 26.5", "T T T", e=-1.5e6 + i))
    return _write(root, name, frames)


EXPECT = {"ko_c10": ({0.0, 1.0}, False), "ko_ag3": ({-1.0, 1.0}, False), "ko_nacl": ({1.0}, False), "ko_aumgo": ({0.0}, True)}


@pytest.mark.parametrize("name", sorted(ko.KO_SPECS))
def test_loader_returns_energies_forces_charges_cell_and_a_seeded_split(tmp_path, name):
    manifest = _make(tmp_path, name)
    splits = ko.load_ko(name, root=tmp_path, manifest=manifest, verify=False)
    assert {k: len(v.energy) for k, v in splits.items()} == {"train": 18, "test": 2}
    states, periodic = EXPECT[name]
    for part in splits.values():
        assert part.charges.shape == (part.batch.positions.shape[0],) and part.forces.shape == part.batch.positions.shape
        for g in range(part.batch.num_graphs):
            q = part.charges[part.batch.graph_index == g].sum()
            assert float(q) == pytest.approx(float(part.batch.charge[g]), abs=1e-6) and float(part.batch.charge[g]) in states
        assert bool(part.batch.pbc.any()) is periodic and bool(part.batch.cell.abs().sum() > 0)
    again = ko.load_ko(name, root=tmp_path, manifest=manifest, verify=False)
    assert torch.equal(again["test"].energy, splits["test"].energy)
    other = ko.load_ko(name, root=tmp_path, manifest=manifest, verify=False, seed=1)
    assert not torch.equal(other["test"].energy, splits["test"].energy)


def test_named_loaders_are_one_per_file(tmp_path):
    manifest = _make(tmp_path, "ko_ag3")
    assert len(ko.load_ko_ag3(root=tmp_path, manifest=manifest, verify=False)["train"].energy) == 18


def test_carbon_chain_charge_comes_from_the_composition_and_matches_the_reference_sum(tmp_path):
    manifest = _make(tmp_path, "ko_c10")
    train = ko.load_ko("ko_c10", root=tmp_path, manifest=manifest, verify=False)["train"]
    n = torch.bincount(train.batch.graph_index)
    assert set(zip(n.tolist(), train.batch.charge.tolist())) == {(12, 0.0), (13, 1.0)}


def test_inconsistent_charge_data_is_rejected(tmp_path):
    rng = np.random.default_rng(0)
    bad_sum = _text(["Na", "Cl"], rng, [0.5, 0.2], "charge", "9.0 0.0 0.0 0.0 9.0 0.0 0.0 0.0 9.0", "F F F")
    manifest = _write(tmp_path, "ko_nacl", [bad_sum])
    with pytest.raises(ValueError, match="not an integer"):
        ko.load_ko("ko_nacl", root=tmp_path, manifest=manifest, verify=False)
    header_off = _text(["Ag"] * 3, rng, [-0.5, -0.5, 0.0], "initial_charges", "9.0 0.0 0.0 0.0 9.0 0.0 0.0 0.0 9.0", "F F F", "tot_charge=1.0 ")
    manifest = _write(tmp_path, "ko_ag3", [header_off])
    with pytest.raises(ValueError, match="disagrees"):
        ko.load_ko("ko_ag3", root=tmp_path, manifest=manifest, verify=False)
    odd = _text(["C"] * 10 + ["H"] * 4, rng, _charges(rng, 14, 0.0), "initial_charges", "9.0 0.0 0.0 0.0 9.0 0.0 0.0 0.0 9.0", "F F F")
    manifest = _write(tmp_path, "ko_c10", [odd])
    with pytest.raises(ValueError, match="composition"):
        ko.load_ko("ko_c10", root=tmp_path, manifest=manifest, verify=False)


@pytest.mark.parametrize("name", sorted(ko.KO_SPECS))
def test_export_writes_charges_split_json_and_a_validation_set_carved_from_train(tmp_path, name):
    manifest = _make(tmp_path / "src", name)
    splits = ko.load_ko(name, root=tmp_path / "src", manifest=manifest, verify=False)
    out = tmp_path / "out"
    record = lx.write_splits({k: lx.labeled_frames(v) for k, v in splits.items()}, str(out), name, "random_90_10")
    states, periodic = EXPECT[name]
    assert record["periodic"] is periodic and json.load(open(out / "split.json"))["periodic"] is periodic
    assert record["keys"]["charges"] == CHARGES_KEY and record["carved_from_train"] == ["val"]
    assert {k: record["splits"][k]["n"] for k in ("train", "val", "test")} == {"train": 16, "val": 2, "test": 2}
    assert set(record["charge_states"]) == states
    for split in ("train", "val", "test"):
        for a in read_extxyz(str(out / f"{split}.xyz")):
            assert FORCES_KEY in a.arrays and a.arrays[CHARGES_KEY].shape == (len(a),) and bool(a.pbc.any()) is periodic
            assert a.arrays[CHARGES_KEY].sum() == pytest.approx(frame_charge(a), abs=1e-6)  # the synthetic file keeps 8 decimals per charge
    assert load_frames(str(out / "train.xyz"))[0].charges is not None


def test_export_ko_function_uses_the_export_seed(tmp_path):
    manifest = _make(tmp_path / "src", "ko_ag3")
    a = lx.export_ko("ko_ag3", str(tmp_path / "a"), tmp_path / "src", lx.ExportConfig(seed=0), manifest=manifest, verify=False)
    b = lx.export_ko_ag3(str(tmp_path / "b"), tmp_path / "src", lx.ExportConfig(seed=0), manifest=manifest, verify=False)
    c = lx.export_ko_ag3(str(tmp_path / "c"), tmp_path / "src", lx.ExportConfig(seed=5), manifest=manifest, verify=False)
    assert a["splits"]["test"]["sha256"] == b["splits"]["test"]["sha256"] != c["splits"]["test"]["sha256"]


REAL_ROOT = Path(os.environ.get("EQFSA_KO_ROOT", data_root()))
REAL = {"ko_c10": (10019, {"C10H2": 5008, "C10H3": 5011}), "ko_ag3": (11013, {"Ag3": 11013}), "ko_nacl": (5000, {"Cl8Na8": 2500, "Cl8Na9": 2500}),
        "ko_aumgo": (5000, {"Au2Mg54O54": 2500, "Al3Au2Mg51O54": 2500})}


@pytest.mark.parametrize("name", sorted(REAL))
def test_real_files_have_the_documented_counts_and_charges(name):
    spec = ko.KO_SPECS[name]
    if not (REAL_ROOT / spec.rel).is_file():
        pytest.skip(f"{REAL_ROOT / spec.rel} not present")
    manifest = load_manifest()
    splits = ko.load_ko(name, root=REAL_ROOT, manifest=manifest, verify=True)
    n, formulas = REAL[name]
    assert sum(len(v.energy) for v in splits.values()) == n and len(splits["test"].energy) == round(0.1 * n)
    structures = ko.read_ko(REAL_ROOT / spec.rel, spec)
    from ase import Atoms

    counts = {}
    for s in structures:
        f = Atoms(numbers=s["atomic_numbers"]).get_chemical_formula()
        counts[f] = counts.get(f, 0) + 1
        assert abs(s["charges"].sum() - s["charge"]) < 1e-4
    assert counts == formulas
    charges = {}
    for s in structures:
        charges[s["charge"]] = charges.get(s["charge"], 0) + 1
    expected = {"ko_c10": {0.0: 5008, 1.0: 5011}, "ko_ag3": {-1.0: 5999, 1.0: 5014}, "ko_nacl": {1.0: 5000}, "ko_aumgo": {0.0: 5000}}[name]
    assert charges == expected
    assert bool(np.any(structures[0]["pbc"])) is EXPECT[name][1] and structures[0]["positions"].shape[0] == len(structures[0]["atomic_numbers"])
