"""Runs the contract conformance suite on the current stage_1 model through a test-local adapter; every unmet requirement is a strict xfail."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit")
pytest.importorskip("ase")

from baselines.contract import conformance  # noqa: E402
from baselines.contract.batch import Batch, collate  # noqa: E402
from baselines.evaluation import evaluate as ev  # noqa: E402
from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY, read_extxyz, write_extxyz  # noqa: E402
from baselines.tests.eqfsa_adapter_stage1 import Stage1Adapter, make_calculator  # noqa: E402

CHECKS = [
    "shapes", "dtype", "force_is_minus_energy_gradient", "rotation_energy", "rotation_forces", "translation_energy", "translation_forces",
    "permutation_energy", "permutation_forces", "lattice_shift_energy", "lattice_shift_forces",
]
PARTIAL_PBC = (
    "stage_1 takes one box V per graph and applies minimum_image on all three axes: no per-axis pbc. The adapter sends the slab (pbc T T F) to the "
    "molecular PCA box and ignores its cell, so shifting atoms by lattice vectors along x and y changes the structure"
)
XFAIL = {"lattice_shift_energy": PARTIAL_PBC, "lattice_shift_forces": PARTIAL_PBC}
CHARGE_REASON = "stage_1 EnergyModel has no total-charge input: energy is identical for charge -1, 0 and +1 (measured, see test)"
AG_AU_REASON = "ATOM_TYPE_MAP has no Ag or Au (22 elements): E2e Ag3+/- and Au2 on MgO cannot be encoded"
ELEMENTS = {
    "E1_qm9": "H C N O F", "E1_rmd17_md22": "H C N O", "E1_ani1x": "H C N O", "E1_spice": "H B C N O F Na Si P S Cl Br I", "E2b_sn2": "H C F Cl Br I",
    "E2d_nacl": "Na Cl", "E2f_water": "H O", "E2h_phosphorene": "P", "E2e_ko": "H C Na Cl Mg O Ag Au",
}
FD_MOLECULE_REASON = (
    "forces are -dE/dx at a fixed PCA box (as in training, where V is precomputed), but the box is a function of the positions: the finite-difference "
    "force of the energy as a function of x differs by 1.8e-5 to 1.4e-4 eV/A over four random molecules (0.25 to 0.8 percent of the largest force) and does not shrink with h"
)


@pytest.fixture(scope="module")
def a64():
    return Stage1Adapter(torch.float64)


@pytest.fixture(scope="module")
def a32():
    return Stage1Adapter(torch.float32)


def _params():
    return [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=XFAIL[n])) if n in XFAIL else n for n in CHECKS]


@pytest.fixture(scope="module")
def results64(a64):
    return {r.name: r for r in conformance.run_checks(a64, torch.float64)}


@pytest.fixture(scope="module")
def results32(a32):
    return {r.name: r for r in conformance.run_checks(a32, torch.float32)}


@pytest.mark.parametrize("name", _params())
def test_contract_check_float64(results64, name):
    r = results64[name]
    print(f"float64 {name}: error {r.error:.3e} tol {r.tol:.1e}")
    assert r.ok, f"{name}: error {r.error:.3e} > tol {r.tol:.1e}"


@pytest.mark.parametrize("name", _params())
def test_contract_check_float32(results32, name):
    r = results32[name]
    print(f"float32 {name}: error {r.error:.3e} tol {r.tol:.1e}")
    assert r.ok, f"{name}: error {r.error:.3e} > tol {r.tol:.1e}"


def test_the_failing_set_is_exactly_the_documented_one(results64, results32):
    for results in (results64, results32):
        assert {n for n, r in results.items() if not r.ok} == set(XFAIL)


def test_production_backbone_has_the_same_failing_set():
    results = conformance.run_checks(Stage1Adapter(torch.float64, backbone="production"), torch.float64)
    print({r.name: f"{r.error:.1e}" for r in results})
    assert {r.name for r in results if not r.ok} == set(XFAIL)


def _periodic_batch(dtype=torch.float64):
    g = torch.Generator().manual_seed(5)
    cell = torch.tensor([[5.0, 0.4, 0.0], [0.0, 5.5, 0.3], [0.0, 0.0, 6.0]])
    s = [{"positions": torch.rand(7, 3, generator=g) * 5.0, "atomic_numbers": [6, 8, 1, 1, 11, 17, 9], "cell": cell, "pbc": [True] * 3},
         {"positions": torch.rand(4, 3, generator=g) * 5.0, "atomic_numbers": [7, 1, 1, 1], "cell": cell * 1.2, "pbc": [True] * 3, "charge": 1.0}]
    return collate(s, dtype)


def test_fully_periodic_batch_passes_every_contract_check(a64, monkeypatch):
    monkeypatch.setattr(conformance, "make_test_batch", lambda dtype=torch.float64, seed=0: _periodic_batch(dtype))
    results = conformance.assert_conforms(a64)
    print({r.name: f"{r.error:.1e}" for r in results})


def _fd_forces(adapter, batch, h=1e-6):
    pos = batch.positions
    grad = torch.zeros_like(pos)
    for i in range(pos.shape[0]):
        for k in range(3):
            e = []
            for sign in (1.0, -1.0):
                p = pos.clone()
                p[i, k] += sign * h
                e.append(adapter.energy(batch.replace(positions=p)).sum())
            grad[i, k] = (e[0] - e[1]) / (2 * h)
    return -grad


def _molecule(batch):
    sel = batch.graph_index == 2
    return Batch(batch.positions[sel], batch.atomic_numbers[sel], torch.zeros(5, dtype=torch.long), batch.cell[2:3], batch.pbc[2:3], batch.charge[2:3])


def test_forces_match_finite_difference_of_the_energy_periodic(a64):
    # measured 3.5e-10 at h=1e-6; the error falls as h^2 down to there (8.9e-6, 8.9e-8, 9e-10 at 1e-4, 1e-5, 1e-6 on another geometry), so it is truncation
    b = _periodic_batch()
    err = float((a64(b).forces - _fd_forces(a64, b)).abs().max())
    print(f"periodic max |F - F_fd| at h=1e-6: {err:.3e}")
    assert err < 1e-8


def test_molecule_forces_equal_the_finite_difference_when_the_box_is_frozen(a64):
    mol = _molecule(conformance.make_test_batch())
    p = a64.padded_inputs(mol)
    a64.frozen_box = a64.box(mol, p["x"], p["mask"])
    try:
        err = float((a64(mol).forces - _fd_forces(a64, mol)).abs().max())
    finally:
        a64.frozen_box = None
    print(f"molecule, box frozen at the reference geometry: max |F - F_fd| = {err:.3e}")
    assert err < 1e-8


@pytest.mark.xfail(strict=True, reason=FD_MOLECULE_REASON)
def test_molecule_forces_equal_the_finite_difference_of_the_energy(a64):
    mol = _molecule(conformance.make_test_batch())
    err = float((a64(mol).forces - _fd_forces(a64, mol)).abs().max())
    print(f"molecule, box rebuilt from the positions: max |F - F_fd| = {err:.3e}, max |F| = {float(a64(mol).forces.abs().max()):.3e}")
    assert err < 1e-8


@pytest.mark.xfail(strict=True, reason=CHARGE_REASON)
def test_total_charge_changes_the_energy(a64):
    b = conformance.make_test_batch()
    e0 = a64(b.replace(charge=torch.zeros_like(b.charge))).energy
    diffs = [float((a64(b.replace(charge=torch.full_like(b.charge, q))).energy - e0).abs().max()) for q in (1.0, -1.0)]
    print(f"max |E(q) - E(0)| for q=+1, -1: {diffs[0]:.3e}, {diffs[1]:.3e}")
    assert min(diffs) > 1e-6


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=AG_AU_REASON)) if n == "E2e_ko" else n for n in ELEMENTS])
def test_species_coverage(a64, name):
    from ase.data import atomic_numbers

    symbols = ELEMENTS[name].split()
    assert len(a64.type_index(torch.tensor([atomic_numbers[s] for s in symbols]))) == len(symbols)


def test_unsupported_element_fails_loudly(a64):
    with pytest.raises(ValueError, match="outside the stage_1 species list"):
        a64.type_index(torch.tensor([2]))
    print("species list:", sorted(a64.mappings.ATOM_TYPE_MAP))


def test_batch_independence_and_padding_length(a64):
    b = conformance.make_test_batch()
    full = a64(b)
    worst_e = worst_f = 0.0
    for g in range(b.num_graphs):
        sel = b.graph_index == g
        one = Batch(b.positions[sel], b.atomic_numbers[sel], torch.zeros(int(sel.sum()), dtype=torch.long), b.cell[g:g + 1], b.pbc[g:g + 1], b.charge[g:g + 1])
        out = a64(one)
        worst_e = max(worst_e, float((out.energy[0] - full.energy[g]).abs()))
        worst_f = max(worst_f, float((out.forces - full.forces[sel]).abs().max()))
    print(f"graph in batch (padded to 6) vs alone: max dE {worst_e:.3e}, max dF {worst_f:.3e}")
    assert worst_e < conformance.TOLERANCE[torch.float64] and worst_f < conformance.TOLERANCE[torch.float64]


def test_smiles_derived_inputs_are_outside_the_contract(a64):
    # the model reads RDKit descriptors and a bond-graph tensor that the contract Batch cannot carry; the adapter feeds the dataset's no-SMILES fallback
    b = conformance.make_test_batch()
    p = a64.padded_inputs(b)
    args = list(a64.stage1_args(b, p["x"], p))
    base = a64.net(*args)
    g = torch.Generator().manual_seed(9)
    alt_props = args.copy()
    alt_props[5] = torch.randn(args[5].shape, generator=g, dtype=torch.float64)
    alt_edges = args.copy()
    alt_edges[6] = torch.rand(args[6].shape, generator=g, dtype=torch.float64)
    d_props = float((a64.net(*alt_props) - base).abs().max())
    d_edges = float((a64.net(*alt_edges) - base).abs().max())
    print(f"energy change from random mol_props {d_props:.3e}, from random edge_feats {d_edges:.3e}")
    assert d_props > 1e-6 and d_edges > 1e-6


def test_direct_force_head_is_a_second_non_conservative_output(a64):
    b = _periodic_batch()
    cons, direct = a64(b).forces, a64.direct_forces(b)
    diff = float((cons - direct).abs().max())
    print(f"max |F_autograd - F_direct| = {diff:.3e} (untrained weights)")
    assert direct.shape == cons.shape and diff > 1e-6


def test_edge_cutoff_shrinks_to_half_the_smallest_cell_width(a64):
    from stage_1.model import safe_minimum_image_cutoff

    cell = conformance.make_test_batch().cell[:1]
    cutoff = float(safe_minimum_image_cutoff(cell, 5.0))
    print(f"effective cutoff in the 4-5 A test cell: {cutoff:.3f} A (nominal 5.0)")
    assert cutoff < 5.0


@pytest.mark.parametrize("n", [128, pytest.param(3000, marks=pytest.mark.skipif(not os.environ.get("EQFSA_SCALE_3000"), reason="opt-in: about 23 GB of RAM"))])
def test_dense_pair_cost_at_scale(n):
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = subprocess.run([sys.executable, "-m", "baselines.tests.eqfsa_adapter_scaling", str(n)], cwd=src, capture_output=True, text=True, timeout=1500, check=True)
    row = json.loads(out.stdout.strip().splitlines()[-1])
    print("scaling", row)
    assert row["finite"]


class _Frames:
    @staticmethod
    def write(path, energies=None, forces=None):
        g = np.random.default_rng(0)
        cell = np.array([[5.0, 0.4, 0.0], [0.0, 5.5, 0.3], [0.0, 0.0, 6.0]])
        spec = [([6, 8, 1, 1], None, 0.0), ([7, 1, 1, 1, 6], None, 1.0), ([6, 8, 1, 1, 11, 17], cell, 0.0)]
        rows = []
        for i, (z, c, q) in enumerate(spec):
            rows.append({"atomic_numbers": z, "positions": g.uniform(0, 4.5, size=(len(z), 3)), "energy": 0.0 if energies is None else energies[i],
                         "forces": np.zeros((len(z), 3)) if forces is None else forces[i], "charge": q, "cell": c, "pbc": None if c is None else [True] * 3})
        write_extxyz(path, rows)


def test_extxyz_through_ase_calculator_and_evaluate_chain(a64, tmp_path):
    calc = make_calculator(a64)
    path = str(tmp_path / "t.xyz")
    _Frames.write(path)
    raw = []
    for atoms in read_extxyz(path):
        atoms.calc = calc
        raw.append((atoms.get_potential_energy(), atoms.get_forces()))
    _Frames.write(path, [e + 0.010 for e, _ in raw], [f + 0.020 for _, f in raw])
    frames = read_extxyz(path)
    assert ENERGY_KEY in frames[0].info and FORCES_KEY in frames[0].arrays
    metrics = ev.evaluate_file(calc, path, str(tmp_path / "metrics.json"))
    print({k: v for k, v in metrics.items() if k != "test_file"})
    assert abs(metrics["energy_mae_meV"] - 10.0) < 1e-6 and abs(metrics["force_mae_meV_per_A"] - 20.0) < 1e-6
    assert set(metrics["energy_mae_meV_by_charge"]) == {"+0", "+1"}
    assert json.load(open(tmp_path / "metrics.json"))["n_structures"] == 3
