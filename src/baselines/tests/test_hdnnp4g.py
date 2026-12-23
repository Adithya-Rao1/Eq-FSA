"""L1, L2, L7 checks and a tiny overfit for the 4G-HDNNP; measured errors are printed."""
from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("ase")

from baselines.contract.batch import Batch  # noqa: E402
from baselines.contract.conformance import assert_conforms  # noqa: E402
from baselines.contract.registry import build, names  # noqa: E402
from baselines.longrange.standalone import hdnnp4g  # noqa: E402,F401
from baselines.longrange.standalone.hdnnp4g_qeq import COULOMB_EV_ANGSTROM, gaussian_pair_matrix, solve_qeq  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_train import TrainConfig, train  # noqa: E402
from baselines.tests.hdnnp4g_fixtures import DT, batch, small_model, teacher_frames  # noqa: E402


def _rotation(seed=1):
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=DT))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.det(q) > 0 else q * torch.tensor([-1.0, 1.0, 1.0], dtype=DT)


def test_registered_and_conforms_to_the_contract():
    assert "hdnnp4g" in names()
    results = assert_conforms(build("hdnnp4g", cfg={"hidden": (6, 6)}), DT)
    print({r.name: f"{r.error:.2e}" for r in results})


def test_L1_energy_invariances_with_printed_errors():
    m, b = small_model(), batch()
    e = m(b).energy
    r = _rotation()
    errs = {"rotation": (m(b.replace(positions=b.positions @ r.T, cell=r @ b.cell)).energy - e).abs().max()}
    errs["translation"] = (m(b.replace(positions=b.positions + torch.tensor([0.7, -1.1, 2.3], dtype=DT))).energy - e).abs().max()
    perm = torch.arange(len(b.atomic_numbers))
    for g in range(3):  # reverse the order of the carbon atoms inside each graph
        c = torch.nonzero((b.atomic_numbers == 6) & (b.graph_index == g))[:, 0]
        perm[c] = c.flip(0)
    errs["same-element permutation"] = (m(b.replace(positions=b.positions[perm])).energy - e).abs().max()
    k = torch.randint(-2, 3, (len(b.positions), 3), generator=torch.Generator().manual_seed(4)).to(DT) * b.pbc[b.graph_index]
    errs["lattice shift"] = (m(b.replace(positions=b.positions + torch.einsum("nij,nj->ni", b.cell[b.graph_index], k))).energy - e).abs().max()
    print({k_: f"{float(v):.2e}" for k_, v in errs.items()})
    assert all(float(v) < 1e-11 for v in errs.values())  # float64 roundoff on energies of order 1-10 eV


def test_L2_forces_equal_minus_finite_difference_gradient():
    m, b = small_model(), batch()
    f = m(b).forces
    h, worst = 1e-5, 0.0
    for i, c in zip(torch.randperm(b.positions.shape[0], generator=torch.Generator().manual_seed(0))[:10].tolist(), [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]):
        d = torch.zeros_like(b.positions)
        d[i, c] = h
        fd = -(m(b.replace(positions=b.positions + d)).energy.sum() - m(b.replace(positions=b.positions - d)).energy.sum()) / (2 * h)
        worst = max(worst, abs(float(fd - f[i, c])))
    print(f"max |F - F_fd| = {worst:.3e} eV/A (h = {h})")
    assert worst < 1e-7  # central difference truncation ~ h^2 f''' ~ 1e-10 plus roundoff 1e-16 E / h


@pytest.mark.parametrize("charge", [0.0, 1.0, -1.0])
def test_L7_total_charge_is_conserved_to_machine_precision(charge):
    m, b = small_model(), batch()
    b = b.replace(charge=torch.full((3,), charge, dtype=DT))
    q = m.parts(b)["q"]
    tot = torch.zeros(3, dtype=DT).index_add(0, b.graph_index, q)
    print(f"charge {charge:+.0f}: sum q - Q = {(tot - charge).abs().max():.2e}")
    assert (tot - charge).abs().max() < 1e-13  # linear solve of a system with condition number ~1e2


def test_charged_vs_neutral_energy():
    m, b = small_model(), batch()
    same = lambda c: m(b.replace(charge=torch.full((3,), c, dtype=DT))).energy  # noqa: E731
    e0, ep, em = same(0.0), same(1.0), same(-1.0)
    print(f"E(+1)-E(0) = {(ep - e0).tolist()}, E(-1)-E(0) = {(em - e0).tolist()}")
    assert (ep - e0).abs().min() > 1e-3 and (em - e0).abs().min() > 1e-3
    for net in (m.chi_net, m.short_net):  # zero networks leave pure electrostatics, E = Q^2 / (2 * 1^T A^-1 1)
        for sub in net.nets:
            torch.nn.init.zeros_(sub[-1].weight)
            torch.nn.init.zeros_(sub[-1].bias)
    z = lambda c: m(b.replace(charge=torch.full((3,), c, dtype=DT))).energy  # noqa: E731
    assert z(0.0).abs().max() < 1e-12
    assert (z(1.0) - z(-1.0)).abs().max() < 1e-12 and ((z(2.0) / z(1.0)) - 4.0).abs().max() < 1e-10


def test_two_atom_qeq_matches_the_hand_solution():
    pos = torch.tensor([[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]]], dtype=DT)
    sigma = torch.tensor([[0.76, 0.66]], dtype=DT)
    chi, j, qt = torch.tensor([[1.1, -0.4]], dtype=DT), torch.tensor([[6.0, 7.5]], dtype=DT), 0.6
    q = solve_qeq(gaussian_pair_matrix(pos, torch.ones(1, 2, dtype=torch.bool), sigma, COULOMB_EV_ANGSTROM), j, chi, torch.ones(1, 2, dtype=torch.bool), torch.tensor([qt], dtype=DT))
    import math

    k = COULOMB_EV_ANGSTROM
    a11, a22 = 6.0 + k / (0.76 * math.sqrt(math.pi)), 7.5 + k / (0.66 * math.sqrt(math.pi))
    a12 = k * math.erf(1.3 / math.sqrt(2 * (0.76**2 + 0.66**2))) / 1.3
    q1 = (-0.4 - 1.1 + (a22 - a12) * qt) / (a11 + a22 - 2 * a12)
    print(f"hand q1 {q1:.12f}, solver {float(q[0, 0]):.12f}, diff {abs(q1 - float(q[0, 0])):.2e}")
    assert abs(q1 - float(q[0, 0])) < 1e-12 and abs(qt - q1 - float(q[0, 1])) < 1e-12


def test_tiny_overfit_on_eight_frames_drives_the_loss_down(tmp_path):
    frames = teacher_frames(8)
    student = small_model(seed=2)
    cfg = TrainConfig(epochs=50, batch_size=8, lr=5e-3, seed=0)
    train(student, frames, [], str(tmp_path), cfg, log=lambda *_: None)
    import json

    recs = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    first, last = recs[0]["train_loss"], recs[-1]["train_loss"]
    print(f"loss epoch 0 {first:.4e}, epoch 10 {recs[10]['train_loss']:.4e}, epoch 25 {recs[25]['train_loss']:.4e}, epoch 49 {last:.4e}")
    assert last < 0.2 * first


def test_resume_restores_step_and_optimizer_bit_exactly(tmp_path):
    frames = teacher_frames(6)
    cfg = TrainConfig(epochs=6, batch_size=3, lr=5e-3, seed=0)
    full = small_model(seed=3)
    train(full, frames, [], str(tmp_path / "full"), cfg, log=lambda *_: None)
    part = small_model(seed=3)
    train(part, frames, [], str(tmp_path / "part"), TrainConfig(**{**cfg.__dict__, "epochs": 3}), log=lambda *_: None)
    resumed = small_model(seed=99)  # different init: everything must come from the checkpoint
    out = train(resumed, frames, [], str(tmp_path / "part"), cfg, log=lambda *_: None)
    ck = torch.load(tmp_path / "part" / "checkpoint_latest.pt", weights_only=True)
    steps = {s["step"].item() for s in ck["optimizer"]["state"].values()}
    diff = max(float((a - b).abs().max()) for a, b in zip(full.state_dict().values(), resumed.state_dict().values()))
    print(f"resumed step {out['step']}, Adam step counters {steps}, max parameter difference to the uninterrupted run {diff:.2e}")
    assert out["step"] == 12 and steps == {12} and diff == 0.0


def test_docs_rows_match_the_source_lines():
    from pathlib import Path

    from baselines.tests.test_docs_and_size import ROOT, documented_rows, public_functions

    rows = documented_rows(ROOT / "docs" / "hdnnp4g.md")
    found = {}
    for sub in ("longrange/standalone", "trainers"):
        for key, line in public_functions(ROOT / sub).items():
            if key[0].startswith("hdnnp4g"):
                found[key] = line
    problems = [f"{k}: doc {rows.get(k)} src {v}" for k, v in found.items() if rows.get(k) != v]
    assert not problems, "\n".join(problems)
