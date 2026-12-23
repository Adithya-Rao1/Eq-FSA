"""LODE model: contract conformance (L1), finite-difference forces (L2), batching, backend equality, tiny overfit (L10)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baselines.contract import build, collate  # noqa: E402
from baselines.contract.batch import energy_and_forces  # noqa: E402
from baselines.contract.conformance import assert_conforms, make_test_batch  # noqa: E402
from baselines.longrange.standalone.lode_basis import RadialConfig  # noqa: E402
from baselines.longrange.standalone.lode_sr import ShortRangeConfig  # noqa: E402
from baselines.tests.test_lode import small_model  # noqa: E402

torch.set_default_dtype(torch.float64)


def test_registered_and_conforms_to_the_contract():
    from baselines.contract.registry import names

    assert "lode" in names()
    model = build("lode", species=(1, 6, 7, 8, 11, 17), sr=ShortRangeConfig(r_cut=3.5, n_radial=3, l_max=2), radial=RadialConfig(n_radial=3, radius=3.0, table_size=4096, n_quad=256), hidden=(16,))
    results = assert_conforms(model)
    print("L1 conformance (float64, tolerance 1e-12): " + ", ".join(f"{r.name} {r.error:.1e}" for r in results))


def test_forces_equal_minus_energy_gradient_by_finite_differences():
    model = small_model()
    batch = make_test_batch()
    forces = model(batch).forces
    h, worst = 1e-5, 0.0
    for atom in (0, 3, 6, 9, 12):
        for axis in range(3):
            plus, minus = batch.positions.clone(), batch.positions.clone()
            plus[atom, axis] += h
            minus[atom, axis] -= h
            fd = -(model.energy(batch.replace(positions=plus)).sum() - model.energy(batch.replace(positions=minus)).sum()) / (2 * h)
            worst = max(worst, abs(float(fd - forces[atom, axis])))
    print(f"L2 force vs central finite difference (h = {h}): max abs error {worst:.2e} over 15 components, max |F| {float(forces.abs().max()):.3f}")
    assert worst < 1e-7


def test_batching_does_not_change_a_graph_energy():
    model = small_model()
    batch = make_test_batch()
    together = model(batch).energy
    alone = []
    for g in range(batch.num_graphs):
        m = batch.graph_index == g
        sub = collate([{"positions": batch.positions[m], "atomic_numbers": batch.atomic_numbers[m], "cell": batch.cell[g].T if False else batch.cell[g], "pbc": batch.pbc[g], "charge": batch.charge[g]}])
        alone.append(model(sub).energy)
    err = float((together - torch.cat(alone)).abs().max())
    print(f"mixed periodic / slab / molecule batch vs one graph at a time: max abs error {err:.2e}")
    assert err < 1e-12


def test_unknown_element_is_rejected():
    model = small_model(species=(1, 8))
    with pytest.raises(ValueError, match="not in the model species"):
        model(make_test_batch())


def test_featomic_backend_gives_the_same_energy_and_forces():
    pytest.importorskip("featomic.torch")
    kw = dict(use_sr=False, hidden=(8,), species=(1, 6, 7, 8, 11, 17))
    ref, lib = small_model(**kw), small_model(lr_backend="featomic", **kw)
    lib.load_state_dict(ref.state_dict())
    b = make_test_batch()
    keep = b.pbc.any(1)[b.graph_index]  # featomic has no isolated mode, so compare the periodic graphs
    sub = collate([{"positions": b.positions[b.graph_index == g], "atomic_numbers": b.atomic_numbers[b.graph_index == g], "cell": b.cell[g], "pbc": [True] * 3} for g in (0, 1)])
    a, c = ref(sub), lib(sub)
    e_err, f_err = float((a.energy - c.energy).abs().max()), float((a.forces - c.forces).abs().max())
    print(f"torch vs featomic backend (LR only, 2 periodic graphs): energy error {e_err:.2e}, force error {f_err:.2e}")
    assert e_err < 1e-9 and f_err < 1e-9
    assert bool(keep.sum() == 10)


def coulomb_frames(n_frames=8, seed=0):
    from baselines.datasets.random_charges import pair_energy_forces

    g = np.random.default_rng(seed)
    frames = []
    while len(frames) < n_frames:
        pos = g.uniform(0, 6.0, size=(8, 3))
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(8) * 9
        if d.min() < 1.8:
            continue
        q = np.array([1.0] * 4 + [-1.0] * 4)
        e, f = pair_energy_forces(pos, q)
        frames.append({"positions": pos, "atomic_numbers": [3] * 4 + [9] * 4, "charge": 0.0, "energy": e, "forces": f})
    return frames


def test_tiny_overfit_on_eight_coulomb_frames():
    """L10: energy + force loss on 8 open clusters of 4 +1 and 4 -1 charges (exact Coulomb + LJ labels) falls by a large factor."""
    frames = coulomb_frames()
    model = small_model(species=(3, 9), hidden=(32, 32), sr=ShortRangeConfig(r_cut=4.0, n_radial=4, l_max=1), radial=RadialConfig(n_radial=3, radius=3.0, table_size=4096, n_quad=256))
    batch = collate(frames)
    e_ref = torch.tensor([f["energy"] for f in frames])
    f_ref = torch.tensor(np.concatenate([f["forces"] for f in frames]))
    model.fit_feature_statistics([batch])
    model.fit_references([batch], [e_ref])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    n_atoms = torch.full((8,), 8.0)
    losses = []
    for step in range(401):
        opt.zero_grad()
        out = energy_and_forces(model.energy, batch.replace(positions=batch.positions.clone().requires_grad_(True)))
        loss_e, loss_f = (((out.energy - e_ref) / n_atoms) ** 2).mean(), ((out.forces - f_ref) ** 2).mean()
        loss = 10 * loss_e + loss_f
        loss.backward()
        opt.step()
        if step % 100 == 0:
            losses.append((step, float(loss_e), float(loss_f)))
    print("L10 overfit (step, energy MSE per atom, force MSE): " + "; ".join(f"{s}: {a:.3e}, {b:.3e}" for s, a, b in losses))
    assert losses[-1][1] < 0.05 * losses[0][1] and losses[-1][2] < 0.2 * losses[0][2]
