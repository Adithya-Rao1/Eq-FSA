"""L9/L8 support: random-charge loader round trip and a hand-checked two-charge Coulomb plus repulsive-LJ energy."""
from __future__ import annotations

import numpy as np

from baselines.datasets.random_charges import (
    COULOMB_EV_ANGSTROM, RandomChargeConfig, RandomChargeFrames, load_random_charges, pair_energy_forces, write_extxyz,
)

CFG = RandomChargeConfig()


def test_two_opposite_charges_match_hand_calculation():
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    energy, forces = pair_energy_forces(pos, np.array([1.0, -1.0]), CFG)
    # k*(+1)(-1)/2 + 4*0.01*(1/2)^12, evaluated by hand
    hand_e = -COULOMB_EV_ANGSTROM / 2.0 + 0.04 / 4096.0
    assert abs(energy - hand_e) < 1e-12
    hand_f1 = -(COULOMB_EV_ANGSTROM / 4.0 - 0.48 / 8192.0)  # -dE/dr acting on atom 1 along +x
    np.testing.assert_allclose(forces[1], [hand_f1, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(forces[0], -forces[1], atol=1e-12)


def test_like_charges_repel_and_energy_is_pairwise_additive():
    pos = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    q = np.array([1.0, 1.0, -1.0])
    total, forces = pair_energy_forces(pos, q, CFG)
    pairs = sum(pair_energy_forces(pos[[i, j]], q[[i, j]], CFG)[0] for i, j in ((0, 1), (0, 2), (1, 2)))
    assert abs(total - pairs) < 1e-12
    assert pair_energy_forces(pos[:2], q[:2], CFG)[1][1][0] > 0
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


def test_extxyz_round_trip_and_energy_agreement(tmp_path):
    rng = np.random.default_rng(0)
    n_frames, n = 3, 6
    pos = rng.uniform(0, 10, (n_frames, n, 3))
    numbers = np.tile([1, 1, 1, 2, 2, 2], (n_frames, 1))
    q = np.where(numbers == 1, 1.0, -1.0)
    ref = [pair_energy_forces(pos[i], q[i], CFG) for i in range(n_frames)]
    frames = RandomChargeFrames(pos, numbers, q, np.tile(10.0 * np.eye(3), (n_frames, 1, 1)), np.array([r[0] for r in ref]), np.stack([r[1] for r in ref]))
    path = tmp_path / "rc.xyz"
    write_extxyz(str(path), frames)
    back = load_random_charges(str(path), CFG)
    assert back.positions.shape == (n_frames, n, 3)
    np.testing.assert_allclose(back.positions, pos, atol=1e-8)
    np.testing.assert_array_equal(back.charges, q)
    np.testing.assert_array_equal(back.numbers, numbers)
    np.testing.assert_allclose(back.energies, frames.energies, rtol=0, atol=1e-12)
    np.testing.assert_allclose(back.cell, frames.cell)
    for i in range(n_frames):
        assert abs(pair_energy_forces(back.positions[i], back.charges[i], CFG)[0] - back.energies[i]) < 1e-5


def test_unknown_element_is_rejected(tmp_path):
    path = tmp_path / "bad.xyz"
    path.write_text('1\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3:forces:R:3 energy=0.0 pbc="T T T"\nNe 0 0 0 0 0 0\n')
    try:
        load_random_charges(str(path), CFG)
    except ValueError as e:
        assert "Ne" in str(e)
    else:
        raise AssertionError("expected ValueError")
