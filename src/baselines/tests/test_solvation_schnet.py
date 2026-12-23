# SchNet solvation head: invariance, overfit on 8 molecules, resume state, reuse of a trained SchNetPack representation.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.trainers.spk_launch import ensure_schnetpack_importable

ensure_schnetpack_importable()
pytest.importorskip("schnetpack")
pytest.importorskip("rdkit")

import torch

from baselines.tests.test_solvation_head import interrupted_resume_state, invariance_error, overfit_losses, real_fixture
from baselines.trainers import solvation_schnet as mod
from baselines.trainers.solvation_head import HeadConfig, SolvationHead
from baselines.trainers.solvation_schnet import SpkConfig, SpkExtractor, load_representation

INVARIANCE_TOL = 1e-4
SMALL = SpkConfig(n_atom_basis=32, n_interactions=2)


def make_head() -> SolvationHead:
    torch.manual_seed(0)
    rep, desc = load_representation(mod.FRESH, lambda: mod.build_representation(SMALL))
    return SolvationHead(SpkExtractor(rep, SMALL.cutoff, desc), HeadConfig(hidden_dim=32))


def test_invariant_and_overfits():
    ex, head = real_fixture(), make_head()
    err = invariance_error(head, ex)
    print(f"schnet invariance max abs diff {err:.2e}")
    assert err < INVARIANCE_TOL
    losses = overfit_losses(head, ex, steps=150, lr=3e-3)
    print(f"schnet overfit loss {losses[0]:.4f} -> {losses[-1]:.5f}")
    assert losses[-1] < 0.1 * losses[0]


def test_resume_restores_step_and_optimizer(tmp_path):
    step, n_state, nonzero = interrupted_resume_state(make_head, real_fixture(), str(tmp_path), stop=3)
    print(f"resumed step {step}, optimizer entries {n_state}")
    assert step == 3 and n_state > 0 and nonzero


def test_reuses_representation_of_a_trained_model(tmp_path):
    import schnetpack as spk

    rep = mod.build_representation(SMALL)
    model = spk.model.NeuralNetworkPotential(representation=rep, input_modules=[spk.atomistic.PairwiseDistances()], output_modules=[spk.atomistic.Atomwise(n_in=SMALL.n_atom_basis, output_key="energy")])
    path = tmp_path / "best_model"
    torch.save(model, path)
    loaded, desc = load_representation(str(path), lambda: None)
    assert desc.startswith("representation of trained model")
    for a, b in zip(rep.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
