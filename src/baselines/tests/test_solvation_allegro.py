# Allegro solvation head: invariance, overfit on 8 molecules, resume state.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

pytest.importorskip("nequip")
pytest.importorskip("rdkit")

import torch

from baselines.tests.test_solvation_head import interrupted_resume_state, invariance_error, overfit_losses, real_fixture
from baselines.trainers.solvation_head import HeadConfig, SolvationHead
from baselines.trainers.solvation_allegro import build_allegro

INVARIANCE_TOL = 1e-4
SMALL = dict(num_layers=1, l_max=1, num_tensor_features=8, two_body_latent_mlp_latent_dimensions=[16, 32], latent_mlp_latent_dimensions=[32, 32], edge_eng_mlp_latent_dimensions=[16])


def make_head() -> SolvationHead:
    torch.manual_seed(0)
    return SolvationHead(build_allegro(**SMALL), HeadConfig(hidden_dim=32))


def test_invariant_and_overfits():
    ex, head = real_fixture(), make_head()
    err = invariance_error(head, ex)
    print(f"allegro invariance max abs diff {err:.2e}, feature dim {head.extractor.out_dim}")
    assert err < INVARIANCE_TOL
    losses = overfit_losses(head, ex, steps=150, lr=3e-3)
    print(f"allegro overfit loss {losses[0]:.4f} -> {losses[-1]:.5f}")
    assert losses[-1] < 0.1 * losses[0]


def test_resume_restores_step_and_optimizer(tmp_path):
    step, n_state, nonzero = interrupted_resume_state(make_head, real_fixture(), str(tmp_path), stop=3)
    print(f"resumed step {step}, optimizer entries {n_state}")
    assert step == 3 and n_state > 0 and nonzero
