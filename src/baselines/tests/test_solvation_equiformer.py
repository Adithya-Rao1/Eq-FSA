# EquiformerV2 solvation head: invariance, overfit on 8 molecules, resume state.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

pytest.importorskip("fairchem")
pytest.importorskip("rdkit")

import torch

from baselines.tests.test_solvation_head import DEVICE, interrupted_resume_state, invariance_error, overfit_losses, real_fixture
from baselines.trainers.solvation_equiformer import EqV2Cfg, EquiformerExtractor, build_backbone
from baselines.trainers.solvation_head import HeadConfig, SolvationHead, collate_atoms

# float32 rounding floor measured at 1.2e-7; the S2-grid aliasing of the pointwise MLP is 2e-10 in float64 at grid_resolution 18 (9e-7 at 8)
INVARIANCE_TOL = 1e-6
MIRROR_MIN = 1e-5  # EquiformerV2 is SO(3)-only: mirror images give different outputs
SMALL = EqV2Cfg(num_layers=2, sphere_channels=16, attn_hidden_channels=16, num_heads=2, attn_alpha_channels=8, attn_value_channels=4, ffn_hidden_channels=16,
                lmax=2, mmax=1, grid_resolution=18, edge_channels=16, num_distance_basis=16)


def make_head() -> SolvationHead:
    torch.manual_seed(0)
    return SolvationHead(EquiformerExtractor(build_backbone(SMALL)), HeadConfig(hidden_dim=32))


def test_invariant_and_overfits():
    ex, head = real_fixture(), make_head()
    err = invariance_error(head, ex)
    print(f"equiformer invariance max abs diff {err:.2e}")
    assert err < INVARIANCE_TOL
    losses = overfit_losses(head, ex, steps=150, lr=3e-3)
    print(f"equiformer overfit loss {losses[0]:.4f} -> {losses[-1]:.5f}")
    assert losses[-1] < 0.1 * losses[0]


def test_resume_restores_step_and_optimizer(tmp_path):
    step, n_state, nonzero = interrupted_resume_state(make_head, real_fixture(), str(tmp_path), stop=3)
    print(f"resumed step {step}, optimizer entries {n_state}")
    assert step == 3 and n_state > 0 and nonzero


def test_mirror_images_are_not_invariant():
    ex, head = real_fixture(), make_head().to(DEVICE).eval()
    sv = collate_atoms([e.solvent_z for e in ex], [e.solvent_pos for e in ex]).to(DEVICE)
    flip = torch.tensor([-1.0, 1.0, 1.0])
    with torch.no_grad():
        a = head(collate_atoms([e.solute_z for e in ex], [e.solute_pos for e in ex]).to(DEVICE), sv)
        b = head(collate_atoms([e.solute_z for e in ex], [e.solute_pos * flip for e in ex]).to(DEVICE), sv)
    err = float((a - b).abs().max())
    print(f"equiformer mirror-image max abs diff {err:.2e}")
    assert err > MIRROR_MIN
