from __future__ import annotations

import pytest
import torch

try:  # mace needs a working torchvision; skip where it is broken
    from stage_1.experiments.neurreps.lr_sr import mace_lr_model as M
except Exception as e:  # noqa: BLE001
    pytest.skip(f"mace is not importable here: {e}", allow_module_level=True)

from stage_1.experiments.neurreps.lr_sr.dataset import POSITIVE_TYPE_IDX

DTYPE = torch.double
torch.set_default_dtype(DTYPE)
CFG = dict(feature_dim=8, hidden_dim=16, avg_num_neighbors=3.0, mace_r_max=3.0, mace_num_interactions=2, mace_correlation=2)
BOX, N, B = 8.0, 6, 2


def _model(variant, **kw):
    torch.manual_seed(0)  # MACE is built first, so every variant gets the same backbone weights
    z = M.build_scratch_z_table()
    mace = M.build_scratch_mace(z, CFG, "cpu")
    model = M.MaceLRModel(mace, variant, feature_dim=8, hidden_dim=16, num_master_nodes=3, num_broadcast_heads=2, from_scratch=True,
                          charge_to_element=M.CHARGE_TO_ELEMENT_SCRATCH, **kw).to(DTYPE).eval()
    return model, z


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(B, N, 3, dtype=DTYPE, generator=g) * BOX
    types = torch.stack([torch.randperm(N, generator=g) % 2 for _ in range(B)])
    charges = torch.where(types == POSITIVE_TYPE_IDX, 1.0, -1.0).to(DTYPE)
    return x, types, charges, torch.full((B,), BOX, dtype=DTYPE)


def _energy(model, z, x, types, charges, boxes):
    return model(x, types, charges, boxes, z, 3.0, "cpu", idx=None)


@pytest.mark.parametrize("variant", ["rsa", "eqfsa_lr"])
def test_gate_fully_on_the_backbone_recovers_the_plain_mace_energy(variant):
    base, z = _model("sr_only")
    lr, _ = _model(variant)
    lr.alpha_lr_sr.data.fill_(1e3)  # gate = 1
    x, types, charges, boxes = _batch()
    with torch.no_grad():
        torch.testing.assert_close(_energy(lr, z, x, types, charges, boxes), _energy(base, z, x, types, charges, boxes), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("variant", ["rsa", "eqfsa_lr"])
def test_long_range_branch_changes_the_energy_and_leaves_no_hook_state(variant):
    base, z = _model("sr_only")
    lr, _ = _model(variant)
    x, types, charges, boxes = _batch()
    with torch.no_grad():
        e_lr, e_base = _energy(lr, z, x, types, charges, boxes), _energy(base, z, x, types, charges, boxes)
    assert torch.isfinite(e_lr).all() and not torch.allclose(e_lr, e_base)
    assert lr._ctx is None and lr._scalars_in == {} and len(lr.lr_layers) == 2


@pytest.mark.parametrize("variant", ["rsa", "eqfsa_lr"])
def test_energy_is_invariant_to_rigid_translation(variant):
    model, z = _model(variant)
    x, types, charges, boxes = _batch(1)
    shift = torch.tensor([1.234, -0.77, 2.5], dtype=DTYPE)
    with torch.no_grad():
        e0, e1 = _energy(model, z, x, types, charges, boxes), _energy(model, z, x + shift, types, charges, boxes)
    torch.testing.assert_close(e0, e1, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("variant", ["rsa", "eqfsa_lr"])
def test_forces_are_finite_and_every_parameter_gets_a_gradient(variant):
    model, z = _model(variant)
    model.train()
    x, types, charges, boxes = _batch(2)
    U, F = M.compute_energy_and_forces(model, x, types, charges, boxes, z, 3.0, "cpu", idx=None)
    assert torch.isfinite(F).all() and F.abs().max() > 0
    (U.sum() + F.pow(2).sum()).backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing
    assert model.alpha_lr_sr.grad is not None and torch.isfinite(model.alpha_lr_sr.grad)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_both_long_range_variants_share_one_k_grid_per_forward(monkeypatch):
    calls = []
    real = M.select_kspace
    monkeypatch.setattr(M, "select_kspace", lambda *a, **k: calls.append(1) or real(*a, **k))
    x, types, charges, boxes = _batch()
    for variant in ("rsa", "eqfsa_lr"):
        calls.clear()
        model, z = _model(variant)
        with torch.no_grad():
            _energy(model, z, x, types, charges, boxes)
        assert len(calls) == 1


def test_long_range_variants_refuse_a_frozen_backbone():
    z = M.build_scratch_z_table()
    mace = M.build_scratch_mace(z, CFG, "cpu")
    with pytest.raises(ValueError, match="mace-from-scratch"):
        M.MaceLRModel(mace, "rsa", feature_dim=8, from_scratch=False)


def test_the_backbone_is_trainable_in_every_scratch_variant():
    for variant in ("sr_only", "rsa", "eqfsa_lr"):
        model, _ = _model(variant)
        assert all(p.requires_grad for p in model.mace_model.parameters()), variant


def test_eqfsa_output_gain_starts_small_so_the_backbone_is_not_swamped_at_init():
    model, z = _model("eqfsa_lr")
    assert all(float(layer.out_scale) == 0.01 for layer in model.lr_layers)
    x, types, charges, boxes = _batch()
    seen = []
    for layer in model.lr_layers:
        layer.register_forward_hook(lambda m, a, out: seen.append(out.detach().pow(2).mean().sqrt().item()))
    with torch.no_grad():
        _energy(model, z, x, types, charges, boxes)
    assert len(seen) == 2 and max(seen) < 0.1


@pytest.mark.parametrize("n_moved", [1, 3])
def test_eqfsa_branch_is_invariant_to_wrapping_atoms_by_lattice_vectors(n_moved):
    from stage_1.experiments.neurreps.lr_sr.lr_kspace import select_kspace

    torch.manual_seed(0)
    n, c = 16, 8
    box = 12.0
    V = torch.eye(3, dtype=DTYPE).unsqueeze(0) * box
    pos = torch.rand(1, n, 3, dtype=DTYPE) * box
    f0 = torch.randn(1, n, c, dtype=DTYPE)
    mask = torch.ones(1, n, dtype=torch.bool)
    layer = M.EqFSALRLayer(c, 16, 2, 2, 6, 0.3, 25.0, None, 1e-4).to(DTYPE)
    layer.out_scale.data.fill_(1.0)  
    ks = select_kspace(V, 5.0)

    base = layer(f0, pos, mask, V, ks)
    moved = pos.clone()
    shifts = [(box, 0.0, 0.0), (0.0, -box, 0.0), (0.0, 0.0, box)]
    for i in range(n_moved):
        moved[0, 3 + i] += torch.tensor(shifts[i], dtype=DTYPE)
    out = layer(f0, moved, mask, V, ks)
    assert torch.allclose(out, base, atol=1e-12, rtol=1e-12), (out - base).abs().max().item()
