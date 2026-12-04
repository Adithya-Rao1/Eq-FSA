import pytest
import torch

from stage_1.experiments.neurreps.lr_sr import lr_kspace, rsa_attention
from stage_1.lr_restructure import model as lr_model
from stage_1.lr_restructure import train_lr_sr, train_oversquashing
from stage_1.lr_restructure.lr_sr_encoder import LRRestructureEncoder, RSAEncoder
from stage_1.lr_restructure.seeds import STRIDE, realization_seeds

B, N, BOX, R_CUT = 2, 8, 12.0, 5.0


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    charges = torch.where(torch.rand(B, N, generator=g) > 0.5, 1.0, -1.0)
    positions = torch.rand(B, N, 3, generator=g) * BOX
    V = torch.eye(3).mul(BOX).expand(B, 3, 3).contiguous()
    return charges, positions, torch.ones(B, N, dtype=torch.bool), V


def _spy_kspace(monkeypatch, module):
    calls = []
    real = lr_kspace.select_kspace
    monkeypatch.setattr(module, "select_kspace", lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    return calls


def test_rsa_encoder_uses_the_auto_sigma_not_the_attention_default(monkeypatch):
    calls = _spy_kspace(monkeypatch, rsa_attention)
    model = RSAEncoder(feature_dim=8, hidden_dim=16, r_cut=R_CUT, num_outputs=1)
    out = model(*_inputs())
    assert out.shape == (B, 1) and torch.isfinite(out).all()
    assert len(calls) == 1 and calls[0][1]["sigma"] is None and calls[0][1]["n_max"] is None


def test_eqfsa_encoder_takes_its_k_grid_from_select_kspace(monkeypatch):
    calls = _spy_kspace(monkeypatch, lr_model)
    model = LRRestructureEncoder(
        num_master_nodes=2, feature_dim=8, hidden_dim=16, n_max=1, num_outputs=1, num_layers=2,
        edge_cutoff=R_CUT, sigma=None, kspace_r_cut=R_CUT,
    )
    charges, positions, mask, V = _inputs()
    out = model(charges, positions, mask, V)
    out.sum().backward()
    assert out.shape == (B, 1) and torch.isfinite(out).all()
    assert len(calls) == 1
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_eqfsa_encoder_default_still_uses_the_miller_cube(monkeypatch):
    calls = _spy_kspace(monkeypatch, lr_model)
    model = LRRestructureEncoder(
        num_master_nodes=2, feature_dim=8, hidden_dim=16, n_max=1, num_outputs=1, num_layers=1, edge_cutoff=R_CUT,
    )
    model(*_inputs())
    assert calls == []


def test_nmse_models_are_built_without_the_target_sigma():
    config = dict(feature_dim=8, hidden_dim=16, num_layers=1, num_master_nodes=2, n_max=1, edge_cutoff=R_CUT)
    assert train_lr_sr.build_model("rsa", config).rsa_attn.sigma is None
    assert train_lr_sr.build_model("eqfsa", config).energy_model.kspace_r_cut == R_CUT


def test_realization_seeds_scheme():
    assert realization_seeds(5, 3) == [5, 5 + STRIDE, 5 + 2 * STRIDE]
    assert realization_seeds(5, 3, explicit=[1, 2]) == [1, 2]


@pytest.mark.parametrize("variant", ["mean_pool", "attn_pool", "eqfsa"])
@pytest.mark.parametrize("task", ["type", "geometric"])
def test_oversquashing_variants_train_and_evaluate(variant, task):
    config = dict(
        task=task, classes=5, samples_per_config=10, cutoff=5.0, geometric_class_spacing=None, val_fraction=0.2,
        batch_size=4, lr=1e-3, clip_grad_norm=1.0, epochs=1, log_every=0, seed=0, weight_seed=None,
        feature_dim=8, hidden_dim=16, num_layers=1, num_master_nodes=2, baseline_layer_margin=4, torch_compile=False,
    )
    out = train_oversquashing.train_one("chain", 2 if task == "type" else 6, variant, config, torch.device("cpu"))
    assert 0.0 <= out["val_error"] <= 1.0 and out["jacobian_sensitivity"] >= 0.0


def test_nmse_train_one_runs_for_both_variants():
    for variant in ("eqfsa", "rsa"):
        config = dict(
            variant=variant, feature_dim=8, hidden_dim=16, num_layers=1, num_master_nodes=2, n_max=1, edge_cutoff=R_CUT,
            seed=0, lr=1e-3, lr_schedule="constant", lr_warmup_frac=0.05, train_steps=2, torch_compile=False,
            box=None, box_min=12.0, box_max=14.0, batch_size=2, grad_clip_norm=1.0, log_every=0, eval_batches=1,
        )
        nmse = train_lr_sr.train_one(8, 2.0, config, torch.device("cpu"))
        assert nmse == nmse and nmse >= 0.0
