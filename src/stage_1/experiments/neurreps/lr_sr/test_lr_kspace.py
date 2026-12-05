from __future__ import annotations

import math

import pytest
import torch

from stage_1.experiments.neurreps.lr_sr.lr_kspace import auto_sigma, select_kspace

DTYPE = torch.double


def _cubic(*lengths):
    return torch.stack([torch.eye(3, dtype=DTYPE) * L for L in lengths])


def test_auto_sigma_matches_the_official_formula_for_a_5A_cutoff():
    alpha = math.sqrt(-math.log(1e-3)) / 5.0
    assert abs(auto_sigma(5.0) - 1.0 / (math.sqrt(2.0) * alpha)) < 1e-15
    assert abs(auto_sigma(5.0) - 1.3446) < 1e-3


def test_weights_are_normalised_padded_rows_are_empty_and_k_zero_is_excluded():
    ks = select_kspace(_cubic(12.0, 20.0, 25.0), 5.0)
    assert ks.kvecs.shape[0] == 3 and ks.mask.sum(dim=1).tolist() == sorted(ks.mask.sum(dim=1).tolist())
    torch.testing.assert_close(ks.weights.sum(dim=1), torch.ones(3, dtype=DTYPE), atol=1e-12, rtol=0)
    assert (ks.weights[~ks.mask] == 0).all() and (ks.kvecs[~ks.mask] == 0).all()
    assert ((ks.kvecs[ks.mask] ** 2).sum(-1) > 1e-12).all()


@pytest.mark.parametrize("dtype", [torch.double, torch.float32])
def test_negative_and_mixed_sign_wave_vectors_are_kept(dtype):
    ks = select_kspace(_cubic(15.0).to(dtype), 5.0)
    k = ks.kvecs[0][ks.mask[0]]
    n = torch.round(k * 15.0 / (2 * math.pi)).to(torch.long)
    present = {tuple(r) for r in n.tolist()}
    assert (1, 0, 0) in present and (-1, 0, 0) in present
    assert (1, -1, 0) in present and (-1, 1, 0) in present and (1, -1, -1) in present
    assert all((-a, -b, -c) in present for a, b, c in present)


def test_kept_modes_cover_the_requested_weight_and_dropped_modes_are_lighter():
    L, r_cut, sig = 15.0, 5.0, auto_sigma(5.0)
    ks = select_kspace(_cubic(L), r_cut)
    kept_k2 = (ks.kvecs[0][ks.mask[0]] ** 2).sum(-1)
    kept_w = torch.exp(-0.5 * sig * sig * kept_k2) / kept_k2
    ks_full = select_kspace(_cubic(L), r_cut, eps_mass=0.0)
    full_k2 = (ks_full.kvecs[0][ks_full.mask[0]] ** 2).sum(-1)
    full_w = torch.exp(-0.5 * sig * sig * full_k2) / full_k2
    assert kept_w.sum() >= (1 - 1e-3) * full_w.sum() - 1e-12
    assert kept_w.sum() < full_w.sum()
    assert kept_w.min() >= full_w[~torch.isin(full_k2, kept_k2)].max() - 1e-12


def test_fixed_cube_mode_reproduces_the_legacy_grid():
    ks = select_kspace(_cubic(10.0), 5.0, sigma=5.0, n_max=2)
    assert ks.mask.sum().item() == 5 ** 3 - 1


def test_select_kspace_matches_the_repo_column_convention_for_a_non_cubic_cell():
    # Lattice vectors are the columns of V (utils.pw_bases.make_wavevectors). Every k must satisfy exp(i k.a_j)=1 for each
    # lattice vector a_j, and the k-set must match make_wavevectors' k-set for the same Miller cube.
    import math
    from utils.pw_bases import make_wavevectors

    torch.manual_seed(0)
    V = (torch.eye(3, dtype=torch.double) * 10.0 + 1.5 * torch.randn(3, 3, dtype=torch.double)).unsqueeze(0)
    ks = select_kspace(V, 5.0, n_max=2)
    k = ks.kvecs[0][ks.mask[0]]
    phase = k @ V[0]  # (M,3): k . a_j for each column a_j
    frac = phase / (2 * math.pi)
    assert (frac - frac.round()).abs().max().item() < 1e-12
    ref, _, _ = make_wavevectors(V, 2)
    ref = ref[0][ref[0].norm(dim=-1) > 1e-9]
    assert torch.cdist(k, ref, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1).values.max().item() < 1e-12
