from __future__ import annotations

import torch

from stage_1.experiments.neurreps.lr_sr.rsa_attention import RSAAttention

DTYPE = torch.double
torch.set_default_dtype(DTYPE)


def _make_inputs(B=2, N=8, C=6, box=10.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    f_in0 = torch.randn(B, N, C, 1, dtype=DTYPE, generator=g)
    x = torch.rand(B, N, 3, dtype=DTYPE, generator=g) * box
    mask = torch.ones(B, N, dtype=torch.bool)
    V = (torch.eye(3, dtype=DTYPE) * box).unsqueeze(0).expand(B, 3, 3).contiguous()
    return f_in0, x, mask, V


def test_translation_invariance():
    torch.manual_seed(42)
    mod = RSAAttention(feature_dim=6, n_max=1, sigma=5.0, hidden_dim=16).to(DTYPE)
    mod.eval()
    f_in0, x, mask, V = _make_inputs()
    shift = torch.randn(1, 1, 3, dtype=DTYPE) * 3.0
    with torch.no_grad():
        out0 = mod(f_in0, x, mask, V)
        out1 = mod(f_in0, x + shift, mask, V)
    torch.testing.assert_close(out0, out1, atol=1e-8, rtol=1e-8)


def test_periodic_image_invariance():
    torch.manual_seed(42)
    mod = RSAAttention(feature_dim=6, n_max=1, sigma=5.0, hidden_dim=16).to(DTYPE)
    mod.eval()
    f_in0, x, mask, V = _make_inputs()
    x2 = x.clone()
    x2[:, 0] = x2[:, 0] + V[:, 0]
    with torch.no_grad():
        out0 = mod(f_in0, x, mask, V)
        out1 = mod(f_in0, x2, mask, V)
    torch.testing.assert_close(out0, out1, atol=1e-7, rtol=1e-7)


def test_forward_backward_finite():
    torch.manual_seed(1)
    mod = RSAAttention(feature_dim=6, n_max=1, sigma=5.0, hidden_dim=16).to(torch.float32)
    f_in0, x, mask, V = _make_inputs()
    f_in0, x, V = f_in0.float(), x.float(), V.float()
    out = mod(f_in0, x, mask, V)
    loss = out.pow(2).sum()
    loss.backward()
    assert torch.isfinite(loss)
    for p in mod.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def _direct_reference(mod, f_in0, x, node_mask, kvecs, w_k):
    """The original direct RSA forward, kept as a reference."""
    m = node_mask.to(x.dtype)
    h = f_in0.squeeze(-1)
    q, k, v = mod.qkv(h).chunk(3, dim=-1)
    q = mod.act(q) * m.unsqueeze(-1)
    k = mod.act(k) * m.unsqueeze(-1)
    phase = torch.einsum("bni,bmi->bnm", x, kvecs)
    cos, sin = phase.cos(), phase.sin()

    def rope(t):
        a, b = t[..., 0::2].unsqueeze(2), t[..., 1::2].unsqueeze(2)
        c, s = cos.unsqueeze(-1), sin.unsqueeze(-1)
        return torch.cat([a * c - b * s, a * s + b * c], dim=-1)

    q_rot, k_rot = rope(q) * mod.scale_q, rope(k)
    kv = torch.einsum("bnmc,bnd,bn->bmcd", k_rot, v, m)
    beta = torch.einsum("bnmc,bmcd->bnmd", q_rot, kv)
    return (torch.einsum("bnmd,bm->bnd", beta, w_k) * m.unsqueeze(-1)).unsqueeze(-1)


def test_factorised_forward_matches_direct_reference_with_padded_modes_and_masked_atoms():
    from stage_1.experiments.neurreps.lr_sr.lr_kspace import select_kspace

    torch.manual_seed(7)
    B, N, C = 3, 9, 8
    mod = RSAAttention(feature_dim=C, n_max=None, sigma=None, r_cut=5.0, hidden_dim=16).to(DTYPE)
    g = torch.Generator().manual_seed(1)
    f_in0 = torch.randn(B, N, C, 1, dtype=DTYPE, generator=g)
    x = torch.rand(B, N, 3, dtype=DTYPE, generator=g) * 16.0
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[1, -2:] = False
    V = torch.stack([torch.eye(3, dtype=DTYPE) * L for L in (12.0, 15.0, 17.5)])
    ks = select_kspace(V, 5.0)
    assert ks.mask.sum(dim=1).unique().numel() > 1 and not ks.mask.all()
    out = mod(f_in0, x, mask, V, kspace=ks)
    ref = _direct_reference(mod, f_in0, x, mask, ks.kvecs, ks.weights)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


def test_legacy_mode_is_unchanged_in_value_and_keeps_the_output_norm():
    torch.manual_seed(5)
    mod = RSAAttention(feature_dim=6, n_max=1, sigma=5.0, hidden_dim=16).to(DTYPE)
    assert mod.out_norm is not None
    f_in0, x, mask, V = _make_inputs()
    kvecs, w_k = mod._kspace(V, None, 2, x)
    mod.out_norm = None
    out = mod(f_in0, x, mask, V)
    ref = _direct_reference(mod, f_in0, x, mask, kvecs, w_k)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


def test_official_mode_has_no_output_norm_and_is_translation_and_periodic_invariant():
    torch.manual_seed(11)
    mod = RSAAttention(feature_dim=6, n_max=None, sigma=None, r_cut=5.0).to(DTYPE).eval()
    assert mod.out_norm is None
    f_in0, x, mask, V = _make_inputs(box=14.0)
    shift = torch.randn(1, 1, 3, dtype=DTYPE) * 3.0
    x2 = x.clone()
    x2[:, 0] = x2[:, 0] + V[:, 0]
    with torch.no_grad():
        out0 = mod(f_in0, x, mask, V)
        torch.testing.assert_close(out0, mod(f_in0, x + shift, mask, V), atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(out0, mod(f_in0, x2, mask, V), atol=1e-7, rtol=1e-7)
