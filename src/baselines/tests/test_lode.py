"""LODE standalone baseline: descriptor references (naive loops, brute-force integrals, featomic), symmetries, forces, tails, overfit."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
scipy_integrate = pytest.importorskip("scipy.integrate")

from baselines.longrange.kernels import EwaldConfig, ewald_reciprocal_energy  # noqa: E402
from baselines.longrange.standalone import lode as lode_mod  # noqa: E402
from baselines.longrange.standalone.lode_basis import RadialBank, RadialConfig, gto_sigmas, orthonormalizer  # noqa: E402
from baselines.longrange.standalone.lode_lr import LongRangeConfig, isolated_coefficients, periodic_coefficients  # noqa: E402
from baselines.longrange.standalone.lode_sh import real_spherical_harmonics, sh_index  # noqa: E402
from baselines.longrange.standalone.lode_sr import ShortRangeConfig, density_coefficients, power_spectrum  # noqa: E402

torch.set_default_dtype(torch.float64)
SQRT_4PI = math.sqrt(4 * math.pi)
RC = RadialConfig(n_radial=3, radius=2.5)
LR = LongRangeConfig(smearing=0.8, k_cutoff=4.0)


def small_model(**kw):
    cfg = dict(species=(1, 6, 7, 8, 11, 17), sr=ShortRangeConfig(r_cut=3.5, n_radial=3, l_max=2), lr=LongRangeConfig(smearing=1.0), radial=RadialConfig(n_radial=3, radius=3.0, table_size=4096, n_quad=256), hidden=(16, 16))
    cfg.update(kw)
    return lode_mod.LodeModel(lode_mod.LodeConfig(**cfg))


def radial_numpy(r, rc=RC):
    sig = gto_sigmas(rc.n_radial, rc.radius)
    prim = np.stack([r**n * np.exp(-0.5 * (r / sig[n]) ** 2) for n in range(rc.n_radial)])
    return orthonormalizer(rc.n_radial, rc.radius) @ prim


def fourier_quad(k, rc=RC):
    """I_n(k) by scipy adaptive quadrature, one n at a time."""
    out = []
    for n in range(rc.n_radial):
        f = lambda r: r**2 * radial_numpy(np.array([r]), rc)[n, 0] * (np.sinc(k * r / np.pi))  # noqa: E731
        out.append(scipy_integrate.quad(f, 0, 12 * gto_sigmas(rc.n_radial, rc.radius).max(), epsabs=1e-13, epsrel=1e-13, limit=400)[0])
    return np.array(out)


def test_spherical_harmonics_are_orthonormal_and_obey_the_addition_theorem():
    l_max = 4
    x, w = np.polynomial.legendre.leggauss(24)
    phi = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    z, ph = np.meshgrid(x, phi, indexing="ij")
    s = np.sqrt(1 - z**2)
    unit = torch.tensor(np.stack([s * np.cos(ph), s * np.sin(ph), z], -1).reshape(-1, 3))
    weights = torch.tensor(np.repeat(w, len(phi)) * (2 * np.pi / len(phi)))
    y = real_spherical_harmonics(unit, l_max)
    gram = (y * weights[:, None]).T @ y
    err_orth = float((gram - torch.eye(y.shape[1])).abs().max())
    a, b = torch.randn(3), torch.randn(3)
    a, b = a / a.norm(), b / b.norm()
    ya, yb = real_spherical_harmonics(a[None], l_max)[0], real_spherical_harmonics(b[None], l_max)[0]
    err_add = max(abs(float(ya[sh_index(l, -l) : sh_index(l, l) + 1] @ yb[sh_index(l, -l) : sh_index(l, l) + 1]) - (2 * l + 1) / (4 * math.pi) * float(np.polynomial.legendre.legval(float(a @ b), [0] * l + [1]))) for l in range(l_max + 1))
    print(f"SH orthonormality error {err_orth:.2e}, addition theorem error {err_add:.2e}")
    assert err_orth < 1e-13 and err_add < 1e-14


def test_radial_basis_is_orthonormal_and_fourier_table_matches_quadrature():
    bank = RadialBank(RC, k_max=6.0)
    gram = bank.quad_wr.T @ bank.radial(bank.quad_r)
    err_gram = float((gram - torch.eye(RC.n_radial)).abs().max())
    k = torch.tensor([0.0, 0.37, 1.9, 3.3333, 5.99])
    table = bank.fourier(k)
    ref = torch.tensor(np.stack([fourier_quad(float(v)) for v in k]))
    err_tab = float((table - ref).abs().max())
    print(f"radial Gram error {err_gram:.2e}; I_n(k) table vs scipy quad max abs error {err_tab:.2e} (max |I| {float(ref.abs().max()):.2f})")
    assert err_gram < 1e-12 and err_tab < 1e-10


def naive_periodic(positions, species, cell_rows, k_cut, sigma, rc, num_species):
    """Explicit loops over atoms, species, k-vectors; I_n(k) from adaptive quadrature."""
    recip = 2 * np.pi * np.linalg.inv(cell_rows).T
    vol = abs(np.linalg.det(cell_rows))
    n_atoms = len(positions)
    out = np.zeros((n_atoms, num_species, rc.n_radial))
    for a in range(-6, 7):
        for b in range(-6, 7):
            for c in range(-6, 7):
                k = a * recip[0] + b * recip[1] + c * recip[2]
                k2 = k @ k
                if k2 == 0 or k2 > k_cut**2 or (a, b, c) < (0, 0, 0):  # half space: one of each +-k pair
                    continue
                if (a, b, c) == (0, 0, 0):
                    continue
                i_n = fourier_quad(math.sqrt(k2), rc)
                for i in range(n_atoms):
                    for s in range(num_species):
                        s_k = sum(np.exp(-1j * (k @ positions[j])) for j in range(n_atoms) if species[j] == s)
                        field = 4 * np.pi / k2 * math.exp(-0.5 * sigma**2 * k2) * s_k * np.exp(1j * (k @ positions[i]))
                        out[i, s] += 2 * SQRT_4PI / vol * field.real * i_n
    return out


def periodic_fixture():
    pos = torch.tensor([[0.3, 0.2, 0.1], [2.1, 1.7, 0.9], [1.0, 3.1, 2.2], [3.3, 0.4, 3.9]])
    species = torch.tensor([0, 1, 0, 1])
    rows = torch.tensor([[4.0, 0.0, 0.0], [0.3, 4.4, 0.0], [0.0, 0.2, 5.0]])
    return pos, species, rows


def test_periodic_coefficients_match_naive_loops():
    pos, species, rows = periodic_fixture()
    bank = RadialBank(RC, LR.resolved_k_cutoff())
    mine = periodic_coefficients(bank, LR, pos, species, torch.zeros(4, dtype=torch.long), rows.T[None], 2)
    ref = naive_periodic(pos.numpy(), species.numpy(), rows.numpy(), LR.resolved_k_cutoff(), LR.smearing, RC, 2)
    err = float((mine - torch.tensor(ref)).abs().max())
    print(f"periodic coefficients vs naive loops: max abs error {err:.2e} (max |c| {float(mine.abs().max()):.3f})")
    assert err < 1e-10


def test_periodic_coefficients_match_featomic_lode():
    pytest.importorskip("featomic.torch")
    from baselines.longrange.standalone.lode_lr import featomic_coefficients

    pos, species, rows = periodic_fixture()
    cfg = LongRangeConfig(smearing=0.8, k_cutoff=6.0)
    bank = RadialBank(RC, 6.0)
    gi = torch.zeros(4, dtype=torch.long)
    mine = periodic_coefficients(bank, cfg, pos, species, gi, rows.T[None], 2)
    lib = featomic_coefficients(cfg, RC, pos, torch.tensor([1, 8, 1, 8]), gi, rows.T[None], [1, 8])
    err = float((mine - lib).abs().max())
    print(f"pure PyTorch vs featomic LodeSphericalExpansion (l=0): max abs difference {err:.2e} (max |c| {float(lib.abs().max()):.3f})")
    assert err < 1e-10  # the library requests 1e-10 accuracy of its splined radial integrals


def brute_force_isolated(positions, species, sigma, rc, num_species):
    """c_{i,a,n} = int r^2 dr R_n(r) int dOmega Y00 V_a(r_i + r) on a radial x (mu, phi) grid; loops over atoms and radial nodes."""
    r_nodes, r_w = np.polynomial.legendre.leggauss(96)
    r_max = 10 * gto_sigmas(rc.n_radial, rc.radius).max()
    r_nodes, r_w = 0.5 * r_max * (r_nodes + 1), 0.5 * r_max * r_w
    mu, mu_w = np.polynomial.legendre.leggauss(48)
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    m, ph = np.meshgrid(mu, phi, indexing="ij")
    s = np.sqrt(1 - m**2)
    sphere = np.stack([s * np.cos(ph), s * np.sin(ph), m], -1).reshape(-1, 3)
    sphere_w = (np.repeat(mu_w, len(phi)) * (2 * np.pi / len(phi)))
    a = math.sqrt(2) * sigma
    out = np.zeros((len(positions), num_species, rc.n_radial))
    radial = radial_numpy(r_nodes, rc)
    for i, p in enumerate(positions):
        for r, wr, rn in zip(r_nodes, r_w, radial.T):
            x = p + r * sphere
            for j, q in enumerate(positions):
                d = np.linalg.norm(x - q, axis=-1)
                v = np.where(d > 0, np.vectorize(math.erf)(d / a) / np.maximum(d, 1e-300), 2 / (a * math.sqrt(math.pi)))
                out[i, species[j]] += r * r * wr * rn * (sphere_w * v).sum() / SQRT_4PI
    return out


def test_isolated_coefficients_match_brute_force_integration():
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.3, 0.4, -0.2], [-0.8, 1.1, 0.9]])
    species = torch.tensor([0, 1, 0])
    rc = RadialConfig(n_radial=2, radius=1.5, n_quad=256)
    bank = RadialBank(rc, 4.0)
    cfg = LongRangeConfig(smearing=0.7)
    mine = isolated_coefficients(bank, cfg, pos, species, torch.zeros(3, dtype=torch.long), 2)
    ref = brute_force_isolated(pos.numpy(), species.numpy(), cfg.smearing, rc, 2)
    err = float((mine - torch.tensor(ref)).abs().max())
    print(f"isolated coefficients vs 3D brute-force integral: max abs error {err:.2e} (max |c| {float(mine.abs().max()):.3f})")
    assert err < 1e-8


def naive_short_range(positions, species, cell_rows, pbc, cfg, num_species):
    """Power spectrum for l_max = 1 from explicit loops over atoms, neighbors and images; real Y_1m = sqrt(3/4pi) (y, z, x)."""
    n_atoms = len(positions)
    centers = np.linspace(0, cfg.r_cut, cfg.n_radial)
    width = cfg.r_cut / (cfg.n_radial - 1)
    a = np.zeros((n_atoms, num_species, cfg.n_radial, 4))
    reach = [2 if pbc[ax] else 0 for ax in range(3)]
    for i in range(n_atoms):
        for j in range(n_atoms):
            for t in np.ndindex(*(2 * r + 1 for r in reach)):
                shift = (np.array(t) - np.array(reach)) @ cell_rows
                vec = positions[j] + shift - positions[i]
                r = np.linalg.norm(vec)
                if r == 0 or r >= cfg.r_cut:
                    continue
                u = vec / r
                y = np.array([1 / math.sqrt(4 * math.pi), math.sqrt(3 / (4 * math.pi)) * u[1], math.sqrt(3 / (4 * math.pi)) * u[2], math.sqrt(3 / (4 * math.pi)) * u[0]])
                g = np.exp(-0.5 * ((r - centers) / width) ** 2) * 0.5 * (1 + math.cos(math.pi * r / cfg.r_cut))
                a[i, species[j]] += g[:, None] * y[None, :]
    return a


def test_short_range_matches_naive_loops_including_periodic_images():
    cfg = ShortRangeConfig(r_cut=3.0, n_radial=3, l_max=1)
    pos, species, rows = periodic_fixture()
    gi = torch.zeros(4, dtype=torch.long)
    pbc = torch.tensor([[True, True, False]])
    mine = density_coefficients(cfg, pos, species, gi, rows.T[None], pbc, 2)
    ref = naive_short_range(pos.numpy(), species.numpy(), rows.numpy(), [True, True, False], cfg, 2)
    err = float((mine - torch.tensor(ref)).abs().max())
    spec = power_spectrum(cfg, mine)
    print(f"short-range density coefficients vs naive loops: max abs error {err:.2e}; power spectrum shape {tuple(spec.shape)}")
    assert err < 1e-13 and spec.shape == (4, 6 + 2 * 21)


def test_isolated_tail_is_the_hand_computed_one_over_r():
    """Charges +1 and -1 at d = 8 A in vacuum, one Gaussian basis function of width s: the Gaussian source (sigma) smoothed by s is a Gaussian of w^2 = sigma^2 + s^2, so E = -erf(d / (sqrt(2) w)) / d = -0.125 to 1e-14."""
    rc = RadialConfig(n_radial=1, radius=0.8, n_quad=256)
    bank = RadialBank(rc, 4.0)
    cfg = LongRangeConfig(smearing=1.0)
    d, w = 8.0, math.sqrt(1.0 + 0.8**2)
    pos = torch.tensor([[0.0, 0.0, 0.0], [d, 0.0, 0.0]])
    c = isolated_coefficients(bank, cfg, pos, torch.tensor([0, 1]), torch.zeros(2, dtype=torch.long), 2)
    m0 = float(bank.quad_wr[:, 0].sum())  # int r^2 R_0 dr
    energy = -0.5 * float(c[0, 1, 0] + c[1, 0, 0]) / (SQRT_4PI * m0)
    expected = -math.erf(d / (math.sqrt(2) * w)) / d
    print(f"isolated tail energy {energy:.14f}, hand-computed -erf(d/(sqrt2 w))/d = {expected:.14f} (-1/d = {-1 / d}), error {abs(energy - expected):.2e}")
    assert abs(energy - expected) < 1e-13 and abs(expected + 1 / d) < 1e-9


def test_periodic_dimer_tail_matches_ewald_kernel_and_one_over_r():
    """Same dimer in a 40 A cubic box (k = 0 dropped): the coefficient energy equals the Ewald kernel's Gaussian-charge energy, and minus the Gaussian self term equals the isolated -1/d up to the image-dipole term of order 2 pi mu^2 / (3 V)."""
    s_basis, sigma, d, box = 0.2, 1.0, 8.0, 40.0
    rc = RadialConfig(n_radial=1, radius=s_basis)
    cfg = LongRangeConfig(smearing=sigma, k_cutoff=2 * math.pi / sigma * 1.6)
    bank = RadialBank(rc, cfg.resolved_k_cutoff())
    pos = torch.tensor([[10.0, 10.0, 10.0], [10.0 + d, 10.0, 10.0]])
    cell = (box * torch.eye(3))[None]
    c = periodic_coefficients(bank, cfg, pos, torch.tensor([0, 1]), torch.zeros(2, dtype=torch.long), cell, 2)
    q = torch.tensor([1.0, -1.0])
    m0 = float(bank.quad_wr[:, 0].sum())
    energy = 0.5 * float(q[0] * (q[0] * c[0, 0, 0] + q[1] * c[0, 1, 0]) + q[1] * (q[0] * c[1, 0, 0] + q[1] * c[1, 1, 0])) / (SQRT_4PI * m0)
    w = math.sqrt(sigma**2 + s_basis**2)
    kernel = float(ewald_reciprocal_energy(pos, q, torch.zeros(2, dtype=torch.long), cell, EwaldConfig(alpha=1 / (math.sqrt(2) * w), k_cutoff=cfg.resolved_k_cutoff(), half_space=False)))
    expected_iso = -math.erf(d / (math.sqrt(2) * w)) / d + math.sqrt(2 / math.pi) / w  # pair term plus the two Gaussian self terms
    image_dipole = 2 * math.pi * d**2 / (3 * box**3)
    dev = energy - expected_iso
    print(f"periodic dimer: LODE energy {energy:.10f}, Ewald-kernel energy {kernel:.10f}, isolated hand value {expected_iso:.10f}; deviation {dev:+.3e} vs 2 pi mu^2/(3V) = {image_dipole:.3e}")
    assert abs(energy - kernel) < 1e-9
    assert abs(dev) < 2 * image_dipole  # leading finite-size term
