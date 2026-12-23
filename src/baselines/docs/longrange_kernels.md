# longrange_kernels

Batched float64-capable torch kernels for k-vector grids (orthorhombic and triclinic cells, lattice vectors as columns of `cell` (B,3,3)), structure factors and the Ewald energy pieces. Cells must be fully periodic; the Ewald energy is per graph with tin-foil boundaries.

| Function | Location | Implements |
|---|---|---|
| `resolve_ewald` | `config.py:19` | fills alpha, r_cut, k_cutoff from accuracy eps: r_cut = s/alpha, k_cutoff = 2 alpha s, s = sqrt(-ln eps) |
| `reciprocal_lattice` | `kvectors.py:15` | columns of 2 pi inv(cell)^T |
| `kvector_grid` | `kvectors.py:37` | all k = G n with 0 < abs(k) <= k_cutoff, padded with a mask; half space keeps one of each +-k; differentiable in the cell |
| `structure_factor` | `structure_factor.py:7` | S(k) = sum_i q_i exp(i k.r_i), real and imaginary parts |
| `ewald_reciprocal_energy` | `ewald.py:13` | k_e (2 pi / V) sum_k exp(-k^2/4 alpha^2) / k^2 abs(S)^2 |
| `ewald_real_energy` | `ewald.py:27` | k_e / 2 sum q_i q_j erfc(alpha r) / r over periodic images with r < r_cut |
| `ewald_self_energy` | `ewald.py:57` | -k_e alpha / sqrt(pi) sum q_i^2 |
| `ewald_net_charge_energy` | `ewald.py:64` | -k_e pi Q^2 / (2 alpha^2 V) neutralizing background |
| `ewald_energy` | `ewald.py:74` | sum of the four pieces above |

Checks: `tests/test_lr_kernels.py` (L3, L4, autograd forces) and `tests/test_lr_kernels_naive.py` (L11).
