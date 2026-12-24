# hdnnp4g

PyTorch 4G-HDNNP (Ko, Finkler, Goedecker, Behler, Nat. Commun. 12, 398 (2021), doi 10.1038/s41467-020-20427-2): element networks on symmetry functions give electronegativities, charge equilibration of Gaussian charges gives q, and a second set of networks takes (G_i, q_i) for the short-range energy. Registered as `hdnnp4g` (contract model) with the native trainer `python -m baselines.trainers.hdnnp4g_wrapper`; equation numbers refer to the arXiv version 2009.06484.

| Function | Location | Implements |
|---|---|---|
| `AtomicNets.forward` | hdnnp4g.py:32 | per-species tanh MLP, one scalar per atom |
| `HDNNP4G.hardness` | hdnnp4g.py:71 | J_i = softplus(raw), eV/e^2 |
| `HDNNP4G.raw_features` | hdnnp4g.py:87 | unscaled symmetry functions G_i |
| `HDNNP4G.parts` | hdnnp4g.py:93 | chi_i from G_i; q from QEq (eqs 5-7); E_elec (eq 3); E_short = sum_i E_i(G_i, q_i) (eq 8) |
| `HDNNP4G.energy` | hdnnp4g.py:107 | E_total = E_elec + E_short (eq 1) |
| `HDNNP4G.forward` | hdnnp4g.py:111 | F = -dE/dr by autograd |
| `HDNNP4G.fit_scaling` | hdnnp4g.py:115 | per-species mean/std input scaling |
| `HDNNP4G.fit_reference_energies` | hdnnp4g.py:125 | least-squares per-species energy offsets |
| `build_hdnnp4g` | hdnnp4g.py:131 | factory registered as `hdnnp4g` |
| `save_model` | hdnnp4g_calc.py:14 | model.pt: config, state, meta |
| `load_model` | hdnnp4g_calc.py:18 | rebuild and load model.pt |
| `make_calculator` | hdnnp4g_calc.py:25 | ASE calculator: energy, forces, charges |
| `HDNNP4GConfig.to_dict` | hdnnp4g_config.py:22 | builtin-typed config for checkpoints |
| `HDNNP4GConfig.from_dict` | hdnnp4g_config.py:28 | dict or config to config |
| `frame_total_charge` | hdnnp4g_data.py:36 | total_charge, else rounded sum of reference charges, else 0 |
| `load_frames` | hdnnp4g_data.py:45 | extxyz to frames (cell, pbc, charge, REF_charges) |
| `make_batch` | hdnnp4g_data.py:57 | frames to contract Batch plus targets |
| `composition_counts` | hdnnp4g_data.py:71 | species counts per frame |
| `num_features` | hdnnp4g_descriptors.py:25 | F = S*n_radial + S(S+1)/2*n_angular |
| `cutoff_function` | hdnnp4g_descriptors.py:29 | fc = (cos(pi r/rc)+1)/2 |
| `symmetry_functions` | hdnnp4g_descriptors.py:67 | G2 radial and G3/G4 angular, resolved by neighbor species |
| `pad_layout` | hdnnp4g_geometry.py:22 | slot of each atom inside its graph |
| `to_padded` | hdnnp4g_geometry.py:33 | flat (N,...) to (B,n,...) |
| `from_padded` | hdnnp4g_geometry.py:39 | (B,n,...) back to flat |
| `safe_cell` | hdnnp4g_geometry.py:43 | identity cell for graphs without pbc |
| `wrap_positions` | hdnnp4g_geometry.py:47 | fold periodic axes into the cell |
| `image_shifts` | hdnnp4g_geometry.py:63 | lattice shifts and validity per graph |
| `neighbor_tensors` | hdnnp4g_geometry.py:74 | padded neighbor list within the cutoff, images included |
| `gaussian_pair_matrix` | hdnnp4g_qeq.py:17 | M_ij = k_e erf(r/(sqrt2 gamma_ij))/r, M_ii = k_e/(sigma_i sqrt(pi)) (eqs 3, 4, 6) |
| `ewald_gaussian_matrix` | hdnnp4g_qeq.py:28 | periodic M: Ewald minus Gaussian erfc correction plus Gaussian self term |
| `coulomb_matrix` | hdnnp4g_qeq.py:68 | direct for molecules, Ewald for graphs with pbc |
| `solve_qeq` | hdnnp4g_qeq.py:78 | bordered linear system of eq 7 |
| `electrostatic_energy` | hdnnp4g_qeq.py:88 | E_elec = q^T M q / 2 |
| `epoch_order` | hdnnp4g_train.py:34 | permutation depending only on (seed, epoch) |
| `loss_terms` | hdnnp4g_train.py:39 | per-atom energy, force and reference-charge mean squared errors |
| `weighted` | hdnnp4g_train.py:52 | weighted sum of the loss terms |
| `set_charge_trainable` | hdnnp4g_train.py:58 | freeze or unfreeze chi network and hardness |
| `train` | hdnnp4g_train.py:81 | epochs with checkpoint, exact resume and best-validation state |
| `model_path` | trainers/hdnnp4g_wrapper.py:28 | model.pt location |
| `resolve_configs` | trainers/hdnnp4g_wrapper.py:32 | CLI to model and training configs |
| `resolve_device` | trainers/hdnnp4g_wrapper.py:44 | `auto` to cuda when available, else cpu; an unavailable cuda is an error |
| `initialize` | trainers/hdnnp4g_wrapper.py:52 | input scaling and energy offsets from the training set |
| `evaluate` | trainers/hdnnp4g_wrapper.py:65 | shared evaluator on val and test, writes metrics.json |
| `load_calculator` | trainers/hdnnp4g_wrapper.py:88 | ASE calculator from a run directory |
| `run` | trainers/hdnnp4g_wrapper.py:94 | train (on the `--train-fraction` subset when below 1) then evaluate on the full val and test files |
| `build_parser` | trainers/hdnnp4g_wrapper.py:135 | CLI parser |
| `main` | trainers/hdnnp4g_wrapper.py:160 | CLI entry |

## Sources (verified: true unless marked)

| Item | URL | License |
|---|---|---|
| Paper, arXiv 2009.06484 (read in full) | https://arxiv.org/abs/2009.06484 | arXiv non-exclusive distribution license (abstract page); the published version is CC BY 4.0 |
| Paper, PMC7811002 | https://pmc.ncbi.nlm.nih.gov/articles/PMC7811002 | CC BY 4.0 (Crossref and Europe PMC records) |
| RuNNer (reference code, implements 4G-HDNNP) | https://gitlab.com/runner-suite/runner2 (older: https://www.uni-goettingen.de/en/560580.html) | GPL-3 (LICENSE file text of the GitLab project read; also stated by the paper) |
| n2p2 | https://github.com/CompPhysVienna/n2p2 | GPL-3.0-or-later (README read); 4G support not confirmed |
| CENT, Ghasemi et al., Phys. Rev. B 92, 045131 (2015) | doi 10.1103/PhysRevB.92.045131 | not read |

Nothing was copied from RuNNer; no numerical cross-check against it was done (not installed). The implementation is from the paper equations.

## What is implemented

- Symmetry functions: Behler 2011 radial G2 (eta, Rs) and angular G3 (narrow, with r_jk) or G4 (wide), cosine cutoff, resolved by neighbor species (radial per species, angular per unordered species pair); angular sums run over unordered neighbor pairs j<k with prefactor 2^(1-zeta). Default parameter grids and the 5 A cutoff are placeholders (paper: 8-10 bohr, 12-54 functions per element, parameters only in its SI).
- Networks: tanh, two hidden layers of 15 (paper), linear output, one network per species for chi and one for E_i; inputs scaled by per-species mean and std of the training set; E_i gets a per-species offset from a composition least-squares fit.
- QEq: Gaussian widths sigma = covalent radii (paper), J_i trainable per species (softplus, eV/e^2, init 6), A and the Lagrange system exactly as eqs 3, 4, 6, 7, solved batched with a padded dense bordered system (O(n^3) per graph, intended for tens to low hundreds of atoms).
- Periodic cells: Gaussian charges via point-charge tin-foil Ewald (existing kernels' conventions) minus the real-space erfc(r/(sqrt2 gamma)) correction plus the Gaussian self term; the real-space cutoff is raised to s*2*sigma_max (s = sqrt(-ln eps)) so the Gaussian correction converges. Graphs with any pbc axis use the full cell as 3D periodic (as LES does); slabs need vacuum padding in the cell (the Au2-MgO file has 26 A in z). Net-charged cells use the point-charge background convention, a Q^2-dependent constant absorbed in training.
- Loss: w_e mean((dE/N)^2) + w_f mean(dF^2) + w_q mean(dq^2) with Adam, joint end to end. Reference charges are an auxiliary loss when the extxyz has the per-atom array `REF_charges` (`--charge-key` selects another array); `--charge-stage-epochs k` reproduces the RuNNer-style order: first k epochs fit only chi networks and J on the reference charges, then they are frozen. Without charge labels the chi network is trained through energies and forces only (CENT-like).
- Total charge: `total_charge` in the extxyz header, else the rounded sum of the reference charges, else 0; enters only through the QEq constraint.
- Devices: `--device cpu` (default) | `cuda` | `auto` (cuda if available). Batches, targets and model live on the device; QEq (dense bordered solve, float64), Ewald and the symmetry functions run there, the least-squares energy offsets stay on the CPU. On CUDA the element networks run on all atoms and are selected by species (no boolean indexing). Checkpoints and `model.pt` are device independent (loaded with `map_location`, `model.pt` stored on the CPU), so a run started on one device resumes on the other. Float64 CPU vs CUDA agree to about 1e-15 (energy, forces, charges; tests print them). CUDA training is not bit-reproducible (atomics in the index backward, residual ~1e-16 per parameter over 12 steps even with `use_deterministic_algorithms`); the wrapper therefore keeps `set_seed(..., deterministic=False)`. About 11 host syncs per step remain, all from dynamic shapes (padded atom count, neighbor count, image and k-vector grids) or linalg error checks.
- Resume: `checkpoint_latest.pt` every epoch (model, Adam state, step, RNG, best-validation state); epoch order depends only on (seed, epoch). Final model is the best-validation epoch (last epoch without validation data).

## Deviations from the paper (not implemented)

- RuNNer trains with the element-decoupled Kalman filter; here Adam. Hyperparameters (lr 1e-3, weights 1/1/1, epochs 1) are placeholders like the other wrappers.
- The screening of the short-range Coulomb part used for the short-range fit targets (paper: inner 1.69-2.54 A, outer = SF cutoff) is not implemented; the short networks absorb it because the energy is fit end to end.
- Hirshfeld reference charges come from the data set; none are computed here.

## G5 spec: reproduction of Ko et al. on the cace-lr-fit sets

Data (cace-lr-fit c009da6, `fit-4hdnnp-*`; xyz files carry `energy`, `forces` and a per-atom charge array under different names, no `total_charge` in three of four): carbon chains `both.xyz` (10,019 frames, `initial_charges`, charge 0 for 12-atom C10H2 and +1 for 13-atom C10H3+, summing to 0/+1), Ag3 `Ag-cluster.xyz` (11,013 frames, `initial_charges`, `tot_charge` -1.0 for 5,999 frames and +1.0 for 5,014), NaCl `NaCl.xyz` (5,000 frames, `charge`; 2,500 x 16 atoms Na8Cl8 and 2,500 x 17 atoms Na9Cl8, per-atom charges sum to +1), Au2-MgO-Al `Au-MgO-Al.xyz` (5,000 frames of 110 atoms, `charge`, pbc T T T, 9.05 x 9.05 x 26.46 A cell, charges sum to 0). All four are non-periodic except Au2-MgO. Paper counts say Ag3 10,019 and organic 11,013; the files have them the other way round (the paper's wording is the likely swap; recorded, not resolved).
Conversion is done by `datasets/ko_sets.py` and `export_ko_*` (see export_cell.md): `energy` to `REF_energy`, `forces` to `REF_forces`, the charge array to `REF_charges`, `total_charge` written, cell and pbc kept; the wrapper reads the export unchanged.
Split (paper): 90% training, 10% independent test, random; no separate validation set is described (we carve a validation set from training, which the paper does not do; report it).
Not stated in the paper: split seed, symmetry-function parameters (SI), epoch count, optimizer settings beyond RuNNer defaults.

Numbers in the paper (arXiv 2009.06484, Table I and II; units as printed):

| Quantity | Value | verified |
|---|---|---|
| Table I, C10H2 energy meV/atom, charges 1e-3 e, forces eV/A (mean errors, DFT-optimized structures) | 2G 0.684 / - / 0.095; 3G unscaled 1.255 / 19.72 / 0.430; 3G scaled 2.193 / 10.76 / 0.138; 4G 0.463 / 4.820 / 0.032 | true |
| Table I, C10H3+ same columns | 2G 0.922 / - / 0.127; 3G unscaled 0.046 / 17.82 / 0.658; 3G scaled 1.425 / 17.72 / 0.259; 4G 0.176 / 5.048 / 0.042 | true |
| Average 4G force error over both molecules | 0.037 eV/A | true |
| Ag3 4G energy error | Ag3- 1.166, Ag3+ 0.320 meV/atom | true |
| Ag3 2G energy error | 0.605 and 2.017, printed as "eV/atom" (inconsistent with the meV/atom 4G values, likely meV) | false |
| NaCl 2G/3G deviation from DFT curves | about 1 meV/atom; 4G curves "very accurate", no number | true |
| Table II, E(wetting) - E(non-wetting) meV, doped / undoped | DFT -2.7 / 928.9; 2G 375.0 / 375.0; 4G -41.0 / 975.4 | true |
| Au-O bond length of the non-wetting minimum, doped / undoped | 4G 2.342 / 2.177 A; DFT 2.332 / 2.190 A; 2G 2.256 A in both | true |
| Charge shift on Au2 by doping | about -0.2 e | true |
| Network setup | 12-54 inputs, two hidden layers of 15, tanh, R_c 4.23 A for carbon chains, sigma = covalent radii, 90/10 split | true |

A reproduction compares, per system, on our own random 90/10 split: (a) carbon chain and Ag3: test energy MAE per atom, force MAE and charge MAE against Table I and the Ag3 values (the paper's Table I is on DFT-optimized structures, not on the random test set, so evaluate also on the relaxed structures if they are extracted from the data); (b) NaCl: the Na-Na distance of the two local minima along the path of Fig. 6 and the energy and force curves of Fig. 7 and 8, qualitatively (4G distinguishes Na8Cl8+ and Na9Cl8+ minima, 2G does not; no numbers in the text); (c) Au2-MgO: Table II wetting minus non-wetting energies and the Au-O bond lengths. Items (b) and (c) need DFT-optimized structures and relaxation paths that are not in the xyz files (`dft-optimized-struct` in the Au directory may hold them; not inspected), so the quantitative comparison is limited to (a) unless they are supplied. G4 in the plan is qualitative; this spec makes no claim beyond that.

## Reference energy fit

`fit_reference_energies` solves the composition least squares with the minimum-norm driver (`gelsd`, CPU). The default `gelsy` driver returns a different null-space component from run to run when the composition matrix is rank-deficient (for example every frame has the same stoichiometry, as in a fixed-composition liquid or a tiny split), so two runs with the same seed started from different offsets. The prediction on the training compositions is unchanged, but the parameters and the trained model differ.
