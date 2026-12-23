# standalone

Function index of `longrange/standalone/`: the 4G-HDNNP (`hdnnp4g*.py`, see `docs/hdnnp4g.md`) and the LODE baseline (`lode*.py`, see `docs/lode.md`); their prose, sources and specs stay in those files. The wrappers under `trainers/` (and LOREM, which lives in metatrain) are listed in the per-model docs.

| Function | Location | Implements |
|---|---|---|
| `AtomicNets.forward` | hdnnp4g.py:32 | per-species tanh MLP, one scalar per atom |
| `HDNNP4G.hardness` | hdnnp4g.py:69 | J_i = softplus(raw), eV/e^2 |
| `HDNNP4G.raw_features` | hdnnp4g.py:85 | unscaled symmetry functions G_i |
| `HDNNP4G.parts` | hdnnp4g.py:91 | chi_i from G_i; q from QEq (eqs 5-7); E_elec (eq 3); E_short = sum_i E_i(G_i, q_i) (eq 8) |
| `HDNNP4G.energy` | hdnnp4g.py:105 | E_total = E_elec + E_short (eq 1) |
| `HDNNP4G.forward` | hdnnp4g.py:109 | F = -dE/dr by autograd |
| `HDNNP4G.fit_scaling` | hdnnp4g.py:113 | per-species mean/std input scaling |
| `HDNNP4G.fit_reference_energies` | hdnnp4g.py:123 | least-squares per-species energy offsets |
| `build_hdnnp4g` | hdnnp4g.py:129 | factory registered as `hdnnp4g` |
| `save_model` | hdnnp4g_calc.py:14 | model.pt: config, state, meta |
| `load_model` | hdnnp4g_calc.py:18 | rebuild and load model.pt |
| `make_calculator` | hdnnp4g_calc.py:25 | ASE calculator: energy, forces, charges |
| `HDNNP4GConfig.to_dict` | hdnnp4g_config.py:22 | builtin-typed config for checkpoints |
| `HDNNP4GConfig.from_dict` | hdnnp4g_config.py:28 | dict or config to config |
| `frame_total_charge` | hdnnp4g_data.py:36 | total_charge, else rounded sum of reference charges, else 0 |
| `load_frames` | hdnnp4g_data.py:45 | extxyz to frames (cell, pbc, charge, REF_charges) |
| `make_batch` | hdnnp4g_data.py:57 | frames to contract Batch plus targets |
| `composition_counts` | hdnnp4g_data.py:67 | species counts per frame |
| `num_features` | hdnnp4g_descriptors.py:24 | F = S*n_radial + S(S+1)/2*n_angular |
| `cutoff_function` | hdnnp4g_descriptors.py:28 | fc = (cos(pi r/rc)+1)/2 |
| `symmetry_functions` | hdnnp4g_descriptors.py:61 | G2 radial and G3/G4 angular, resolved by neighbor species |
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
| `LodeConfig.to_dict` | lode.py:33 | config as nested dict for checkpoints |
| `LodeConfig.from_dict` | lode.py:39 | inverse of `to_dict` |
| `LodeModel.species_index` | lode.py:76 | atomic number to species slot, rejects unknown elements |
| `LodeModel.long_range` | lode.py:83 | (N, S n) field coefficients, periodic and isolated graphs routed separately |
| `LodeModel.features` | lode.py:102 | concatenated short-range spectrum and field coefficients |
| `LodeModel.atomic_energies` | lode.py:111 | MLP of standardized features and center one-hot plus reference energy |
| `LodeModel.energy` | lode.py:116 | E = sum_i e_i per graph |
| `LodeModel.forward` | lode.py:121 | contract output, F = -dE/dr |
| `LodeModel.fit_feature_statistics` | lode.py:125 | feature mean and std |
| `LodeModel.fit_references` | lode.py:136 | per-species reference energies by least squares |
| `build_lode` | lode.py:147 | registered builder `lode` (import the module to register) |
| `gto_sigmas` | lode_basis.py:21 | sigma_n = sqrt(n) r0 / N |
| `orthonormalizer` | lode_basis.py:26 | Loewdin orthonormal GTO basis, analytic Gram |
| `RadialBank.radial` | lode_basis.py:60 | R_n(r) |
| `RadialBank.fourier` | lode_basis.py:70 | I_n(k) = int r^2 R_n j_0(kr) dr, 4-point table interpolation |
| `graph_pairs` | lode_graph.py:10 | ordered same-graph pairs |
| `image_pairs` | lode_graph.py:18 | pairs and vectors within a cutoff over periodic images |
| `pad_slots` | lode_graph.py:41 | slot of each atom in a padded per-graph layout |
| `LongRangeConfig.resolved_k_cutoff` | lode_lr.py:24 | default 2 pi / sigma |
| `periodic_coefficients` | lode_lr.py:28 | c = 2 sqrt(4 pi)/V sum_k 4 pi e^{-s^2 k^2/2}/k^2 Re[S_a* e^{ikr_i}] I_n(k) |
| `isolated_coefficients` | lode_lr.py:55 | shell average [F(r+d) - F(r-d)] / (2 r d) of erf(d/a)/d |
| `featomic_coefficients` | lode_lr.py:73 | same coefficients from featomic LodeSphericalExpansion |
| `sh_index` | lode_sh.py:10 | l^2 + l + m |
| `real_spherical_harmonics` | lode_sh.py:14 | real Y_lm up to l_max |
| `feature_dim` | lode_sr.py:22 | size of the short-range feature vector |
| `density_coefficients` | lode_sr.py:27 | A_{i a n lm} = sum_j fc g_n Y_lm |
| `power_spectrum` | lode_sr.py:41 | A_00 and p_l = sum_m A A / sqrt(2l+1) |
