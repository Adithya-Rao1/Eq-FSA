# lode

LODE standalone baseline (Grisafi and Ceriotti, JCP 151, 204105; arXiv:1909.04512): per-atom features are a short-range radial-angular power spectrum plus the l=0 coefficients of the species-resolved Gaussian-smeared Coulomb potential field, fed to an MLP head with autograd forces. Total charge is not an input, k = 0 is dropped, any graph with a pbc axis uses the 3D reciprocal sum and the others a real-space shell-average sum; only l=0 of the field is implemented (no field power spectrum).

Environment: `~/eqfsa/venvs/mlip-lode` on the box: `torch==2.5.0+cu124 featomic==0.6.7 featomic-torch==0.7.6 torch-pme==0.6.0 metatensor-core==0.2.6 metatensor-torch==0.10.8 metatomic-torch==0.1.19 vesin==0.6.2 numpy==2.2.6 scipy==1.15.3 ase==3.29.0 pytest==9.2.0`. featomic's gradients are first order only (second derivatives are silently dropped), so the featomic backend is for checks and inference; training uses the PyTorch backend.

| Function | Location | Implements |
|---|---|---|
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
| `checkpoint_path` | lode_wrapper.py:27 | last checkpoint file |
| `model_path` | lode_wrapper.py:31 | final model file |
| `load_split` | lode_wrapper.py:35 | exported split to frame dicts (cell, pbc, charge) |
| `make_batch` | lode_wrapper.py:45 | frames to contract batch and targets |
| `epoch_order` | lode_wrapper.py:54 | shuffle from sha256(seed:epoch) |
| `loss_terms` | lode_wrapper.py:60 | per-atom energy MSE and force MSE |
| `total_loss` | lode_wrapper.py:70 | weighted sum |
| `validation_loss` | lode_wrapper.py:74 | validation loss over a split |
| `train_epoch` | lode_wrapper.py:86 | one Adam epoch |
| `save_atomic` | lode_wrapper.py:98 | write then rename |
| `config_from_args` | lode_wrapper.py:105 | CLI flags to `LodeConfig` |
| `run` | lode_wrapper.py:113 | train with resume, final model, TRAIN_DONE, metrics.json |
| `load_model` | lode_wrapper.py:162 | model from `lode.pt` |
| `load_calculator` | lode_wrapper.py:169 | ASE calculator |
| `evaluate` | lode_wrapper.py:189 | shared `run_eval.evaluate_run` with the LODE calculator |
| `build_parser` | lode_wrapper.py:200 | CLI |
| `main` | lode_wrapper.py:227 | entry point of the `baselines.trainers.lode_wrapper` module |
