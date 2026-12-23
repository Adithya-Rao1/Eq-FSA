# rsa

Reciprocal-space attention add-on: queries and keys get RoPE-style phases exp(i k.r) on the k-vectors of the cell, a per-graph key-value cache per mode keeps the cost linear in the atoms, and a learned gate mixes the result into the node features. Non-periodic axes use a padded cell along the principal axes of the atoms; the MACE and PaiNN glue add one add-on after every interaction layer.

| Function | Location | Implements |
|---|---|---|
| `effective_cell` | `rsa.py:46` | non-periodic columns replaced by padded principal axes of the atoms, length max(box_min, extent + box_pad) |
| `mode_grid` | `rsa.py:76` | k = G n with abs(k) <= k_cutoff from the kernels, rebuilt from n so it carries the cell gradient |
| `fourier_attention` | `rsa.py:98` | out_m = sum_k sum_n (q_m . w_k k_n) v_n cos(k.(r_m - r_n)) / (q_m . sum_n k_n) |
| `ReciprocalSpaceAttention.set_gate` | `rsa.py:132` | gate off returns exact zeros |
| `ReciprocalSpaceAttention.spectral_weights` | `rsa.py:135` | 2 w(abs(k)) softplus(MLP(rbf(abs(k)))) with a cosine window vanishing at k_cutoff |
| `ReciprocalSpaceAttention.forward` | `rsa.py:142` | update = sigmoid(W [h, lr]) (lr - h), lr = W_o silu(LayerNorm(alpha attn)) |
| `infer_pbc` | `mace_rsa.py:33` | pbc from MACE's synthetic vacuum lattice vectors (max abs r + 1) 5 r_max e_i |
| `model_class` | `mace_rsa.py:60` | ScaleShiftMACE subclass with forward hooks on the product blocks |
| `final_model_path` | `mace_rsa.py:103` | run_dir/mace_rsa.model |
| `build_command` | `mace_rsa.py:107` | MACE run_train command routed through the worker entry point |
| `run` | `mace_rsa.py:112` | native trainer, no-op once the final model exists |
| `worker` | `mace_rsa.py:124` | swaps modules.ScaleShiftMACE for the RSA class, then calls run_train |
| `load_calculator` | `mace_rsa.py:140` | MACECalculator on the saved model |
| `build_parser` | `mace_rsa.py:145` | mace_wrapper CLI plus the rsa-* flags |
| `main` | `mace_rsa.py:156` | CLI entry |
| `RSAConditioned.set_gate` | `painn_rsa.py:62` | gate on or off for every layer |
| `RSAConditioned.forward` | `painn_rsa.py:66` | sets the batch context, then runs PaiNN with hooks on the mixing blocks |
| `build_rsa_nnp` | `painn_rsa.py:82` | model target factory for the SchNetPack experiment config |
| `build_database` | `painn_rsa.py:97` | schnetpack_wrapper database that keeps cell and pbc |
| `build_experiment` | `painn_rsa.py:138` | wrapper experiment with the RSA model target and config |
| `run` | `painn_rsa.py:148` | native trainer, no-op once TRAIN_DONE exists |
| `load_calculator` | `painn_rsa.py:175` | SpkCalculator on best_model |
| `build_parser` | `painn_rsa.py:179` | schnetpack_wrapper CLI without --model, plus the rsa-* flags |
| `main` | `painn_rsa.py:190` | CLI entry |

Checks: `tests/test_rsa.py` (L1, L2, L11, linear cost), `tests/test_mace_rsa.py` and `tests/test_painn_rsa.py` (L1, L2, L5, L6, L10, native trainer).
