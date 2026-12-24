# ewald_mp

Ewald message passing add-on (Kosmala, Gasteiger, Gao, Guennemann, "Ewald-based Long-Range Message Passing for Molecular Graphs", ICML 2023, PMLR 202, arXiv:2303.04791), with glue for PaiNN (SchNetPack) and MACE. Reference code: https://github.com/arthurkosmala/ewaldmp (commit b0a4423), Hippocratic License 3.0 on the added files (the OC20 base is MIT); this module is written from the paper and copies no code.

Periodic graphs (all three pbc flags true) use the k-grid of `kvector_grid` with learned radial filters; every other graph uses the continuum limit, an orientation average of the k-sum in closed form, so it is exactly rotation invariant. Select the glue by file: `painn_ewald.py` (`--model painn`, gate `--ewald-gate on|off`) and `mace_ewald.py` (patches `ScaleShiftMACE.__init__` and runs `mace.cli.run_train` through `--train`; pass `--ewald-periodic` for crystal data).

| Function | Location | Implements |
|---|---|---|
| `EwaldMP.rbf_filter` | `ewald_mp.py:39` | Phi(abs(k)) = W Psi(abs(k)), Gaussian RBF Psi (paper filters, radial case) |
| `EwaldMP.forward` | `ewald_mp.py:43` | M_i = (1/V) sum_k Re[exp(ik.x_i) s_k] Phi(abs(k)), s_k = sum_j h_j exp(-ik.x_j) (Eqs. 10-11); aperiodic: M_i = sum_j h_j int d^3k/(2 pi)^3 Phi(abs(k)) sinc(abs(k) r_ij); zero when the gate is off |
| `EwaldMixing.forward` | `painn_ewald.py:34` | q <- q + EwaldMP(q) after each PaiNN mixing block |
| `EwaldConditioned.set_gate` | `painn_ewald.py:59` | switches every Ewald block on or off |
| `EwaldConditioned.forward` | `painn_ewald.py:63` | passes the batch inputs to the blocks, runs the wrapped PaiNN |
| `build_ewald_nnp` | `painn_ewald.py:79` | model target for the SchNetPack experiment config |
| `run` | `painn_ewald.py:87` | builds database and experiment, launches the SchNetPack trainer |
| `build_parser` | `painn_ewald.py:119` | wrapper CLI plus `--ewald-*` flags |
| `main` | `painn_ewald.py:132` | CLI entry |
| `EwaldProduct.forward` | `mace_ewald.py:53` | adds EwaldMP of the 0e channels to the 0e channels after each MACE product block |
| `attach_ewald` | `mace_ewald.py:74` | wraps `model.products` and registers the batch-context hooks |
| `patch_mace` | `mace_ewald.py:88` | makes every `ScaleShiftMACE` built afterwards carry the add-on |
| `add_ewald_args` | `mace_ewald.py:100` | `--ewald-*` flags |
| `config_from_args` | `mace_ewald.py:109` | `EwaldMPConfig` from the flags |
| `ewald_flags` | `mace_ewald.py:113` | flags that reproduce a config on the launch command |
| `final_model_path` | `mace_ewald.py:119` | `<run_dir>/mace_ewald.model` |
| `build_command` | `mace_ewald.py:123` | the MACE wrapper command routed through this module |
| `run` | `mace_ewald.py:129` | wrapper-style run with resume guard |
| `load_calculator` | `mace_ewald.py:141` | MACE calculator for the trained model |
| `launch_train` | `mace_ewald.py:145` | patches MACE, then runs `mace.cli.run_train` |
| `build_parser` | `mace_ewald.py:158` | wrapper CLI plus `--ewald-*` flags |
| `main` | `mace_ewald.py:165` | CLI entry, or the launcher when the first argument is `--train` |

Checks: `tests/test_ewald_mp.py` (L1, L2, L11, gate), `tests/test_painn_ewald.py` and `tests/test_mace_ewald.py` (L1, L2, L5, L6, L10, trainer smoke).
