# les

Latent Ewald summation add-on (arXiv:2408.15165 Eq. 4): an MLP maps each atom's invariant features to a latent charge, and the Gaussian-smeared Ewald energy of those charges is added to the short-range energy, with glue for MACE and PaiNN.
- No charge labels, no neutrality constraint (k = 0 dropped), `total_charge` ignored; graphs with any pbc axis use the 3D Ewald sum, others a direct sum.
- The gate is `LatentEwald.enabled`; when false the add-on returns exact zeros and the glue runs the unmodified base forward.

| Function | Location | Implements |
|---|---|---|
| `ChargeMLP.forward` | `les.py:41` | q_i = s (MLP(B_i) + W B_i), Eq. 2 |
| `periodic_energy` | `les.py:66` | Eq. 4: k_e (2 pi / V) sum_k exp(-sigma^2 k^2 / 2) / k^2 abs(S(k))^2, 0 < abs(k) < 2 pi / dl, optional Gaussian self term |
| `isolated_energy` | `les.py:75` | k_e / 2 sum_{i != j} q_i q_j erf(r / (sqrt(2) sigma)) / r, same self-term convention |
| `LatentEwald.latent_charges` | `les.py:97` | latent charges from node features |
| `LatentEwald.forward` | `les.py:100` | add-on interface: (node_feats, positions, graph_index, cell columns, pbc, total_charge) to energy (B,) |
| `attach_pbc` | `mace_les.py:29` | adds a (1,3) `pbc` field to every MACE `AtomicData` (0.3.9 batches carry none) |
| `scalar_columns` | `mace_les.py:47` | columns of the concatenated MACE node features that are 0e |
| `ScaleShiftMACELES.forward` | `mace_les.py:65` | MACE forward plus E_lr before forces, virials and stress; cell strained for the stress |
| `install` | `mace_les.py:99` | makes MACE's builder return `ScaleShiftMACELES` |
| `final_model_path` | `mace_les.py:106` | `<run_dir>/mace_les.model` |
| `build_command` | `mace_les.py:110` | native MACE trainer command through the LES entry point |
| `run` | `mace_les.py:118` | launch, skip when the final model exists |
| `load_calculator` | `mace_les.py:131` | MACE ASE calculator |
| `les_config_from_args` | `mace_les.py:135` | CLI flags to `LesConfig` |
| `build_parser` | `mace_les.py:140` | MACE wrapper flags plus `--les-*` |
| `train_entry` | `mace_les.py:153` | patches the builder, then runs `mace.cli.run_train` |
| `main` | `mace_les.py:165` | CLI |
| `LesOutput.forward` | `painn_les.py:29` | adds E_lr to `energy` after Atomwise, before Forces |
| `build_les_nnp` | `painn_les.py:48` | SchNetPack model target; `les_mode` none returns the plain model |
| `run` | `painn_les.py:65` | SchNetPack wrapper run with the LES model target |
| `load_calculator` | `painn_les.py:73` | SchNetPack ASE calculator |
| `build_parser` | `painn_les.py:77` | SchNetPack wrapper flags plus `--les-*` |
| `main` | `painn_les.py:102` | CLI |

Checks: `tests/test_les.py`, `tests/test_mace_les.py`, `tests/test_painn_les.py` (L1, L2, L5, L6, L10, L11, reference-package cross-check).
