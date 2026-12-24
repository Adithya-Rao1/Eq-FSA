# lorem

Native wrapper around metatrain's `experimental.lorem` (LOREM, arXiv:2507.19382v2, Rumiantsev, Langer, Sodjargal, Ceriotti, Loche, "Learning Long-Range Representations with Equivariant Messages"): it writes the metatrain options from an exported split, runs `mtt train`, resumes from the newest checkpoint and gives the shared evaluator an ASE calculator. The paper's own code is a JAX/e3x model (Zenodo 10.5281/zenodo.17789350); the torch port used here is metatrain commit 7833be2 (main, 2026-12), released as metatrain 2026.5. Licenses: metatrain, torch-pme, metatomic-torch, metatomic-ase and metatensor-torch are BSD-3-Clause.

- The model reads species, positions, cell and pbc only: there is no total-charge input (the `total_charge` tag is ignored, like MACE 0.3.9).
- Fully periodic frames use Ewald with a neutralizing background, non-periodic frames a direct 1/r sum over all pairs (no cutoff); partial pbc is rejected.
- The long-range channel is always on: scalar plus l <= `max_degree_lr` charges from node features, Coulomb potentials, mixed back into the node features. Short-range cutoff 5 A, Ewald smearing cutoff/4, k-space wavelength cutoff/8.
- Defaults follow the paper (5 A, 128 scalar and 8 spherical features, max_degree 6, max_degree_lr 2, 32 radial functions, no extra message passing, float32, MSE with energy and forces weights 0.5); learning rate 1e-3, batch 8 and cosine schedule are metatrain's.

Resume: metatrain checkpoints (optimizer, scheduler, epoch) every `checkpoint_interval` epochs (wrapper default 1); a rerun passes `--restart` with the newest readable `model_<epoch>.ckpt`, verified by killing a run (SIGKILL) and comparing the learning rate per epoch with an uninterrupted run. The final marker is `TRAIN_DONE`; the model is `<run_dir>/model.pt`. Run the evaluator with the repo venv that has metatrain: `load_calculator` imports the installed sphericart ops first, because also loading the copy in `<run_dir>/extensions` registers them twice and aborts the process.

Pins used on the Lambda box (venv `~/eqfsa/venvs/mlip-lorem`, Python 3.12.16, CUDA 13 wheels): metatrain==2026.5 (extra `lorem`), torch==2.14.1, torch-pme==0.6.0, metatensor-torch==0.10.9, metatensor-core==0.2.7, metatensor-learn==0.6.3, metatensor-operations==0.5.1, metatomic-torch==0.1.21, metatomic-ase==0.1.5, vesin==0.6.3, ase==3.30.0, numpy==2.5.5, omegaconf==2.4.0, pytest==9.2.0, pyyaml.

| Function | Location | Implements |
|---|---|---|
| `final_model_path` | lorem_wrapper.py:29 | `<run_dir>/model.pt` |
| `newest_checkpoint` | lorem_wrapper.py:33 | newest readable `model_<epoch>.ckpt`, truncated ones set aside |
| `build_options` | lorem_wrapper.py:47 | metatrain options dict: model and trainer hypers, MSE loss on energy and force gradient, datasets |
| `write_options` | lorem_wrapper.py:81 | `<run_dir>/options.yaml` |
| `build_command` | lorem_wrapper.py:89 | metatrain `train` command line: options file, output `model.pt`, optional restart checkpoint |
| `package_versions` | lorem_wrapper.py:94 | versions recorded in `wrapper.json` |
| `split_has_forces` | lorem_wrapper.py:106 | forces present in train and val of split.json |
| `run` | lorem_wrapper.py:112 | launch with auto restart, skip when `TRAIN_DONE` exists |
| `load_calculator` | lorem_wrapper.py:137 | metatomic-ase calculator on `model.pt` |
| `build_parser` | lorem_wrapper.py:149 | CLI flags |
| `main` | lorem_wrapper.py:174 | CLI entry |
| `pair_energy_forces` | lorem_fixture.py:18 | E = sum_{i<j} s Z_i Z_j exp(-r_ij), F = -dE/dx |
| `make_frames` | lorem_fixture.py:27 | tiny mixed molecule and periodic frames |
| `write_tiny_export` | lorem_fixture.py:41 | tiny export with split.json |
| `logged_epochs` | lorem_fixture.py:47 | (epoch, learning rate, loss) from metatrain train logs |
