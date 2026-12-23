# lode

LODE standalone baseline (Grisafi and Ceriotti, JCP 151, 204105; arXiv:1909.04512): per-atom features are a short-range radial-angular power spectrum plus the l=0 coefficients of the species-resolved Gaussian-smeared Coulomb potential field, fed to an MLP head with autograd forces. Total charge is not an input, k = 0 is dropped, any graph with a pbc axis uses the 3D reciprocal sum and the others a real-space shell-average sum; only l=0 of the field is implemented (no field power spectrum).

Environment: `~/eqfsa/venvs/mlip-lode` on the box: `torch==2.5.0+cu124 featomic==0.6.7 featomic-torch==0.7.6 torch-pme==0.6.0 metatensor-core==0.2.6 metatensor-torch==0.10.8 metatomic-torch==0.1.19 vesin==0.6.2 numpy==2.2.6 scipy==1.15.3 ase==3.29.0 pytest==9.2.0`. featomic's gradients are first order only (second derivatives are silently dropped), so the featomic backend is for checks and inference; training uses the PyTorch backend.

Rows for the files under `longrange/standalone/` (model, basis, graph, long-range, spherical harmonics, short-range) are in `docs/standalone.md`.

| Function | Location | Implements |
|---|---|---|
| `checkpoint_path` | lode_wrapper.py:26 | last checkpoint file |
| `model_path` | lode_wrapper.py:30 | final model file |
| `load_split` | lode_wrapper.py:34 | exported split to frame dicts (cell, pbc, charge) |
| `make_batch` | lode_wrapper.py:44 | frames to contract batch and targets |
| `epoch_order` | lode_wrapper.py:53 | shuffle from sha256(seed:epoch) |
| `loss_terms` | lode_wrapper.py:59 | per-atom energy MSE and force MSE |
| `total_loss` | lode_wrapper.py:69 | weighted sum |
| `validation_loss` | lode_wrapper.py:73 | validation loss over a split |
| `train_epoch` | lode_wrapper.py:85 | one Adam epoch |
| `save_atomic` | lode_wrapper.py:97 | write then rename |
| `config_from_args` | lode_wrapper.py:104 | CLI flags to `LodeConfig` |
| `run` | lode_wrapper.py:112 | train with resume, final model, TRAIN_DONE, metrics.json |
| `load_model` | lode_wrapper.py:160 | model from `lode.pt` |
| `load_calculator` | lode_wrapper.py:167 | ASE calculator |
| `evaluate` | lode_wrapper.py:187 | shared `run_eval.evaluate_run` with the LODE calculator |
| `build_parser` | lode_wrapper.py:198 | CLI |
| `main` | lode_wrapper.py:224 | entry point `python -m baselines.trainers.lode_wrapper` |
