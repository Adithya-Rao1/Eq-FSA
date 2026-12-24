# Library notes

Behavior of the third-party libraries that the trainer wrappers and classical baselines depend on, kept here instead of in code comments.

## fairchem-core 1.2.0 (`trainers/fairchem_wrapper.py`, `trainers/fc_launch.py`)

- Non-periodic graphs run through `radius_graph` in a vacuum cell padded by `pad = cutoff`, so periodic images never interact; the evaluation calculator pads the same way.
- Per-element reference energies and normalizers are fitted by the trainer from the training set; `avg_num_nodes` and `avg_degree` are measured from the training frames, not the OC20 defaults.
- `override_values` must be a dict: `fit_normalizers` evaluates `target in override_values` and fails on its `None` default.
- The library writes test predictions in float16 (overflow beyond 65504 eV, about 8 eV resolution near 1e4 eV), so evaluation uses the calculator instead.
- The checkpoint stores the legacy trainer name `s2ef`, which this release rejects; the wrapper passes the trainer explicitly.
- `task.py` calls `load_checkpoint` without `inference_only`, so resume fails its `is False` test and never restores step, epoch, optimizer or scheduler; `fc_launch.py` patches this.
- The library casts the target energy to float32 before normalizing (1 meV grid at 1e4 eV), so the wrapper subtracts per-element reference energies fitted in float64 before writing the databases, and the calculator adds them back in float64.
- A one-frame validation split crashes `create_dataset` unless `no_shuffle` is set on the validation and test splits.
- `fit_linear_references` solves with `np.linalg.lstsq` (minimum norm) on the nonzero columns, so rank-deficient compositions are deterministic and absent elements get 0.

## metatrain 2026.5 LOREM (`trainers/lorem_wrapper.py`)

- The model takes species, positions, cell and pbc only (no total-charge input); periodic systems use Ewald with a neutralizing background, non-periodic ones a direct 1/r sum over all pairs.
- `mtt train` writes `<cwd>/outputs/<date>/<time>/model_<epoch>.ckpt` every `checkpoint_interval` epochs with optimizer, scheduler and epoch; `--restart <ckpt>` restores them.
- The exported TorchScript model is `<cwd>/model.pt`; the final evaluation of `mtt train` is off and the shared evaluator scores the model.
- Registering the sphericart ops twice aborts the process, so the exported copy is not loaded a second time.
- The composition baseline solves `XTX + 1e-14 trace(XTX) I` in float64, which on a rank-deficient train split (one composition, or two compositions over four elements) leaves the null-space part to rounding; the wrapper then passes the minimum-norm references as `atomic_baseline`.

## mace-torch 0.3.9 (`trainers/mace_wrapper.py`, `trainers/mace_rsa.py`)

- Frames without `REF_forces` get `forces_weight` 0, so energy-only QM9 needs no flag.
- `--restart_latest` is a no-op without a checkpoint, so it is always passed and a requeued job resumes by itself.
- The final model is `<model_dir>/<name>.model`; checkpoints go to `<work_dir>/checkpoints`.
- `--E0s average` fits per-element reference energies with `np.linalg.lstsq` (gelsd, minimum norm), the atomization-style referencing that totals near 1e4 eV need; it is the default here, is deterministic on rank-deficient compositions, and gives an element absent from training exactly 0.
- A batch size above the number of train frames leaves the train loader empty (`torch.cat` of an empty list); every wrapper (`trainers/batch_clamp.py`) caps it at the train frame count and write the requested and effective values to `<run_dir>/batch_size.json`, which `metrics.json` copies into its provenance config.
- Batches carry no pbc and no total charge: `get_neighborhood` overwrites each non-periodic lattice vector with `(max|r| + 1) * 5 * r_max * e_i`, so the RSA add-on recovers pbc by matching that value, and the charge input is zero.

## nequip 0.6.1 and allegro 0.3.0 (`trainers/nequip_wrapper.py`)

- The default builders include `StressForceOutput`, which needs a cell and virial; the data are non-periodic, so `ForceOutput` is used.
- The default shift is the per-atom mean energy, which is poor when composition varies, so a regression shift is used.
- `dataset_per_species_total_energy_mean` is a ridge fit (alpha 1e-3, Cholesky), deterministic and defined for rank-deficient compositions, but it fails on a species with no atom in the train split; the wrapper then passes the minimum-norm references as an explicit list.

## Seeding (`provenance/seeding.py`)

- The numpy RNG state is stored as builtin types because `torch.load(weights_only=True)` (default since torch 2.6) refuses ndarrays.

## Classical baselines (`classical/forcefield.py`)

- AM1-BCC is defined per molecule, so the graph is split into covalent fragments, each is charged on its own conformer, and one OpenMM system is built from all of them; non-covalent partners interact through the nonbonded terms.
- Bonds are flexible and center-of-mass removal is off, so forces are the plain energy gradient; the Reference platform is used because the CPU platform adds about 1e-4 relative noise.

## Dataset sources

- QM9: Ramakrishnan et al., Sci. Data 1, 140022 (2014); split of Gilmer et al., ICML 2017.
- ANI-1x: Smith et al., J. Chem. Phys. 148, 241733 (2018); ANI-1ccx: Sci. Data 7, 134 (2020).
- rMD17: Christensen and von Lilienfeld, Mach. Learn.: Sci. Technol. 1, 045018 (2020); MD22: Chmiela et al., Sci. Adv. 9, eadf0873 (2023).
- Run provenance follows the reporting practices of arXiv:2401.02284.
