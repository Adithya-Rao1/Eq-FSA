# slurm_addons

Campaign support for the add-on models (LES, RSA, Ewald-MP on MACE and PaiNN) and the E4 solvation heads: model specs, resource classes, tuning grids, placeholder cost estimates and output checks.
- Add-ons run in the existing train phases when named in `--models`; the E4 heads form the opt-in phase `phase4_e4_heads`; export caps come from `config/caps.yaml`.
- `schnet_nocharge` and `painn_nocharge` are the base models run with `--charge none`.
- Add-on evaluation is `evaluation/run_eval.py` (`slurm/addon_eval.py` only re-exports its CLI); E4 heads queue at `E4_PRIORITY`, between the classical runs and every E1 training job.

The standalone baselines 4G-HDNNP, LODE and LOREM (`slurm/standalone.py`; images `mlip-mpnn` for 4G-HDNNP, `mlip-lode`, `mlip-lorem`) follow the add-on rule: they run in the train phases when named in `--models`, finish with `model.pt` or `lode.pt` plus `TRAIN_DONE`, and have their own grids (`slurm/standalone_grids.py`). Resource classes, walltimes and cost estimates of these three are placeholders until a timed run.

| Function | Location | Implements |
|---|---|---|
| `load_caps` | `config/caps.py:28` | per-family (train, val, test) export caps from `config/caps.yaml` |
| `all_specs` | `slurm/launch.py:65` | base, add-on, standalone and solvation model specs |
| `is_addon` | `slurm/addons.py:35` | name is one of the six add-on models |
| `is_solvation` | `slurm/addons.py:44` | name is one of the six `solvation_<backbone>` heads |
| `resources_for` | `slurm/addons.py:48` | light resource class for heads, the GPU class otherwise |
| `head_module` | `slurm/addons.py:52` | trainer module of a solvation head |
| `solvation_commands` | `slurm/addons.py:57` | head command line, skipped when `metrics.json` exists |
| `expand_e4` | `slurm/addons.py:65` | E4 jobs: heads x (FreeSolv random and scaffold; Solv@TUM and combined random, solute, solvent) x seeds |
| `main` | `slurm/solvation_run.py:8` | runs a head CLI module (the head writes its own provenance) |
| `backbone` | `slurm/addons.py:39` | base model of a `_nocharge` row (run with `--charge none`), else the name itself |
| `build_calculator` | `evaluation/run_eval.py:22` | calculator of a finished run, add-on models through their glue module's `load_calculator` |
| `provenance` | `evaluation/run_eval.py:101` | provenance block from a data checksum and a config, shared by `run_eval` and the E4 heads |
| `dataset_checksum` | `trainers/solvation_head.py:265` | sha256 of SMILES, targets and split indices of an E4 run |
| `task_priority` | `slurm/campaign.py:72` | queue priority, E4 heads at `E4_PRIORITY + seed` |
| `points` | `slurm/addon_grids.py:19` | one-at-a-time add-on grid points (LES sigma and dl, RSA k cutoff and hidden, Ewald n_rbf, k cutoff, n_shells; batch size in the full scope) |
| `final_files` | `slurm/output_rules.py:15` | final model files of a finished add-on or head run |
| `provenance_problems` | `slurm/output_rules.py:28` | missing keys of the provenance block |
| `extra_problems` | `slurm/output_rules.py:39` | add-on and head rules applied by `check_outputs.check_job` |
| `placeholder_timings` | `slurm/estimate.py:40` | add-on minutes per epoch = measured base minutes x guessed cost factor |
| `is_standalone` | `slurm/standalone.py:24` | name is one of hdnnp4g, lode, lorem |
| `resources_for` | `slurm/standalone.py:28` | placeholder resource class of a standalone model, the given default otherwise |
| `walltime` | `slurm/standalone.py:33` | placeholder walltime of a standalone model (None elsewhere) |
| `points` | `slurm/standalone_grids.py:16` | one-at-a-time grid points of the standalone wrappers (4G-HDNNP r-cut and hidden; LODE smearing, n-radial-lr, r-cut; LOREM cutoff and num-features; batch size in the full scope) |
