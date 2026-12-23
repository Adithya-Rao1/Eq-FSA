# slurm_wave4

Campaign support for the add-on models (LES, RSA, Ewald-MP on MACE and PaiNN) and the E4 solvation heads: model specs, resource classes, tuning grids, placeholder cost estimates and output checks. Add-ons run in the existing train phases when named in `--models`; the E4 heads form the opt-in phase `phase4_e4_heads`; export caps come from `config/caps.yaml`.

| Function | Location | Implements |
|---|---|---|
| `load_caps` | `config/caps.py:28` | per-family (train, val, test) export caps from `config/caps.yaml` |
| `all_specs` | `slurm/launch.py:61` | base, add-on and solvation model specs |
| `is_addon` | `slurm/wave4.py:30` | name is one of the six add-on models |
| `is_solvation` | `slurm/wave4.py:34` | name is one of the six `solvation_<backbone>` heads |
| `resources_for` | `slurm/wave4.py:38` | light resource class for heads, the GPU class otherwise |
| `head_module` | `slurm/wave4.py:42` | trainer module of a solvation head |
| `solvation_commands` | `slurm/wave4.py:47` | head command line, skipped when `metrics.json` exists |
| `expand_e4` | `slurm/wave4.py:55` | E4 jobs: heads x (FreeSolv random and scaffold; Solv@TUM and combined random, solute, solvent) x seeds |
| `build_calculator` | `slurm/addon_eval.py:13` | ASE calculator of a finished add-on run |
| `build_parser` | `slurm/addon_eval.py:23` | arguments of the add-on evaluator, same as `run_eval` |
| `main` | `slurm/addon_eval.py:34` | `run_eval` for add-on models, writes `metrics.json` |
| `data_checksum` | `slurm/solvation_run.py:11` | sha256 of SMILES, targets and split indices of an E4 run |
| `add_provenance` | `slurm/solvation_run.py:19` | adds the provenance block to a head's `metrics.json` |
| `main` | `slurm/solvation_run.py:34` | runs a head CLI, then adds provenance |
| `points` | `slurm/addon_grids.py:19` | one-at-a-time add-on grid points (LES sigma and dl, RSA k cutoff and hidden, Ewald n_rbf, k cutoff, n_shells; batch size in the full scope) |
| `final_files` | `slurm/output_rules.py:15` | final model files of a finished add-on or head run |
| `provenance_problems` | `slurm/output_rules.py:26` | missing keys of the provenance block |
| `extra_problems` | `slurm/output_rules.py:37` | add-on and head rules applied by `check_outputs.check_job` |
| `placeholder_timings` | `slurm/estimate.py:21` | add-on minutes per epoch = measured base minutes x guessed cost factor |
