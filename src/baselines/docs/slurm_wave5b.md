# slurm_wave5b

Campaign phases that queue the registry's E2 and E2k tasks (and the deferred E3 and E5 on request), the post-training protocol steps, the `--only` filter, the digest bind of queue-mode jobs, and the E2/E4 skips of `estimate` and `tuning`. A phase renders queue tasks (`--queue-dir`) or one sbatch script per task (no `--queue-dir`); nothing is submitted.

Phases, in the order to run them (each also takes `--models`, `--datasets`, `--seeds`, `--only`, `--exclude`, `--pilot`, `--hparams-dir`, `--epochs`):

| Phase | Tasks | Notes |
|---|---|---|
| `phase5_e2_export` | 16 CPU tasks, one per registry export name | needs `$S/data/longrange/...`; marker `exports/<name>/split.json` |
| `phase5_e2g` `phase5_e2c` `phase5_e2d` `phase5_e2a` `phase5_e2b` `phase5_e2e` `phase5_e2f` `phase5_e2k` | 70, 70, 70, 420, 80, 320, 1120, 480 GPU tasks | each count equals `python -m baselines.experiments.run --list` |
| `phase5_e2f_curve` | 28 CPU tasks (model x water set) | learning-curve protocol, claimable once all 40 member runs have `metrics.json` |
| `phase5_e2k_sweep` | 4 CPU tasks (one per data set) | cutoff-sweep protocol over 6 models x 4 cutoffs x 5 seeds |
| `phase5_e3`, `phase5_e5` | 480 and 0 | refused without `--allow-deferred`; priority below every E1 task |

A train task is one script: export check, trainer, `run_eval` (`metrics.json`), then, for E2a (`binding_curve`), E2b (`sn2_generalization`) and E2g (`dipeptide`), the protocol step that writes `protocol_<name>.json` into the run directory; that file is the task's done-marker. E2c, E2d, E2e, E2f and E2k runs finish on `metrics.json`. E2f and E2k results need the two group phases afterwards.

Queue priority (lower first): exports 0, tuning 10-19, E2 `16 + seed`, groups 40, classical 50, E4 `60 + seed`, E1 `100*family + seed`, deferred 1000. Task ids are the registry's `task_id`. `Task.requires_all` lists files that must all exist before a task is claimed.

Interface assumed with `wave5b-b` (read from its branch, commit c941395):

| Call | Used for |
|---|---|
| `python -m baselines.export.longrange_cli <name> --data-root DIR --out DIR` | `phase5_e2_export`; no cap flags exist, so E2 exports are uncapped |
| `python -m baselines.experiments.protocols.cli <protocol> --run-dir RUN --data-dir EXPORT --model M --seed S --dataset-id NAME --out RUN/protocol_<protocol>.json` | E2a, E2b, E2g, appended to the train task |
| `python -m baselines.experiments.protocols.cli learning_curve --run-dir RUN... --dataset-id NAME --out FILE` | `phase5_e2f_curve` |
| `python -m baselines.experiments.protocols.cli cutoff_sweep --run-dir RUN... --dataset-id NAME --out FILE` | `phase5_e2k_sweep`; run directories end in `_cutoff<value>_s<seed>` |

`--model` carries the registry name; the CLI must map `schnet_nocharge` and `painn_nocharge` to their backbone when it builds the calculator (it passes the name to `run_eval.build_calculator`, which refuses them).

Image digest: a queue task binds `<image>.sif.sha256` to `/opt/image_digest.txt` when the file exists at run time. Without it the script prints a warning and binds an empty file, so `provenance.image_digest` is empty instead of the image's baked placeholder. The sbatch template does the same.

`--only` takes model names, dataset ids and experiment ids (`E1`, `E2c`, `E4`); alternatives within a kind, AND across kinds; smoke tests are kept. `check_outputs` and `run_local` use the same filter. `phase0_smoke` covers six images including `mlip-lode` and `mlip-lorem` (`--base-images-only` drops them); in queue mode the smoke tests are rendered as sbatch scripts with `submit_phase0_smoke.sh`. `estimate` accepts the families `e2a` ... `e2k` and `e4` (runs = data sets x sweep points x seeds, only the models of that experiment) and lists every missing timing; `tuning` prints what it skips.

| Function | Location | Implements |
|---|---|---|
| `is_e2_phase` | `slurm/e2_phases.py:29` | phase belongs to the E2 family |
| `dataset_keys` | `slurm/e2_phases.py:40` | E2/E3 data set keys accepted by `--datasets` |
| `expand` | `slurm/e2_phases.py:122` | Jobs of an E2 phase from `registry.expand`, with the model, data set, seed, exclude and `--only` filters |
| `resources_for` | `slurm/e2_phases.py:135` | resource class of a train job (model-specific) |
| `priority` | `slurm/e2_phases.py:139` | queue priority of an E2 job |
| `protocol_file` | `slurm/e2_phases.py:147` | path of the job's `protocol_<name>.json` |
| `member_dirs` | `slurm/e2_phases.py:151` | run directories a group job waits for |
| `job_commands` | `slurm/e2_phases.py:172` | export, train + protocol, or group command list |
| `queue_task` | `slurm/e2_phases.py:182` | `taskqueue.Task` through `ExperimentTask.to_queue_task` (group and export tasks directly) |
| `protocol_problems` | `slurm/e2_phases.py:197` | missing or invalid protocol file of a run |
| `classify` | `slurm/only_filter.py:12` | `--only` tokens into experiment ids, models, data set ids |
| `keep` | `slurm/only_filter.py:21` | one record against the filter |
| `job_experiments` | `slurm/only_filter.py:30` | experiment ids a Job belongs to |
| `apply_only` | `slurm/only_filter.py:36` | filtered job list, smoke tests kept |
| `experiment_families` | `slurm/estimate.py:26` | estimate families of E2 and E4: runs per model and seed, models |
| `skip_messages` | `slurm/tuning.py:55` | what a tuning request skips and why |
| `expand_phase` | `slurm/campaign.py:155` | all phases, with `only`, `allow_deferred`, `all_images` (default on) |

Every container call, in the sbatch template and in `run_local` scripts, uses `--no-home --cleanenv`, so host `~/.local` packages cannot leak in; `OMP_NUM_THREADS`, `CUDA_VISIBLE_DEVICES` and (sbatch only) the Slurm job variables are forwarded explicitly.
