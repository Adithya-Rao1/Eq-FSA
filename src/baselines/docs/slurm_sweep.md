# slurm_sweep

Commands and functions of the literature-centered hyperparameter sweep: render the trials, render them as `phase1b_tune` tasks, then decide from the finished runs and write the hparams files that production reads. Design, budget and decisions are in `hyperparameters.md`; no sweep trial has run yet.

Print every trial of one model on one group, with its label (literature, wrapper default, one axis, combined):

```bash
python3 -m baselines.slurm.tuning --sweep-file --render --models mace --families rmd17
```

Print the GPU-hour budget (lower bound, saving against the first proposal, rows without a timing):

```bash
python3 -m baselines.slurm.tuning --sweep-file --budget
```

Add a measured timing to the budget (repeat the value only when it was measured):

```bash
python3 -m baselines.slurm.tuning --sweep-file --budget --timing mace:rmd17=4.5
```

Render the six baselines on every group as queue tasks (no job is submitted); add `--models` and `--datasets` to narrow, `--tune-epochs` to shorten:

```bash
python3 -m baselines.slurm.campaign --phase phase1b_tune --sweep-file --scratch-root $S --out-dir $S/campaign/tune --queue-dir $S/queue
```

Render add-ons, standalone models and E4 heads (named in `--models`):

```bash
python3 -m baselines.slurm.campaign --phase phase1b_tune --sweep-file --scratch-root $S --out-dir $S/campaign/tune --queue-dir $S/queue --models mace_les painn_les lode lorem hdnnp4g solvation_mace
```

Without `--queue-dir` the same call writes one sbatch script per trial. Without `--sweep-file` the phase renders the old `--tune-scope` grid.

After the trials finished, decide and write the files (CPU only, reads `$S/runs/phase1b_tune/*/metrics.json`):

```bash
python3 -m baselines.slurm.tuning --sweep-file --runs-root $S/runs --out-dir $S/tuning --production-epochs EP
```

The same, but write nothing for a (model, group) with unfinished trials:

```bash
python3 -m baselines.slurm.tuning --sweep-file --runs-root $S/runs --out-dir $S/tuning --production-epochs EP --require-complete
```

Production then reads the files with the same CLI as before, adding the directory (later directories override earlier ones key by key):

```bash
python3 -m baselines.slurm.campaign --phase phase5_e2c --scratch-root $S --out-dir $S/campaign/e2c --queue-dir $S/queue --hparams-dir $S/tuning
```

`$S/tuning/sweep_report.md` and `sweep_report.json` list, per (model, group), the literature-default metric, the wrapper-default metric, the best trial with its flags, the relative improvement, the threshold and the decision.

| Function | Location | Implements |
|---|---|---|
| `wanted_models` | `slurm/sweep_jobs.py:13` | models of a tuning request: six baselines by default, others when named |
| `expand` | `slurm/sweep_jobs.py:42` | one Job per trial; E1 as the old tuning phase, E2 with the registry task's flags and export name, E4 with `--max-steps` |
| `split_run_name` | `slurm/sweep_select.py:18` | model, group, tag and seed of a tuning run directory |
| `collect` | `slurm/sweep_select.py:29` | validation metric of every finished seed-0 trial |
| `decide` | `slurm/sweep_select.py:48` | audit row and decision of one (model, group) |
| `table` | `slurm/sweep_select.py:73` | markdown comparison table |
| `select` | `slurm/sweep_select.py:85` | hparams files for every instance, aliases and inheriting add-ons, plus the report |
| `main` | `slurm/tuning.py:110` | CLI: `--render`, `--budget`, selection |
| `expand_phase` | `slurm/campaign.py:155` | `sweep` argument renders `phase1b_tune` from the sweep file |
