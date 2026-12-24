# smoke

`slurm/smoke_all.py` runs one tiny task per distinct code path of every registry experiment id through the real tooling: campaign render, queue worker, train, evaluate, protocol steps, `check_outputs`, and finally the `report.cli` tables and figures. Each case writes one row, and `$S/smoke/report.md` collects them.

List the command lines of every case without running anything:

```
python3 -m baselines.slurm.smoke_all --scratch-root $S --list
```

Run everything on a machine with the box layout (data under `$S/data`, the repo at `$S/Eq-FSA`, images or a stand-in for `apptainer`); a finished case is skipped on a rerun:

```
python3 -m baselines.slurm.smoke_all --scratch-root $S
```

Run only some cases (the ids start with the experiment id, then model and data set):

```
python3 -m baselines.slurm.smoke_all --scratch-root $S --only E2c E4.solvation_mace
```

Cases whose data is missing under `$S/data` (or the FreeSolv and Solv@TUM files in the checkout) are reported BLOCKED, never faked. All cases use seed 0 and 1 epoch, E1 caps of 200 to 300 training frames, and `--train-fraction 0.05` on the E2 sets without a sweep.

## Results on the test box (one A100, fake Slurm)

| Id | Cases | PASS | BLOCKED | Models covered |
|---|---|---|---|---|
| E1 | 10 | 8 | 2 (MD22, ANI-1x data absent) | schnet, painn_les, mace, nequip, allegro, equiformerv2 (rMD17), schnet (QM9), painn_ewald (SPICE) |
| E2a | 2 | 2 | 0 | schnet, painn_les |
| E2b | 1 | 1 | 0 | painn_les, schnet_nocharge |
| E2c | 2 | 2 | 0 | schnet, painn_rsa, lode, lorem, mace_les |
| E2d | 1 | 1 | 0 | painn_ewald, schnet |
| E2e | 2 | 2 | 0 | schnet, schnet_nocharge, hdnnp4g (cuda), lode, lorem, painn_rsa |
| E2f | 1 | 1 | 0 | schnet, learning-curve group |
| E2g | 1 | 1 | 0 | schnet, dipeptide protocol |
| E2k | 1 | 1 | 0 | schnet at 4 cutoffs, cutoff-sweep group |
| E3 | 1 | 1 | 0 | schnet at 4 train fractions (needs `--allow-deferred`) |
| E4 | 8 | 8 | 0 | six solvation heads on FreeSolv, schnet on Solv@TUM, painn on combined |
| E5 | 1 | 1 | 0 | no tasks in the registry |
| report | 1 | 1 | 0 | e2-tables, e4-tables, figures |

Totals: 30 PASS, 0 FAIL, 2 BLOCKED.

## Needs the real cluster

The box stand-ins hide these, so the first cluster run must confirm them: the image digest bind and the `--no-home --cleanenv` container calls (the stand-in ignores both and picks a Python environment by image name), the GPU architecture and memory (MACE with LES at its default batch size of 32 on 128-atom frames needs more than the 40 GB of the test GPU), Slurm semantics (the Slurm requeue call, the walltime signal, partitions and QoS limits), and OpenBabel for Solv@TUM, which no image ships (`datasets/solvtum_splits.py: stub_openbabel` replaces it because the loader only needs the pure-math function).
