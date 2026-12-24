# Runbook: full baseline benchmark on the Slurm cluster (task queue, 5 seeds)

This continues `RUNBOOK.md`. Do steps 1-4 of that file first (repo staged, four images built, rMD17 data, unit tests); the two-node pilot already passed.
Run every command from `$HOME/scratch/Eq-FSA/src` unless a step says otherwise, and copy the commands exactly. When a step says **REPORT**, paste the output back to Adithya.
Run every command from `$HOME/scratch/Eq-FSA/src` unless a step says otherwise. Copy the commands exactly. When a step says **REPORT**, paste the output back to Adithya.

Why a queue: the cluster lets one user hold only 4 submitted jobs on `gpu_v100s` and 8 GPUs / 48 CPUs in total, but the benchmark has about 600 runs.
So we submit 4 long "worker" jobs; each owns 2 GPUs and pulls runs from a queue folder (`$HOME/scratch/queue`), one run per GPU.
If a node dies, the run goes back in the queue after 20 minutes and resumes from its last checkpoint. Nothing is submitted unless you run a `submit_*.sh` file.
So we submit 4 long "worker" jobs. Each worker owns 2 GPUs and pulls runs from a queue folder (`$HOME/scratch/queue`), one run per GPU.
If a node dies, the run goes back in the queue after 20 minutes and resumes from its last checkpoint. Nothing is submitted unless you run a `submit_*.sh` file.

**Rule for submitting (important):** all phases share ONE queue, and a worker takes any waiting run of its kind (GPU or CPU), whatever phase it came from.
- `campaign ...` only ADDS runs to the queue. It never starts anything.
- The `submit_workers_<phase>.sh` script that `campaign` writes in `$O` starts workers. Run it ONLY when your job list shows no `eqfsa_worker_gpu_*` job (GPU) or no `eqfsa_worker_cpu_*` job (CPU). The limit is 4 jobs; a second submit while 4 are alive is refused (harmless, but pointless).
- A worker that finds the queue empty exits after 15 minutes. So add the next phase with `campaign` BEFORE the current one finishes, or start workers again afterwards.

Variables used below (paste once per terminal). Use the same `CAP` on every command below, since it names the export folders.
```bash
S=$HOME/scratch; O=$S/campaign; Q=$S/queue; GPU_PART=gpu_v100s; CPU_PART=tiny
```
```bash
CAP="--cap ani1x=100000,10000,10000 --cap md22=none,5000,20000 --cap spice=200000,5000,20000"
```
```bash
COMMON="--scratch-root $S --queue-dir $Q --out-dir $O --gpu-partition $GPU_PART --cpu-partition $CPU_PART --spice-file SPICE.hdf5 $CAP"
```
```bash
cd $S/Eq-FSA/src
```

## 0. Before you start
- Adithya: commit and push the new files (`git status` shows them as untracked), on branch `new/baselines`.
- Collaborator: update the checkout with the first block below, show the commit with the second, and **REPORT** the commit.
- Images do not need rebuilding (the code is bound from `$S/Eq-FSA` at run time).
```bash
cd $S/Eq-FSA && git pull
```
```bash
git log -1 --oneline
```

## 1. Check the cluster (5 minutes, read-only)
The worker runs outside the container and needs Python 3.9 or newer.
```bash
python3 --version
```
```bash
sacctmgr -n show qos format=Name,MaxWall,MaxJobsPU,MaxSubmitPU,MaxTRESPU%40
```
```bash
sacctmgr -n show assoc user=$USER format=Partition,QOS%40
```
```bash
sinfo -p $GPU_PART,$CPU_PART -o "%P %n %m %c %G"
```
```bash
scontrol show config | grep -i requeue
```
**REPORT** all of it. Each worker asks for 2 GPUs, 12 CPUs and 80G of memory. If a `gpu_v100s` node shows `%m` below about 85000 (MB), add `--worker-mem-per-gpu 30G` to `COMMON`. If it shows fewer than 12 CPUs per 2 GPUs, add `--worker-gpus 1 --workers 4` (only 4 GPUs get used, fine for now).

## 2. Data
Everything from `RUNBOOK.md` step 7 still applies (MD22, QM9, ANI-1x, SPICE into `$S/data/...`). Check the counts: 7 MD22 files, 133885 QM9 files, 5590846027 bytes for ANI-1x.
```bash
ls $S/data/md22/*.npz | wc -l
```
```bash
ls $S/data/qm9/*.xyz | wc -l
```
```bash
ls -l $S/data/ani1x/ani1x-release.h5
```
```bash
ls -l $S/data/spice/SPICE.hdf5
```
### 2a. OPEN ITEM: QM9 needs `uncharacterized.txt` (without it the export stops with an error, on purpose)
The standard QM9 split drops 3,054 "uncharacterized" molecules first. The list is a file on the same figshare article as the QM9 data (article 3195389); its file id is believed to be 3195404 but is NOT verified. Try the download.
```bash
python3 -c "import urllib.request as u; u.urlretrieve('https://ndownloader.figshare.com/files/3195404', '$S/data/qm9/uncharacterized.txt')"
```
```bash
head -5 $S/data/qm9/uncharacterized.txt
```
The count must print 3054.
```bash
python3 -c "
import sys; sys.path.insert(0,'.')
from baselines.datasets.qm9 import parse_uncharacterized_indices as p
print(len(p('$S/data/qm9/uncharacterized.txt')))"
```
If the download fails or the count is not 3054, find the file named `uncharacterized.txt` on the same figshare page as the QM9 `dsgdb9nsd.xyz.tar.bz2` (search "QM9 figshare 134 kilo molecules"), download it in a browser, upload it to `$S/data/qm9/`, and run the count check again. **REPORT** which file id worked.

## 3. Unit tests (CPU, a few minutes)
This is the loop of `RUNBOOK.md` step 4 with the new test files; it runs **one file at a time**.
```bash
CT=$(command -v apptainer || command -v singularity)
```
```bash
B="--bind $S:$S --bind $S/Eq-FSA:/repo:ro"
```
```bash
for spec in "mlip-mpnn:test_export test_evaluate test_run_eval test_mace_wrapper test_nequip_wrapper test_campaign test_campaign_scale test_slurm_launch test_check_outputs test_run_local test_units test_taskqueue_worker test_queue_campaign test_aggregate test_tuning test_estimate test_ckpt_guard test_qm9_exclusion" "mlip-legacy:test_schnetpack_wrapper test_dataset_qm9 test_dataset_rmd17 test_dataset_md22 test_dataset_ani1x test_dataset_units_check test_split_gaps" "mlip-transformer:test_fairchem_wrapper" "mlip-classical:test_classical test_classical_evaluate"; do img=${spec%%:*}; for f in ${spec#*:}; do printf "%-28s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/$img.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -1; done; done
```
Every line should end in `passed` (some `skipped` is fine). **REPORT** any `failed`.

## 4. Export all datasets (CPU, through the queue)
Add the export runs to the queue.
```bash
python3 -m baselines.slurm.campaign --phase phase1_export $COMMON
```
Submit 2 CPU workers on `$CPU_PART` (nothing is running yet, so this is allowed).
```bash
bash $O/submit_workers_phase1_export.sh
```
Run the status command now and then; it is done when it shows `pending=0 running=0` and `failed=0`. Time is unmeasured; QM9, ANI-1x and SPICE are the slow ones (expect up to hours).
```bash
python3 -m baselines.slurm.taskqueue --queue $Q status
```
Then check that the exports exist. Expect 20 (10 rmd17 + 7 md22 + qm9 + ani1x + spice); **REPORT** the number.
```bash
ls $S/exports | wc -l
```
```bash
cat $S/exports/spice_*/split.json | head -c 600
```
If `failed` is not 0, read the end of the log of each failed run and **REPORT** it.
```bash
tail -60 $Q/logs/<run name>.log
```
Then retry once.
```bash
python3 -m baselines.slurm.taskqueue --queue $Q retry-failed
```

## 5. OPEN ITEM: safety tests (about 1 hour; do NOT skip, a lost node would otherwise waste days)
These prove that a killed run resumes instead of restarting. Use a separate queue so nothing real is touched.
```bash
QT=$S/queue_test
```
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 --pilot --seeds 0 --epochs 40 --scratch-root $S --queue-dir $QT --out-dir $S/campaign_test --gpu-partition $GPU_PART --cpu-partition $CPU_PART $CAP
```
```bash
bash $S/campaign_test/submit_workers_phase2_train_calibration.sh
```
```bash
squeue -u $USER
```
This queues 6 tiny runs (one per model, rMD17 aspirin, 40 epochs) and starts 4 workers. Wait about 10 minutes, then look for a checkpoint of each model.
```bash
R=$S/runs/phase2_train_calibration
```
```bash
ls $R/*/spk/checkpoints/last.ckpt $R/*/checkpoints/*.pt $R/*/train/*.pth 2>/dev/null
```
Once every model has one (schnet, painn: `last.ckpt`; mace, equiformerv2: `.pt`; nequip, allegro: `.pth`), continue.
### 5a. Kill test (simulates a node crash)
Note the 4 worker job ids.
```bash
squeue -u $USER -o "%i %j"
```
Hard-kill each worker (no warning), once per worker job id.
```bash
scancel <worker job id>
```
Then give the runs back to the queue at once.
```bash
python3 -m baselines.slurm.taskqueue --queue $QT reclaim --lease-minutes 0
```
Start the workers again.
```bash
bash $S/campaign_test/submit_workers_phase2_train_calibration.sh
```
Wait 5 minutes. For each model, look at its log (`$QT/logs/<model>_...log`) and find where it starts after the restart; repeat the grep for each model (shown here for nequip).
```bash
grep -inE "resum|restart|loading checkpoint|loaded|epoch" $QT/logs/nequip_*.log | head -20
```
PASS = the first epoch after the restart is NOT epoch 0 / 1 (it continues). **REPORT per model: PASS or FAIL, plus the 20 lines you grepped.**
NequIP and Allegro are the unverified ones: if they FAIL (they start over or crash with "Training instance exists"), say so, do not try to fix it yourself.
### 5b. Walltime signal test (simulates the 10-minute warning before walltime)
Send the signal to the batch script of one worker (`-b`), like Slurm does at walltime.
```bash
scancel -s USR1 -b <one worker job id>
```
Wait 4 minutes, then check the queue and the job list.
```bash
python3 -m baselines.slurm.taskqueue --queue $QT status
```
```bash
squeue -u $USER -o "%i %j %T"
```
```bash
tail -30 $S/campaign_test/logs/eqfsa_worker_gpu_*_<job id>.out
```
PASS = its runs are `pending` again (not stuck `running`), the job ended, and the log has the lines `stop requested` and `task(s) left: scontrol requeue <id>`. If `squeue` shows the same job id again, requeue works.
If the log says `requeue failed`, that is OK, but **REPORT it**: then keep the 4 slots full with the refill command (step 9) in `tmux`.
### 5c. Clean up
Cancel your jobs, then remove only the TEST folders; look at the path before pressing Enter.
```bash
scancel -u $USER
```
```bash
rm -rf $S/queue_test $S/campaign_test
```
The test runs wrote into `$S/runs/phase2_train_calibration/*_s0`. Leave them if you will run the real rMD17 seed 0 later (they are only 40 epochs, so they would count as finished). Safer is to move them away.
```bash
mv $S/runs/phase2_train_calibration $S/runs_safety_test
```

## 6. Cost estimate and tuning (opt-in, recommended)
The hyperparameters and epoch counts are still placeholders (see `RUNBOOK.md` "Model notes"). First get timings from a short tuning round: 6 models x 5 datasets x 3 learning rates = 90 short runs (3 epochs each) on one example per dataset, seed 0.
```bash
python3 -m baselines.slurm.campaign --phase phase1b_tune --tune-scope short $COMMON
```
Submit the GPU workers; skip this if `eqfsa_worker_gpu` jobs are already in `squeue`.
```bash
bash $O/submit_workers_phase1b_tune.sh
```
When `status` shows `pending=0 running=0`, write the timings file.
```bash
python3 -m baselines.slurm.taskqueue --queue $Q status
```
```bash
python3 -c "
import json,glob
for p in sorted(glob.glob('$S/runs/phase1b_tune/*/metrics.json')):
    m=json.load(open(p)); print(p.split('/')[-2], round(m.get('train_time_s',0)/60,1),'min')" > $S/tune_times.txt
```
```bash
head -40 $S/tune_times.txt
```
**REPORT** `tune_times.txt`. Minutes per epoch = those minutes divided by 3. Adithya then fills in the epochs `EP` (per family) and runs the next two blocks; do not run them until Adithya gives `EP`. The estimate lists every model and dataset it has no timing for under NOT INCLUDED; the numbers from `tune_times.txt` fill those gaps.
```bash
python3 -m baselines.slurm.estimate --epochs qm9=EP rmd17=EP md22=EP ani1x=EP spice=EP --seeds 5 --gpus 8 --timing nequip:qm9=MIN_PER_EPOCH
```
This writes `$S/tuning/<model>_<family>.json`.
```bash
python3 -m baselines.slurm.tuning --runs-root $S/runs --out-dir $S/tuning --scope short --production-epochs EP
```
```bash
cat $S/tuning/*.json
```
Tuning is opt-in: to skip it, delete this step and use `--epochs` in step 7.

## 7. Production runs (5 seeds)
Adithya decides `EP` per family (placeholders; they are not tuned) and the cap values (open item, step 10). Pass tuned settings with two `--hparams-dir` options (later one wins) and, if you skipped tuning, `--epochs EP` instead. Order is cheapest first; do one family, check it, then the next.
```bash
H="--hparams-dir $S/Eq-FSA/src/baselines/hparams --hparams-dir $S/tuning"
```
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 $H $COMMON
```
Submit workers; skip this if `eqfsa_worker_gpu` jobs are already in `squeue` (they pick up the new runs by themselves).
```bash
bash $O/submit_workers_phase2_train_calibration.sh
```
The queue holds 6 models x 10 molecules x 5 seeds = 300 runs. Seed 0 of every model runs first, so a partial result is still complete. Watch the queue (runs, heartbeats, failures) and the 4 workers (each lives up to 5 days).
```bash
python3 -m baselines.slurm.taskqueue --queue $Q status
```
```bash
squeue -u $USER
```
When `pending=0 running=0`, check the outputs (exit 0 = all good).
```bash
python3 -m baselines.slurm.check_outputs --phase phase2_train_calibration --datasets rmd17 --scratch-root $S --spice-file SPICE.hdf5 $CAP --log-dir $O/logs $Q/logs
```
Then aggregate and look at the numbers.
```bash
python3 -m baselines.report.aggregate --runs-root $S/runs --out-dir $S/report
```
```bash
head -40 $S/report/report.md
```
**REPORT** `report.md`, then continue with the next family using the same pattern and its phase name:
- QM9 and MD22: `--phase phase2_train_calibration --datasets qm9 md22`; MD22 val/test are capped by `CAP`, and MACE can still be slow.
- ANI-1x: `--phase phase2_train_ani1x`; one run per model and seed.
- SPICE: `--phase phase2_train_spice`; uses the capped SPICE export from step 4.

If a worker's 5 days run out while runs are still waiting, it asks Slurm to requeue itself. If it does not (step 5b), run the matching `submit_workers_<phase>.sh` again when `squeue` shows fewer than 4 workers (it never duplicates runs), or use `refill` (step 9).

## 8. Classical force fields (CPU)
```bash
python3 -m baselines.slurm.campaign --phase phase3_classical --datasets rmd17 md22 --exclude md22:buckyball-catcher $COMMON
```
```bash
bash $O/submit_workers_phase3_classical.sh
```
- `--exclude md22:buckyball-catcher` skips the system on which antechamber never finishes.
- The 370-atom nanotube ends in seconds with a recorded skip; leave it.
- SPICE is NOT included: every distinct molecule needs its own AM1-BCC run (about a minute each) and there is no molecule-count cap yet (open item, step 10).

## 9. When something goes wrong
- A node died or a worker is gone from the job list: nothing to do, its runs return to `pending` after 20 minutes. To speed this up, run the block below, then re-run the `submit_workers_*.sh` script.
```bash
python3 -m baselines.slurm.taskqueue --queue $Q reclaim --lease-minutes 0
```
- Workers keep ending and nothing restarts them: open a `tmux` session named `refill` and run the block below; it checks every 10 minutes and keeps 4 jobs alive.
```bash
python3 -m baselines.slurm.refill --queue $Q --workers-dir $O/workers
```
- `failed` is not 0: read the end of the run's log (`$Q/logs/<run>.log`, last 60 lines) and **REPORT**; after the cause is fixed, run the block below.
```bash
python3 -m baselines.slurm.taskqueue --queue $Q retry-failed
```
- CUDA out of memory: add `--extra-adapter-args "--batch-size 4"` to the `campaign` command (MACE 32 and EquiformerV2 8 are the defaults that ran out on the 24 GB A10), re-run that `campaign` line, then retry the failed runs.
- `squeue` refuses a submit: the limit of 4 is reached; wait, or `scancel` an idle worker.
- A run took far too long: **REPORT** the run name and the line count of its log, and do not kill the worker.

Save for any report: the last 60 lines of the log, the output of the queue `status` command, and the output of `sinfo -s`.

## 10. Open items (what is NOT decided or NOT verified yet)
| # | Item | Who | What to do |
|---|---|---|---|
| 1 | QM9 `uncharacterized.txt` file id (3195404) unverified | collaborator | step 2a |
| 2 | NequIP / Allegro resume after a kill | collaborator | step 5a; **REPORT PASS/FAIL** |
| 3 | `scontrol requeue` and the walltime signal | collaborator | step 5b; if refused, use `refill` |
| 4 | Do per-partition limits stack (v100s + a100 + a40 at once)? | collaborator | step 1 output; Adithya decides on extra partitions |
| 5 | Epochs per family and tuned hyperparameters | Adithya | after step 6; all current epochs/loss weights are placeholders |
| 6 | MD22 / SPICE cap values (`CAP`) | Adithya | defaults: MD22 val 5,000 / test 20,000; SPICE 200,000 / 5,000 / 20,000; changing them changes the export folder names, so re-run step 4 |
| 7 | NequIP/Allegro/EquiformerV2 time per epoch unknown | collaborator | step 6 `tune_times.txt` |
| 8 | MACE energy did not learn in 1 ANI-1x epoch (loss weights 1:100) | Adithya | compare against the composition-only baseline; tuning step 6 explores the energy weight with `--tune-scope full` |
| 9 | NequIP energy-only QM9 rescale (`dataset_total_energy_std`) untested on accuracy | Adithya | look at QM9 NequIP/Allegro results first |
| 10 | Classical on SPICE: needs a cap on distinct molecules; boron molecules are skipped by design | Adithya | not scheduled |
| 11 | Libraries save only at epoch ends (MACE up to about 36 min on QM9) | nobody | a lost node costs at most one epoch |
| 12 | Eq-FSA is not in this benchmark; it joins later | Adithya | nothing now |

## 11. Known bugs to keep in mind (all fixed locally, none re-run on this cluster)
Check these first if a number looks wrong: kcal/mol constant, `torch.load` on resume, rMD17 keys, DataLoader order on resume, float32 energy rounding (about 1 meV on 1e4 eV totals).
Unverified assumptions that matter here: MD22 files are assumed kcal/mol and Angstrom (the loader checks the units stored in each file and stops on a mismatch).
