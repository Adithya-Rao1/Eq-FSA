# Runbook: long-range and solvation benchmark on the Slurm cluster (from an empty scratch to 5-seed production)

This continues `RUNBOOK_FULL.md` (task queue, workers, safety tests) and adds the long-range baselines, the E2 data sets, the E4 solvation heads and the reproduction gates G1-G7. Follow the sections in order; each section ends only when its check prints what is written under **Expected**.
Run every command from `$HOME/scratch/Eq-FSA/src` (after section 1) unless a step says otherwise. Copy the commands exactly. When a step says **REPORT**, paste the output back to Adithya. A step that says **STOP** means do not continue until Adithya answers.

How to read the status of this document: every command was tried on a single Ubuntu box with a fake Slurm (`sbatch`, `squeue`, `scancel` stand-ins, no `scontrol`, no `sacctmgr`, no real `apptainer`) before it was written down. The table in section 14 says per command what was tried and what could not be; anything marked `no` or `partially` is the first place to look if it fails on the cluster. Section 15 lists the gaps (closed and open) and section 12 the open items.

Rules that hold for the whole document:
- Everything we keep goes under `$HOME/scratch` (images, data, exports, runs, logs, results). Nothing is written to `/tmp`, `~` or the repo's `containers/` folder.
- Nothing is submitted by `campaign`: it only adds runs to the queue and writes `submit_workers_*.sh`. Run a `submit_workers_*.sh` file only when your `squeue` listing shows no `eqfsa_worker_*` job of that kind (limit: 4 submitted jobs).
- A gate that FAILS or is refused for an integrity reason (section 7) points at a bug in our code or a broken record: report it and find the cause. It never removes a model or data set, and no job reads a gate result. A gate that DEVIATES from its reference never removes a model or data set: read the possible reasons, decide, record the decision.
- Never print or paste passwords, tokens or keys into a report. Never loosen a test tolerance to make a test pass; report the failure.

Variables used below (paste once per terminal):
```bash
S=$HOME/scratch; O=$S/campaign; Q=$S/queue; GPU_PART=gpu_v100s; CPU_PART=tiny
```
```bash
COMMON="--scratch-root $S --queue-dir $Q --out-dir $O --gpu-partition $GPU_PART --cpu-partition $CPU_PART --spice-file SPICE.hdf5"
```
```bash
H="--hparams-dir $S/tuning"
```
Use `H` only after section 8 has written `$S/tuning` (an empty or missing folder is accepted, the repo defaults then apply).
```bash
CT=$(command -v apptainer || command -v singularity); SING="$CT exec --nv --bind $S:$S --bind $S/Eq-FSA:/repo:ro --env PYTHONPATH=/repo/src"
```
The export caps (ANI-1x 100,000/10,000/10,000; MD22 val 5,000 and test 20,000; SPICE 200,000/5,000/20,000) are read from `src/baselines/config/caps.yaml` by every command; do not pass `--cap` (it would change the export folder names). The caps are provisional.

## 0. Prerequisites and checks (cluster, read-only, 5 minutes)
Nothing here changes anything. The partitions are the ones named in `RUNBOOK.md`: `gpu_v100s` for GPU jobs and `tiny` for CPU jobs (5-day limit each).
```bash
python3 --version
```
Expected: `Python 3.9` or newer (the worker runs outside the container).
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
```bash
df -h $HOME/scratch
```
```bash
quota -s 2>&1 | head -5
```
```bash
$(command -v apptainer || command -v singularity) --version
```
```bash
git --version
```
```bash
command -v wget unzip tmux
```
Expected: each tool prints a version or a path. `wget`, `unzip` and `tmux` are needed in sections 3 and 11. **REPORT** all of it.
Each worker asks for 2 GPUs, 12 CPUs and 80G of memory. If a `gpu_v100s` node shows `%m` below about 85000 (MB), add `--worker-mem-per-gpu 30G` to `COMMON`. If it shows fewer than 12 CPUs per 2 GPUs, add `--worker-gpus 1 --workers 4`.

Space: the free space in `df -h $HOME/scratch` must cover what is measured below plus the unmeasured items. Measured: SPICE 37.5 GB, ANI-1x 5.6 GB, rMD17 tarball 1.1 GB, QM9 tarball 86 MB (133,885 small files once extracted), SN2 119 MB, the other E2 files under 0.3 GB in total. NOT measured: the six images, the MD22 files (DHA alone is 126 MB), the E1 exports (ANI-1x, SPICE and MD22 capped) and the training outputs. **STOP** and tell Adithya if free space is below 500 GB.

## 1. Get the repo and verify the commit
Adithya sends either a git bundle (`eqfsa.bundle`, made from the branch `new/longrange`) or the branch is on GitHub. The repo must live at `$HOME/scratch/Eq-FSA`; jobs bind it read-only at `/repo`.
```bash
git bundle list-heads $S/eqfsa.bundle
```
Expected: one line `<40 hex characters> refs/heads/new/longrange` (the verify subcommand of git bundle needs an existing repository, so it does not work on an empty scratch).
```bash
git clone $S/eqfsa.bundle $S/Eq-FSA
```
```bash
git -C $S/Eq-FSA checkout new/longrange
```
The warning `remote HEAD refers to nonexistent ref` from the clone is expected (the bundle holds a branch, not HEAD); the checkout prints `Branch 'new/longrange' set up to track remote branch`.
If the branch is on GitHub instead:
```bash
git clone https://github.com/Adithya-Rao1/Eq-FSA.git $S/Eq-FSA
```
Verify what you got:
```bash
git -C $S/Eq-FSA log -1 --format='%H %s'
```
```bash
git -C $S/Eq-FSA status --short | head
```
Expected: the commit hash Adithya gave you, and no output from `status`. **REPORT** the commit. If the hash differs or `status` lists files, **STOP**.
Images do not carry the code; they bind the repo at run time, so updating the repo later never needs a rebuild.

## 2. Build the container images (hours; unmeasured on this cluster)
Six images are built: `mlip-legacy` (SchNet, PaiNN), `mlip-mpnn` (MACE, NequIP, Allegro, the add-ons, 4G-HDNNP), `mlip-transformer` (EquiformerV2), `mlip-classical` (GAFF2, OpenFF), `mlip-lode` and `mlip-lorem`. `mlip-foundation` is dropped (its `.def` stays in the tree but is not built).
The six images are built on the Lambda box (`docs/images.md` has sizes, sha256 and the license reading) and can be handed over as `.sif` files with their `.sif.sha256` sidecars. Put them in `$S`, then check each file against its sidecar:
```bash
for f in $S/mlip-*.sif; do [ "$(sha256sum $f | cut -d' ' -f1)" = "$(cat $f.sha256)" ] && echo "OK $f" || echo "MISMATCH $f"; done
```
Expected: six `OK` lines. A `MISMATCH` means a damaged copy: copy that file again. If the files are not available, build them with the commands below (rootless builds worked on the test box, 3 to 9 minutes per image).
Run an image's checks from a directory outside `$HOME` with the flags below: Apptainer binds the current directory, so `~/.local` packages leak in otherwise. Without a home directory, set `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to a writable path for `mlip-lorem`.
```bash
cd /tmp && apptainer exec --nv --no-home --cleanenv $S/mlip-legacy.sif python3 -c "import torch; print(torch.cuda.is_available())"
```
Expected: `True`.


Check the driver first, on a GPU node (a login node usually has no GPU):
```bash
srun -p $GPU_PART --gres=gpu:1 -t 00:05:00 nvidia-smi | sed -n 3,4p
```
Expected: a header line like `NVIDIA-SMI 580.xx  Driver Version: 580.xx  CUDA Version: 13.0` (on the test box: driver 580.105.08, CUDA Version 13.0). **STOP** if `CUDA Version` is below 13.0: tell Adithya, build the other five images, and do not queue `lorem` anywhere (it would fail on the first import).

Build on a compute node, not the login node:
```bash
srun -p $CPU_PART -c 8 --mem 32G -t 12:00:00 --pty bash
```
```bash
cd $S/Eq-FSA && bash src/baselines/containers/build_and_verify.sh 2>&1 | tee $S/build.log
```
To rebuild one image later, give its name:
```bash
bash $S/Eq-FSA/src/baselines/containers/build_and_verify.sh mlip-lorem
```
The script uses `sudo` only if it is passwordless, otherwise `--fakeroot`; if neither works, build on a machine with root and copy the six `.sif` and `.sif.sha256` files into `$S`.
Expected, per image: `[build_and_verify] mlip-xxx.sif OK`. Then:
```bash
ls -l $S/mlip-*.sif | wc -l
```
Expected: `6`.
Record the digests. A queue or sbatch job binds each image's `.sif.sha256` file as its digest, so the six files must exist before any real run (open item 7):
```bash
for f in $S/mlip-*.sif.sha256; do echo "$(basename $f .sha256) $(cat $f)"; done | tee $S/image_digests.txt
```
Expected: six lines `mlip-xxx.sif <64 hex characters>`. **REPORT** the six lines.
Smoke test on the GPU nodes: `phase0_smoke` renders one script per image and covers all six (imports and CUDA passthrough). If the CUDA 13 driver check above failed, add `--base-images-only` to skip `mlip-lode` and `mlip-lorem`:
```bash
python3 -m baselines.slurm.campaign --phase phase0_smoke --scratch-root $S --out-dir $O --gpu-partition $GPU_PART
```
Expected: `rendered 6 job scripts` (4 with `--base-images-only`).
```bash
bash $O/submit_phase0_smoke.sh
```
Wait until your `squeue` listing is empty, then:
```bash
grep -h cuda_available $O/logs/*.out
```
Expected: five lines `cuda_available= True` (`mlip-classical` imports OpenMM and prints no CUDA line; with `--base-images-only` three lines). Optionally, the CUDA version of the two new images:
```bash
srun -p $GPU_PART --gres=gpu:1 -t 00:10:00 $SING $S/mlip-lorem.sif python3 -c "import torch, metatrain.experimental.lorem; print('cuda_available=', torch.cuda.is_available(), torch.version.cuda)"
```
Expected: `cuda_available= True 13.0`. Repeat with `mlip-lode.sif` and the import `featomic.torch, torchpme` (expected `True 12.4`). **REPORT** the lines.

## 3. Data (E1, E2, E4)
All downloads go under `$S/data`. Where a checksum exists the step ends with a check; **STOP** if a check does not print `OK`. Python `urllib` is used where `wget` and `curl` get HTTP 403 (figshare); GitHub and Zenodo files use `wget`.
```bash
mkdir -p $S/data/qm9 $S/data/ani1x $S/data/md22 $S/data/spice $S/data/freesolv
```

### 3.0 License and approval gates (read before downloading)
- cace-lr-fit and LES-BEC files (E2a, c, e, f, g) are CC BY-NC 4.0: academic research use only. If any use beyond academic research is planned, **STOP** and ask Adithya. The LES algorithm has a provisional patent with no restriction on academic use.
- MACE-OFF23 weights (ASL, non-commercial) are optional for `solvation_mace`; the default backbone starts fresh. Their use is approved (2026-12-23).
- Ewald message-passing: the reference code is under the Hippocratic License 3.0. We implemented from the paper and copied nothing; do not clone that repository into `$S`.
- ORCA 6, openCOSMO-RS and xtb (COSMO-RS comparison) are deferred: do not install or run ORCA until Adithya confirms a license.
- Licenses recorded as unknown in `repro/references.yaml` (MD22, rMD17, SPICE data record, fairchem): if a download page asks you to accept terms or register, **STOP** and report the wording instead of clicking through.
- Solv@TUM: the repository carries a CC BY-SA 4.0 `LICENSE` file (read on the test box) while `references.yaml` still says unknown; use it only for the E4 benchmark and report the mismatch.

### 3.1 rMD17 (10 molecules, E1)
```bash
bash $S/Eq-FSA/src/baselines/datasets/fetch_rmd17.sh
```
Expected: `[fetch_rmd17] molecules: 10 (expect 10); split files: 10 (expect 10)` and `[fetch_rmd17] OK: $S/data/rmd17`. The script tries two hosts with `wget`; the figshare URL works through `urllib` but not `wget` on the test box. If both hosts refuse (HTTP 403/404): download `rmd17.tar.bz2` (1,066,301,513 bytes, sha256 `cddeea2ec2c4b22a9de16a9a65a3eeedac5b29da9c99c20bbff0153912bf922b`) in a browser from <https://figshare.com/articles/dataset/Revised_MD17_dataset_rMD17_/12672038>, place it at `$S/data/rmd17.tar.bz2`, and run the script again. For uploads through a web file manager that truncates, split into 50 MB pieces (`split -b 50M`), check each piece with `sha256sum`, and `cat` them back together.

### 3.2 QM9 with the uncharacterized list (E1)
```bash
python3 -c "import urllib.request as u; u.urlretrieve('https://ndownloader.figshare.com/files/3195389', '$S/data/dsgdb9nsd.xyz.tar.bz2')"
```
```bash
echo "3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c  $S/data/dsgdb9nsd.xyz.tar.bz2" | sha256sum -c -
```
Expected: `OK` (file size 86,144,227 bytes).
```bash
tar -xjf $S/data/dsgdb9nsd.xyz.tar.bz2 -C $S/data/qm9 && ls $S/data/qm9/*.xyz | wc -l
```
Expected: `133885`. If it prints 0, the archive extracted into a subdirectory: move its `.xyz` files into `$S/data/qm9`.
```bash
python3 -c "import urllib.request as u; u.urlretrieve('https://ndownloader.figshare.com/files/3195404', '$S/data/qm9/uncharacterized.txt')"
```
```bash
echo "3aa5115d540b356de94791d4a74c3bf1ed91c469ecf52a4f5d7cc0506fe02e24  $S/data/qm9/uncharacterized.txt" | sha256sum -c -
```
```bash
python3 -c "from baselines.datasets.qm9 import parse_uncharacterized_indices as p; print(len(p('$S/data/qm9/uncharacterized.txt')))"
```
Expected: `OK`, then `3054` (figshare file 3195404 was verified on the test box). Without this file the QM9 export stops with an error on purpose.

### 3.3 MD22 (7 files, E1)
```bash
for m in Ac-Ala3-NHMe DHA stachyose AT-AT AT-AT-CG-CG buckyball-catcher double-walled_nanotube; do curl -L -C - -o $S/data/md22/md22_$m.npz http://www.quantum-machine.org/gdml/repo/datasets/md22_$m.npz; done
```
```bash
ls $S/data/md22/*.npz | wc -l
```
Expected: `7` (DHA is 125,691,777 bytes). No checksum is published; the loader checks the unit labels stored in each file and stops on a mismatch.

### 3.4 ANI-1x (E1)
```bash
python3 -c "import urllib.request as u; u.urlretrieve('https://ndownloader.figshare.com/files/18112775', '$S/data/ani1x/ani1x-release.h5')"
```
```bash
ls -l $S/data/ani1x/ani1x-release.h5
```
Expected: `5590846027` bytes (CC0).

### 3.5 SPICE (E1 and E2g)
Zenodo record 10975225 (DOI 10.5281/zenodo.10975225), file `SPICE-2.0.1.hdf5`, 37,479,271,148 bytes, md5 `bfba2224b6540e1390a579569b475510`. Save it as `SPICE.hdf5` (the `--spice-file SPICE.hdf5` in `COMMON` names it). Never read it over a network file system: copy it to local scratch first (reading in place is about 1 MB/s for the loader's per-group access).
```bash
wget -c -O $S/data/spice/SPICE.hdf5 https://zenodo.org/records/10975225/files/SPICE-2.0.1.hdf5
```
```bash
echo "bfba2224b6540e1390a579569b475510  $S/data/spice/SPICE.hdf5" | md5sum -c -
```
Expected: `OK` (the md5 takes several minutes). **REPORT** a mismatch: the copy on the test box is 37,485,904,252 bytes, which is not the size of `SPICE-2.0.1.hdf5`, so a different patch version is in use there.

### 3.6 E2 data (cace-lr-fit commit c009da6, LES-BEC commit aaaf016, Zenodo)
Each block below downloads one data set and checks it against `data/manifests/e2_longrange.json`. E2h (phosphorene) is dropped: do not fetch it. SN2 is fetched last.

### E2a dimers (12 files, cace-lr-fit, CC BY-NC 4.0)

Six dimer classes, 10 train and 3 test frames each.

```bash
mkdir -p $S/data/longrange/e2a_dimers
```

```bash
for f in train-id0 test-id0 train-id2 test-id2 train-id3 test-id3 train-id4 test-id4 train-id5 test-id5 train-id6 test-id6; do wget -q -O $S/data/longrange/e2a_dimers/$f.xyz "https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/$f.xyz"; done
```

```bash
cd $S/data/longrange/e2a_dimers && sha256sum -c - <<'EOF'
95bd72b694a7acbc0833e282d2d02777ef2b7b3560d9633aeddeb8fb0659bc75  train-id0.xyz
2ddb04de09d5895b4d6a6efa43c014d63ff6888542742d4664cfc65b07f52466  test-id0.xyz
1eb54402014aa9c8b0dc7c2ad39e5864dcc7c670c01680c0a602e2ccf6bf8945  train-id2.xyz
9d1536208642bcd7677d50bdacff993ac990c7e61a916f7f3667b0af6a742464  test-id2.xyz
5a1657f4617e363fb9a5501ce31a8bd3570f28651b3ab7f630ed976ed9b7f2e5  train-id3.xyz
008713373fe4733a43866bf5f653b2f2b1fb7851efd32a8dc5c2492968e4398b  test-id3.xyz
fff2db5cb7a29eb4b6128224abecd0e50f167bdf46f92219ac2cb791c91eff4b  train-id4.xyz
8a213f794e25170c9d465aa91552a338314ce36b8b6df7e5e8951ba9b9e5c902  test-id4.xyz
92da992cb35ff3184242ea4b4bed6063c77786525216cc937f0adaaa0c74cdb2  train-id5.xyz
e266c1d8ea3ff7bdff0c239759621a777243e5cdcec28448dad2c66cf7c107bc  test-id5.xyz
aadc27e9dc8a5e3c64d286d9167dec66bd5c772baf700083883d4b5a42291ae1  train-id6.xyz
387130584eece4efc471a55f87fb31014e1ae57c5e629419357f5bc7c846b079  test-id6.xyz
EOF
```

### E2c random charges (1 file, cace-lr-fit, CC BY-NC 4.0)

The cace-lr-fit file holds the 1000 generated frames (128 atoms; H and He stand for the two charge signs); there is no separate generator command, the loader reads this file.

```bash
mkdir -p $S/data/longrange/e2c_random_charge
```

```bash
wget -q -O $S/data/longrange/e2c_random_charge/random_charge.xyz "https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-random-charge/random_charge.xyz"
```

```bash
cd $S/data/longrange/e2c_random_charge && sha256sum -c - <<'EOF'
433da0c793d9e041dbe2c5aecb746c12f4e9c9c75a5169c2a96ba5adcfbbf93e  random_charge.xyz
EOF
```

### E2d liquid NaCl (1 file, Zenodo 13985980, CC BY 4.0)

VASP ML_AB file, read directly by the loader (`datasets/vasp_mlab.py`), no conversion step.

```bash
mkdir -p $S/data/longrange/e2d
```

```bash
wget -q -O $S/data/longrange/e2d/ML_AB_NaCl_liquid "https://zenodo.org/api/records/13985980/files/ML_AB_NaCl_liquid/content"
```

```bash
cd $S/data/longrange/e2d && sha256sum -c - <<'EOF'
6fcc0e40a0e75da53356152eca06712520fdc6797bb397086404fe419a251cca  ML_AB_NaCl_liquid
EOF
```

### E2e Ko et al. sets (4 downloads, cace-lr-fit, CC BY-NC 4.0)

C10H2/C10H3+, Ag3, Na8Cl8/Na9Cl8 and Au2 on MgO. The zip holds `Au-MgO-Al.xyz` (68,133,776 bytes).

```bash
mkdir -p $S/data/longrange/e2e_ko
```

```bash
for u in fit-4hdnnp-NaCl/NaCl.xyz:NaCl.xyz fit-4hdnnp-Ag-cluster/Ag-cluster.xyz:Ag-cluster.xyz fit-4hdnnp-carbon-chain/both.xyz:both.xyz fit-4hdnnp-Au2-MgO-Al/Au-MgO-Al.xyz.zip:Au-MgO-Al.xyz.zip; do wget -q -O $S/data/longrange/e2e_ko/${u#*:} "https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/${u%:*}"; done
```

```bash
unzip -n -d $S/data/longrange/e2e_ko $S/data/longrange/e2e_ko/Au-MgO-Al.xyz.zip
```

```bash
cd $S/data/longrange/e2e_ko && sha256sum -c - <<'EOF'
dbdf73f5ad891a9ca9682327fd13ecadd9540eb7e5ef578b4f5bd274298a9fe6  NaCl.xyz
02e6340863a69c6034e80adf50fc7c2b36c4db9d4f821dcb7d2cf6bdc7668202  Ag-cluster.xyz
b70103430458c735cbdc7dc95a04e88a56488cc9315cf3427c8e728c512b033d  both.xyz
0abeb077de5162915d4cd10b5487e97f641b447c656718285e7abea0d67fb00b  Au-MgO-Al.xyz.zip
a51026b8e86175c3b6017fff9de50c59dea30f2378ee09a98525a1fbd12b52df  Au-MgO-Al.xyz
EOF
```

### E2f bulk water, revPBE0-D3 (1 file, cace-lr-fit, CC BY-NC 4.0)

1593 frames of 64 molecules.

```bash
mkdir -p $S/data/longrange/e2f_water
```

```bash
wget -q -O $S/data/longrange/e2f_water/water.xyz "https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-water/water.xyz"
```

```bash
cd $S/data/longrange/e2f_water && sha256sum -c - <<'EOF'
a7a0d2ce9cb0663cc6720a44949822abeb55520c05578cf62775a553ec851282  water.xyz
EOF
```

### E2f bulk water, RPBE-D3 (1 file, LES-BEC, CC BY-NC 4.0)

654 frames; the file does not mark the 50 test frames, so our export takes a seeded 50-frame test split.

```bash
mkdir -p $S/data/longrange/e2f_water_rpbe
```

```bash
wget -q -O $S/data/longrange/e2f_water_rpbe/H2O_RPBE-D3.xyz "https://raw.githubusercontent.com/BingqingCheng/LES-BEC/aaaf016ce86953f0c5d8aa3db157d17407e6f0fe/water/training_set/H2O_RPBE-D3.xyz"
```

```bash
cd $S/data/longrange/e2f_water_rpbe && sha256sum -c - <<'EOF'
92c897cee8a13cd6c617be724f5bad0086f5cbda8a352bebfab11c9defc5126c  H2O_RPBE-D3.xyz
EOF
```

### E2g dipeptide cross-check files (3 files, cace-lr-fit, CC BY-NC 4.0)

Only a cross-check: the E2g export is built from `$S/data/spice/SPICE.hdf5`.

```bash
mkdir -p $S/data/longrange/e2g_dipeptides_crosscheck
```

```bash
for s in train val test; do wget -q -O $S/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_$s.xyz "https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-dipeptides/data/spice-dipep-dipolar_$s.xyz"; done
```

```bash
cd $S/data/longrange/e2g_dipeptides_crosscheck && sha256sum -c - <<'EOF'
17a66d7c3a26fd40ddd664b7724476f2e42a6fd1bd4c5c47b020531036696621  spice-dipep-dipolar_train.xyz
6fa1e34400e7df53ae309c0fdf28112dad4b904591633f4c54d9031f04f8e389  spice-dipep-dipolar_val.xyz
f1e378d2dba06147844c9977b2dae960cf6354c92c874fa7c05d2fb19c512dec  spice-dipep-dipolar_test.xyz
EOF
```

### E2b SN2 (1 file, Zenodo 2605341, CC BY 4.0)

119,254,567 bytes, 452,709 frames. Zenodo may answer HTTP 403 to a script; then download the file in a browser, upload it to the same path, and run the check.

```bash
mkdir -p $S/data/longrange/e2b
```

```bash
python3 -c "import urllib.request as u; u.urlretrieve('https://zenodo.org/api/records/2605341/files/sn2_reactions.npz/content', '$S/data/longrange/e2b/sn2_reactions.npz')"
```

```bash
cd $S/data/longrange/e2b && sha256sum -c - <<'EOF'
4f29288ae728c4362b7820d36059ae8505baf2efd44146009c7d96bfdddae25e  sn2_reactions.npz
EOF
```



After all blocks, check the whole manifest in one command:
```bash
python3 -c "import json,hashlib,os; m=json.load(open('$S/Eq-FSA/src/baselines/data/manifests/e2_longrange.json'))['entries']; bad=[e['path'] for e in m if not e['path'].startswith('longrange/e2h') and (not os.path.exists('$S/data/'+e['path']) or hashlib.sha256(open('$S/data/'+e['path'],'rb').read()).hexdigest()!=e['sha256'])]; print('bad:', bad)"
```
Expected: `bad: []` (the E2h entry is skipped by name; the command reads about 0.4 GB). The exporters of section 5.2 read the files from the folders used above; the random-charge file must sit in `longrange/e2c_random_charge/`.

### 3.7 E4 data: FreeSolv and Solv@TUM
```bash
mkdir -p $S/Eq-FSA/src/stage_1/FreeSolv && wget -q -O $S/Eq-FSA/src/stage_1/FreeSolv/database.txt https://raw.githubusercontent.com/MobleyLab/FreeSolv/master/database.txt
```
```bash
echo "2d13f095713bc39b85f85dd7b4e5483fbb12fc694bf253bb1d92a4c4d484f260  $S/Eq-FSA/src/stage_1/FreeSolv/database.txt" | sha256sum -c -
```
Expected: `OK` (144,897 bytes, FreeSolv v0.52, CC BY 4.0). The E4 jobs and the G6 gate read this exact path. The new folder would make the checkout dirty, and a dirty checkout makes every run's provenance `git_dirty` and every gate refuse it; hide it from git (this edits only the local checkout's exclude list):
```bash
echo 'src/stage_1/FreeSolv/' >> $S/Eq-FSA/.git/info/exclude
```
```bash
git -C $S/Eq-FSA status --short | wc -l
```
Expected: `0`.
```bash
git clone https://github.com/hille721/solvatum.git $S/Eq-FSA/src/stage_1/solvatum
```
```bash
git -C $S/Eq-FSA/src/stage_1/solvatum checkout 711f195c6de5b64a1f62da8d8e525773841bf82a
```
```bash
echo "4ed8236e81a11030ebc09a8be0110b594afe8e235d8d27a9a05040982ccfe198  $S/Eq-FSA/src/stage_1/solvatum/solvatum/data/solvatum.sdf" | sha256sum -c -
```
Expected: `OK`. `src/stage_1/solvatum` exists as an empty folder in a checkout without submodules; cloning into an empty folder works. Both paths sit inside the repo checkout; the solvatum folder is a submodule at the recorded commit, so git's status listing stays empty (run the status command above again to confirm).

### 3.8 Data not fetched on purpose
Liquid NaCl needs no converter (the loader reads the ML_AB file). Dipeptides (E2g) come from `SPICE.hdf5`; the cace-lr-fit dipeptide files in 3.6 are only a cross-check. Random charges (E2c) is the cace-lr-fit file; the classical energy function that generated it is used only by the unit test.

## 4. Unit tests (CPU, about 30 minutes in total)
Run **one file at a time** inside the image whose libraries the file needs; the whole directory at once has hung before.
```bash
cd $S/Eq-FSA/src; B="--bind $S:$S --bind $S/Eq-FSA:/repo:ro"
```
mlip-mpnn (90 files):
```bash
for f in test_addons_check_outputs test_addons_hparams test_addons_launch test_aggregate test_campaign test_campaign_scale test_caps test_charge_export test_check_outputs test_ckpt_guard test_contract test_dataset_loading test_dimers test_dissimilar_split test_docs_and_size test_e2_campaign test_env_manifest test_env_manifest_write test_eqfsa_conformance test_eqfsa_stub test_estimate test_evaluate test_ewald_mp test_experiments_registry test_experiments_run test_export test_export_cell test_freesolv_splits test_gaff_column test_gate test_gate_deviates test_gate_selftest test_hdnnp4g test_hdnnp4g_cuda test_hdnnp4g_naive test_hdnnp4g_wrapper test_ko_sets test_les test_longrange_cli test_longrange_export test_lr_kernels test_lr_kernels_naive test_mace_ewald test_mace_les test_mace_rsa test_mace_wrapper test_nequip_wrapper test_protocol_binding_curve test_protocol_cutoff_sweep test_protocol_dipeptide test_protocol_learning_curve test_protocol_schema test_protocol_sn2 test_protocols_cli test_provenance_block test_qm9_exclusion test_queue_campaign test_random_charges test_references test_report_cli test_report_e2_tables test_report_e4_tables test_report_figures test_report_reader test_repro_specs test_rsa test_run_eval test_run_eval_train_fraction test_run_local test_seeding test_slurm_launch test_sn2 test_solvation_allegro test_solvation_head test_solvation_mace test_solvation_nequip test_solvtum_splits test_spice_dipeptides test_spice_empty_groups test_splits test_standalone_docs test_standalone_launch test_standalone_registry test_standalone_wiring test_taskqueue_worker test_train_fraction test_tuning test_units test_vasp_mlab test_water; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-legacy (15 files):
```bash
for f in test_schnetpack_wrapper test_dataset_qm9 test_dataset_rmd17 test_dataset_md22 test_dataset_ani1x test_dataset_units_check test_split_gaps test_charge_embed test_painn_les test_painn_rsa test_painn_ewald test_solvation_schnet test_solvation_painn test_spk_database_cell test_train_fraction_runs; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-legacy.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-transformer (2 files):
```bash
for f in test_fairchem_wrapper test_solvation_equiformer; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-transformer.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-classical (2 files):
```bash
for f in test_classical test_classical_evaluate; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-classical.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-lode (3 files):
```bash
for f in test_lode test_lode_model test_lode_wrapper; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-lode.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-lorem (2 files):
```bash
for f in test_lorem_physics test_lorem_wrapper; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-lorem.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

Every line should end in `passed` (some `skipped` is fine). **REPORT** any `failed` with the file name; do not edit tolerances. Test files that read git provenance (`test_provenance_block`, `test_env_manifest`) need the git checkout from section 1, not a copied tree.
Last, the runbook lint (checks that every module and file named in this document exists, and that every option written next to a module exists in its parser):
```bash
$CT exec $B --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python -m pytest /repo/src/baselines/tests/test_runbook_longrange.py -q -p no:cacheprovider 2>&1 | tail -1
```

## 5. Exports (CPU)
An export is `train.xyz`, `val.xyz`, `test.xyz` and `split.json` under `$S/exports/<name>`; the native trainers read nothing else. Jobs refuse to start without the export of their data set.

### 5.1 E1 exports through the queue (rMD17, MD22, QM9, ANI-1x, SPICE)
```bash
python3 -m baselines.slurm.campaign --phase phase1_export $COMMON
```
Expected: `queue ...: {'pending': 20, ...} (0 GPU task(s), 20 CPU task(s) in this phase)` and `rendered 2 worker script(s)`.
```bash
bash $O/submit_workers_phase1_export.sh
```
```bash
python3 -m baselines.slurm.taskqueue --queue $Q status
```
Run the `status` line now and then. Done when it shows `pending=0, running=0` and `failed=0` (QM9, ANI-1x and SPICE are the slow ones; unmeasured on this cluster; 10 rMD17 exports took under 45 seconds on the test box). Then:
```bash
python3 -m baselines.slurm.check_outputs --phase phase1_export --scratch-root $S --spice-file SPICE.hdf5 --log-dir $O/logs $Q/logs
```
Expected: `[check] 20/20 jobs complete; 0 log file(s) with error text`, exit code 0 (the rMD17-only variant printed `10/10` on the test box). If `failed` is not 0, read the log of each failed run (section 11), **REPORT** it, then retry once with the `retry-failed` command of section 11.

### 5.2 E2 exports (CPU, one command per data set)
The command is `baselines.export.longrange_cli` (`docs/export_longrange_cli.md`): it takes the registry export name, reads `$S/data` and writes `$S/exports/<name>`. There are no cap flags, so the E2 exports are uncapped. The names are the registry's `DatasetSpec.name`; do not rename them. Each export takes 4 to 25 seconds on the test box (the dipeptide one about 40 seconds of scanning), so run them on a compute node with the image's Python:
```bash
srun -p $CPU_PART -c 4 --mem 16G -t 01:00:00 --pty bash
```
```bash
cd $S/Eq-FSA/src; E="$CT exec --bind $S:$S --bind $S/Eq-FSA:/repo:ro --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python3 -m baselines.export.longrange_cli"
```
(`mlip-mpnn` has torch, ASE and e3nn, which the exporters import.) The names and the input file of each:
```bash
$E --list
```
Expected: 17 lines `<name>  <-  <input files>`. A missing input file stops that export with exit code 2 and `error: missing input file for <name>: <path>`; fetch it in section 3.6 first. The data root is `$S/data` (override: `EQFSA_DATA_ROOT`); the random-charge input is read from `$S/data/longrange/e2c_random_charge/random_charge.xyz` (folder name singular, as in section 3.6; a copy elsewhere is not found). Six dimer exports, one per class:
```bash
for n in CC CA PA CP PP AA; do $E dimer_${n}_fixed_train_test; done
```
Then one call per data set:
```bash
$E sn2_dissimilar_90_10
```
```bash
$E random_charges_random_80_10_10
```
```bash
$E nacl_liquid_mlab_80_10_10
```
```bash
for n in c10 ag3 nacl aumgo; do $E ko_${n}_random_90_10; done
```
```bash
for n in water_random_80_10_10 water_rpbe_test_50; do $E $n; done
```
```bash
$E dipeptides_glu_arg_test
```
The last name, `dipeptides_crosscheck`, exports the three cace-lr-fit dipeptide files for the comparison of section 3.6; no experiment reads it:
```bash
$E dipeptides_crosscheck
```
Each call prints `<name>: {'train': n, 'val': n, 'test': n} -> <path>`. The 16 names without `dipeptides_crosscheck` are also what the queue phase `phase5_e2_export` builds (section 9.1), so do this by hand only to check the data first. Verify the folders:
```bash
for d in $S/exports/*/; do python3 -c "import json,sys; r=json.load(open(sys.argv[1]+'split.json')); print(sys.argv[1].split('/')[-2], {k: v['n'] for k, v in r['splits'].items()})" $d; done | grep -v -e rmd17 -e md22 -e qm9 -e ani1x -e spice_
```
Expected (train, val, test; measured on the test box with the real files):
- the six `dimer_<class>_fixed_train_test` folders (CC, CA, PA, CP, PP, AA): 9 / 1 / 3 each
- `dipeptides_glu_arg_test` and `dipeptides_crosscheck`: 495 / 55 / 50
- `ko_ag3_random_90_10`: 8921 / 991 / 1101; `ko_aumgo_random_90_10`: 4050 / 450 / 500; `ko_c10_random_90_10`: 8115 / 902 / 1002; `ko_nacl_random_90_10`: 4050 / 450 / 500
- `nacl_liquid_mlab_80_10_10`: 811 / 101 / 102 (train / val / test of the 1,014 configurations)
- `random_charges_random_80_10_10`: 800 / 100 / 100
- `sn2_dissimilar_90_10`: 15325 / 1703 / 1997 (the split removes 975 more training structures that are too close to the test set and leaves 432,709 unused; `split.json` records the counts)
- `water_random_80_10_10`: 1291 / 159 / 143; `water_rpbe_test_50`: 544 / 60 / 50

**REPORT** the listing. A count that differs means a different data file or a code change: **STOP**. The registry check that the export names exist is the dry run in section 9.

### 5.3 E4
The solvation heads read FreeSolv and Solv@TUM directly (section 3.7); there is no export step.

## 6. Safety tests (about 1 hour; do NOT skip, a lost node would otherwise waste days)
These prove that a killed run resumes instead of restarting, and that the walltime signal hands the runs back. Use a separate queue so nothing real is touched. Sections 5a and 5c of `RUNBOOK_FULL.md` are repeated here with the new model names; the walltime test (5b there, 6b here) ran against a simulated Slurm on the test box; real Slurm delivery is the open verification.
```bash
QT=$S/queue_test
```
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 --pilot --seeds 0 --epochs 40 --scratch-root $S --queue-dir $QT --out-dir $S/campaign_test --gpu-partition $GPU_PART --cpu-partition $CPU_PART
```
```bash
bash $S/campaign_test/submit_workers_phase2_train_calibration.sh
```
This queues 6 tiny runs (one per baseline, rMD17 aspirin, 40 epochs) and starts 4 workers. Wait about 10 minutes, then look for a checkpoint of each model:
```bash
R=$S/runs/phase2_train_calibration; ls $R/*/spk/checkpoints/last.ckpt $R/*/checkpoints/*.pt $R/*/train/*.pth 2>/dev/null
```
Expected: schnet and painn `last.ckpt`; mace and equiformerv2 `.pt`; nequip and allegro `.pth`.

### 6a. Kill test (simulates a node crash)
```bash
squeue -u $USER -o "%i %j"
```
Note the 4 worker job ids, then for each:
```bash
scancel <worker job id>
```
```bash
python3 -m baselines.slurm.taskqueue --queue $QT reclaim --lease-minutes 0
```
```bash
bash $S/campaign_test/submit_workers_phase2_train_calibration.sh
```
Wait 5 minutes. For each model look at its log and find where it starts after the restart:
```bash
grep -inE "resum|restart|loading checkpoint|loaded|epoch" $QT/logs/nequip_*.log | head -20
```
Repeat with `mace_*`, `allegro_*`, `schnet_*`, `painn_*`, `equiformerv2_*`. PASS = the first epoch (or step) after the restart is NOT 0 or 1 (it continues). **REPORT per model PASS or FAIL plus the 20 lines.** Test box result (hard kill of the worker process tree on a single GPU, 40 epochs): MACE epoch 16 to 16, NequIP 7 to 7, Allegro 15 to 16 (PASS); SchNet and PaiNN restarted from epoch 4 to 8 and EquiformerV2 resumed at step 120 with its learning-rate schedule only after the fixes in `schnetpack_wrapper.py` and `trainers/fc_launch.py` (before the fixes both failed); the fixed versions are in this repo. If a model fails here, say so and do not try to fix it.

The trainers write no checkpoint when they receive SIGTERM: a killed task resumes from its last per-epoch checkpoint, so up to one epoch of work is lost. SchNet and PaiNN also resume from EMA-averaged weights (SchNetPack behavior), so their final numbers after an interruption differ from an uninterrupted run (about 2% on force MAE, inside seed noise); NequIP reproduces the uninterrupted run to about 1e-6.

### 6b. Walltime signal test (simulates the 10-minute warning before walltime): simulated on the test box, real Slurm is the open item
On the test box a fake Slurm that delivers the pre-deadline signal, enforces the walltime and supports job requeue and job display exercised our handlers: the worker receives the signal, stops claiming, SIGTERMs its tasks, requeues itself, and the new incarnation resumes the tasks. That is not real Slurm delivery, so this step must still run on the cluster.
A worker submitted with the default 5 days only stops claiming when it gets USR1 by hand; its tasks are SIGTERMed three minutes before the 5-day deadline, so the PASS criteria below cannot be met that way. Submit one worker of the test queue with a short allocation instead (`--time` on the command line overrides the script):
```bash
ls $S/campaign_test/workers
```
```bash
sbatch --parsable --time=00:14:00 $S/campaign_test/workers/<one gpu worker script>.sbatch
```
Keep the 40-epoch pilot of section 6 running (about 10 minutes of training per run). The signal arrives at minute 4 (the worker asks for a 10-minute warning) and the tasks are SIGTERMed at minute 11. After 15 minutes:
```bash
sleep 900; python3 -m baselines.slurm.taskqueue --queue $QT status; squeue -u $USER -o "%i %j %T"
```
```bash
tail -n 40 $S/campaign_test/logs/eqfsa_worker_gpu_*_<job id>.out
```
PASS = the log has `stop requested: no new tasks; running ones are released before the deadline`, later `SIGTERM -> <task>` and `released ... (stopped at the deadline, exit -15)`, then `task(s) left: scontrol requeue <id>`; the same job id comes back with `SLURM_RESTART_COUNT` one higher; and the runs are `pending` again (not stuck `running`) and then resume from their checkpoints.
If the log says `requeue failed (exit N: <scontrol message>); use slurm.refill to resubmit`, that is acceptable but **REPORT** it with the message: then keep the 4 slots full with the `refill` loop in `tmux` (section 11).
```bash
scontrol show config | grep -i RequeueExit
```
Report that line too: it says whether Slurm lets a user requeue their own batch job.
**REPORT** the answer to each of these, which the simulation cannot settle: (1) the signal reaches the batch shell and the bash trap forwards it to the worker; (2) a job may requeue itself from inside the running job; (3) the requeued job keeps its id, `SLURM_RESTART_COUNT` goes up and `SLURM_JOB_END_TIME` (or the EndTime of the job display) is present; (4) a walltime kill takes every process of the job's cgroup; (5) a task that outlives SIGTERM is killed after the 120 s grace; (6) the queue shows no stale `running` entry after the requeue.

### 6c. New models (optional, 30 minutes; not run through the queue): resume of the add-ons and standalone models
Same as 6a with `--models mace_les painn_rsa lode lorem hdnnp4g` on the same pilot. These trainers write their own checkpoints (`checkpoint_latest.pt` for 4G-HDNNP, metatrain `model_<epoch>.ckpt` for LOREM); their resume was verified on the test box by killing a single run but never through the queue.

### 6d. Clean up
```bash
scancel -u $USER
```
```bash
rm -rf $S/queue_test $S/campaign_test
```
Look at the paths before pressing Enter. The test runs wrote into `$S/runs/phase2_train_calibration/*_s0` with 40 epochs; move them away so they do not count as production seed 0:
```bash
mv $S/runs/phase2_train_calibration $S/runs_safety_test
```

## 7. Reproduction gates G1-G7
A gate compares one of our runs with a reference from `src/baselines/repro/references.yaml` and writes a JSON report with a Markdown summary beside it (`docs/repro.md`). Gates catch bugs in our pipeline; they never remove an experiment (policy of 2026-12-23).
```bash
python3 -m baselines.repro.gate --selftest
```
Expected: one `ok` line per case and the last line `selftest: PASS (0 unexpected verdicts)`, exit code 0. Run it first; if it does not print that line, **STOP**.

Every gate is the same command shape: the gate id (`G1` to `G7`), `--run-dir DIR`, optionally `--reference-id ID` and `--out report.json`. All gate runs live under `$S/gates` (direct runs) or `$S/runs` (queue runs). The checkout of section 1 must be clean: a run whose provenance says `git_dirty` is refused (exit 3, blocking). The extra files of section 3.7 are kept out of git's view for that reason.

### How to read a gate result
| Verdict | Exit | What it means | What you do |
|---|---|---|---|
| PASS | 0 | every check is inside its tolerance | **REPORT** the line |
| DEVIATES | 4 | a value is outside the tolerance | never removes the model/data set pair. Open the `.md` beside `--out` and read `possible_reasons`, the `comparability` class and `suspiciously_better`; **REPORT** them, Adithya decides and the decision is recorded |
| FAIL | 1 | an integrity check broke (G3 evaluation against the stored evaluation, G6 GAFF recomputation, G7 regression after a refactor) | a bug in our code to find; never removes the model or data set |
| ERROR | 2 | unusable input (missing file, unit that does not convert, G4 folder without `lr/` or `sr/`) | fix the input, run again |
| REFUSED | 3 | the comparison could not be made | fix the cause and rerun; `reference unverified: comparison skipped` is only reported (`blocks_production` is false in the report; nothing reads that field) |

- `suspiciously_better` (the error is below half the reference): look for leakage between train and test, a shared frame or a convention that changes the error before anything else.
- `apples_to_oranges` (G5): a miss means the experiment runs as our own experiment applied to this domain; do not try to match the paper.
- A REFUSED for a dirty tree, missing provenance, a non-finite metric, or a model, data set or split the reference does not describe blocks until the cause is fixed. `--allow-dirty` exists for local tests only; never use it for a production run.
- `--require-image-digest` makes a missing `provenance.image_digest` a refusal (a warning otherwise); see section 9.1 for what a real digest looks like.

### Tolerances (proposals, not decisions)
Print them with:
```bash
python3 -m baselines.repro.gate --show-tolerances
```
| Gate | Default | Source | Adithya confirms |
|---|---|---|---|
| G1 | 15% of the reference, at least 1 meV | proposed | yes |
| G2 | 25% | proposed | yes |
| G3 evaluation | relative 1e-6 | plan default | no |
| G3 retrain | 25% | proposed | yes |
| G4 | none: LR force MAE below SR | plan default | no |
| G5 | 50% | proposed | yes |
| G6 GAFF | relative 1e-9 | plan default | no |
| G6 GNN | band 0.6 to 2.0 kcal/mol (RMSE) | proposed | yes |
| G7 | 5% | proposed | threshold |

To change one, write a YAML or JSON file such as `G5: {kind: rel, value: 0.8}` (keys are a reference id or a gate id) and pass it with `--tolerances FILE`; the report then marks the tolerance as set by the user. Never loosen a tolerance on your own; send Adithya the numbers.

### G1: SchNet and PaiNN on QM9 U0 (reference: SchNet 14 meV, PaiNN 5.85 meV, both verified; comparability: SchNet comparable, PaiNN partly)
Needs the QM9 export (section 5.1) and the uncharacterized list. The published recipe (epochs, learning-rate schedule, batch size) is NOT coded: the wrappers' defaults are placeholders. Adithya gives the epoch count `EP`; the rest of the recipe stays at the wrapper defaults until he says otherwise (open item 3).
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets qm9 --models schnet painn --seeds 0 --epochs EP $COMMON
```
```bash
bash $O/submit_workers_phase2_train_calibration.sh
```
When `pending=0 running=0`:
```bash
python3 -m baselines.repro.gate G1 --run-dir $S/runs/phase2_train_calibration/schnet_qm9_gilmer_110k_10k_rest_s0 --reference-id G1-schnet-qm9-u0 --out $S/gates/G1_schnet.json
```
```bash
python3 -m baselines.repro.gate G1 --run-dir $S/runs/phase2_train_calibration/painn_qm9_gilmer_110k_10k_rest_s0 --reference-id G1-painn-qm9-u0 --out $S/gates/G1_painn.json
```
Expected: exit 0 with the test energy MAE next to 14 meV (SchNet) and 5.85 meV (PaiNN); the export has 110,000 / 10,000 / 10,831 molecules (check `split.json`). A miss is exit 4: read the possible reasons (epochs and schedule below the paper's, three-split averaging, our split) before anything else.

### G2: MACE and NequIP on rMD17 aspirin (reference: MACE 2.2 meV and 6.6 meV/A, NequIP 2.3 meV and 8.2 meV/A, all verified)
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 --pilot --models mace nequip --epochs EP $COMMON
```
```bash
bash $O/submit_workers_phase2_train_calibration.sh
```
```bash
python3 -m baselines.repro.gate G2 --run-dir $S/runs/phase2_train_calibration/mace_rmd17-aspirin_rmd17_split_0_val50_s0 --reference-id G2-mace-rmd17-aspirin-energy --out $S/gates/G2_mace_energy.json
```
```bash
python3 -m baselines.repro.gate G2 --run-dir $S/runs/phase2_train_calibration/mace_rmd17-aspirin_rmd17_split_0_val50_s0 --reference-id G2-mace-rmd17-aspirin-force --out $S/gates/G2_mace_force.json
```
Expected: energy MAE near 2.2 meV and force MAE near 6.6 meV/A (950 train, 50 validation, `rmd17_split_0_val50`). Run the NequIP command as well, with `--reference-id G2-nequip-rmd17-aspirin-energy` (and `-force`): expect energy MAE near 2.3 meV and force MAE near 8.2 meV/A; **REPORT** the verdict and the measured values.

### G3: shipped cace-lr-fit checkpoints, evaluated with `repro/cace_eval.py` (needs the CACE code, not one of our images)
Reference: the shipped `best_model.pth` or `model.pth`, evaluated on the frames its own fit held out. Requires CC BY-NC code: academic use only (section 3.0); the CACE checkouts and the checkpoints are never committed or put in an image. Two evaluation paths run on the same frames: CACE's own `EvaluateTask` writes the stored file, and `CACECalculator` driven by our shared ASE evaluator writes the run file; `--mode eval` checks that the two agree to 1e-6 relative (a miss is FAIL: a bug in our evaluation). A retrained LES run against the stored file is `--mode retrain` (25%, DEVIATES on a miss).
```bash
git clone https://github.com/BingqingCheng/cace-lr-fit.git $S/cace-lr-fit
```
```bash
git -C $S/cace-lr-fit checkout c009da6edf720b9302b7eadfe2a00b6694dfd70c
```
```bash
git clone https://github.com/BingqingCheng/cace.git $S/cace
```
The fits came from two different CACE states (evidence in `docs/repro.md`, commits in `repro/references.yaml`): the dimer fits need `459e226`, the Ko-set fits (NaCl, carbon chain, Au-MgO) need `f6f6afd`; `ad93b84` evaluates both to float noise.
```bash
git -C $S/cace worktree add --detach $S/cace-459e226 459e226 && git -C $S/cace worktree add --detach $S/cace-f6f6afd f6f6afd
```
CACE runs in a plain virtual environment (`numpy<2` and `ase<=3.22.1` are its own pins; `cace.tasks` imports `lightning`):
```bash
python3 -m venv $S/venvs/mlip-cace && $S/venvs/mlip-cace/bin/pip install torch==2.5.0 "numpy<2" ase==3.22.1 matscipy "lightning==2.4.0" pyyaml
```
Expected: pip finishes without a resolver error. **REPORT** any import error of `import cace` (open item 9). The evaluator reads our exports, so export the dimers and the NaCl set first (section 5.2). One class, stored file and run file:
```bash
PYTHONPATH=$S/Eq-FSA/src $S/venvs/mlip-cace/bin/python -m baselines.repro.cace_eval --recipe dimer_CC --lr-fit-dir $S/cace-lr-fit --data-dir $S/exports/dimer_CC_fixed_train_test --cace-src $S/cace-459e226 --out $S/gates/G3/dimer_CC.stored.json --calculator-out $S/gates/G3/dimer_CC.run/metrics.json --device cpu
```
Expected: the printed `stored`, `cace_metrics` and `calculator` blocks agree (stored and calculator exactly, CACE's own metric to about 1e-7 relative, float32). Recipes are `dimer_<CC|CA|PA|CP|PP|AA>` (and `_sr` for the short-range fits), `nacl`, `carbon_chain`, `aumgo` and `aumgo_sr`. `nacl` takes about 5 s a frame on CPU, so it runs on a GPU node (the evaluator switches CUDA to deterministic algorithms, otherwise two repeats differ in the sixth digit):
```bash
PYTHONPATH=$S/Eq-FSA/src $S/venvs/mlip-cace/bin/python -m baselines.repro.cace_eval --recipe nacl --lr-fit-dir $S/cace-lr-fit --data-dir $S/exports/ko_nacl_random_90_10 --cace-src $S/cace-f6f6afd --out $S/gates/G3/nacl.stored.json --calculator-out $S/gates/G3/nacl.run/metrics.json --device cuda
```
The evaluator stops if a held-out frame is also a training frame of the shipped fit, or is missing from the export. Then the gate:
```bash
python3 -m baselines.repro.gate G3 --run-dir $S/gates/G3/dimer_CC.run --reference-metrics $S/gates/G3/dimer_CC.stored.json --mode eval --out $S/gates/G3/dimer_CC_eval.json
```
Expected: PASS, exit 0. The retrain comparison for NaCl is:
```bash
python3 -m baselines.repro.gate G3 --run-dir RUN --reference-metrics $S/gates/G3/nacl.stored.json --mode retrain --out $S/gates/G3/nacl_retrain.json
```
For the dimers the E2a runs train on the total energy (all-electron, about -5,400 to -14,000 eV) while the shipped fits learn `inter_energy`; the export carries `energyA`, `energyB` and `inter_energy` as frame tags. Score the finished run on the binding scale (predicted total minus energyA minus energyB against `inter_energy`, 3 test frames), then run the gate on that file:
```bash
PYTHONPATH=$S/Eq-FSA/src python3 -m baselines.repro.dimer_binding --model mace_les --data-dir $S/exports/dimer_CC_fixed_train_test --run-dir RUN --out RUN/binding/metrics.json --device cuda
```
```bash
python3 -m baselines.repro.gate G3 --run-dir RUN/binding --reference-metrics $S/Eq-FSA/src/baselines/repro/g3_stored/dimer_CC.stored.json --mode retrain --out $S/gates/G3/dimer_CC_retrain.json
```
Expected: exit 0 or 4 (DEVIATES), energy errors in meV/atom of the binding energy and forces in meV/A, with the possible reasons (our target is the total energy, the shipped fit used `inter_energy`; hyperparameters differ). The gate refuses a dimer retrain whose `--run-dir` is not the binding file (exit 3). The binding-scale energy errors equal the total-energy errors of the run's own `metrics.json` frame by frame. A 2-epoch test run on the box (9 training frames, batch size 5 because MACE rejects a batch larger than the training set) gave 23.8 meV/atom and 17.4 meV/A against the shipped 0.66 and 4.63: DEVIATES, as expected for 4 optimizer steps. The retraining script of the shipped NaCl fit (`fit-4hdnnp-NaCl/fit-cace-nnp.py`) expects `../cace/` and `../NaCl.xyz` next to its folder and is hard-wired to `cuda`; run it only if Adithya asks.

### G4: RSA random charges and liquid NaCl, short range (SR) against long range (LR) at equal receptive field
Qualitative (decision of 2026-12-23): PASS when the long-range model has the lower force MAE than the short-range model on both data sets. RSA's published numbers are context only (comparability: partly). The four runs are direct commands (6 A cutoff and two message-passing layers: mace-torch 0.3.9 cannot save a model with one layer, so RSA's one-layer setting cannot be matched). MACE is the short-range model and `mace_rsa` the long-range one; `EP` is Adithya's epoch count. Needs the exports of section 5.2.
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_10_10; do srun -p $GPU_PART --gres=gpu:1 -c 8 --mem 40G -t 2-00:00:00 $SING $S/mlip-mpnn.sif python3 -m baselines.trainers.mace_wrapper --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/sr --seed 0 --epochs EP --r-max 6 --num-interactions 2 --batch-size 4; done
```
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_10_10; do srun -p $GPU_PART --gres=gpu:1 -c 8 --mem 40G -t 2-00:00:00 $SING $S/mlip-mpnn.sif python3 -m baselines.trainers.mace_rsa --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/lr --seed 0 --epochs EP --r-max 6 --num-interactions 2 --batch-size 4; done
```
Evaluate (writes `metrics.json` next to each model):
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_10_10; do $SING $S/mlip-mpnn.sif python3 -m baselines.evaluation.run_eval --model mace --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/sr --out $S/gates/G4/$d/sr/metrics.json --seed 0; done
```
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_10_10; do $SING $S/mlip-mpnn.sif python3 -m baselines.slurm.addon_eval --model mace_rsa --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/lr --out $S/gates/G4/$d/lr/metrics.json --seed 0; done
```
The gate takes the folder that holds `sr/` and `lr/`:
```bash
python3 -m baselines.repro.gate G4 --run-dir $S/gates/G4/random_charges_random_80_10_10 --out $S/gates/G4_random_charges.json
```
```bash
python3 -m baselines.repro.gate G4 --run-dir $S/gates/G4/nacl_liquid_mlab_80_10_10 --out $S/gates/G4_nacl.json
```
Expected: exit 0 with `LR` below `SR` force MAE in both reports. If LR is not below SR the exit is 4 (DEVIATES): read the possible reasons; it does not remove RSA from E2. The NaCl test set has 102 frames, so its force MAE carries a sampling noise of several percent. RSA's own values (NaCl SR 175.1 and LR 141.9 meV/A) are in `references.yaml` for context only.

### G5: 4G-HDNNP on the Ko et al. sets (Table 1 entries apples to oranges; RMSE entries partly comparable; all verified)
Needs `ko_c10_random_90_10` (section 5.2); `ko_ag3`, `ko_nacl` and `ko_aumgo` use the same steps with their own export directory. The Table 1 errors are on DFT-optimized structures; the Supplementary Information RMSE entries (`G5-<set>-4g-rmse-energy` and `-force`, test RMSE over the whole data set) are the closer match to our random 90/10 split, but our split and our retraining without the paper's unpublished hyperparameters still differ. A number far from either is not a failure: the experiment runs as our own, applied to this domain. The launcher passes `--device cuda` for queue runs (job class: 1 GPU, 8 CPUs, 32 GB, two days; all placeholders). A direct run passes it itself. The walltime of the GPU run is not measured: time this one run before queueing E2e (open item 8).
```bash
srun -p $GPU_PART --gres=gpu:1 -c 8 --mem 32G -t 2-00:00:00 $SING $S/mlip-mpnn.sif python3 -m baselines.trainers.hdnnp4g_wrapper --data-dir $S/exports/ko_c10_random_90_10 --run-dir $S/gates/G5/hdnnp4g_c10_s0 --seed 0 --epochs EP --device cuda
```
```bash
$SING $S/mlip-mpnn.sif python3 -m baselines.evaluation.run_eval --model hdnnp4g --data-dir $S/exports/ko_c10_random_90_10 --run-dir $S/gates/G5/hdnnp4g_c10_s0 --out $S/gates/G5/hdnnp4g_c10_s0/metrics.json --seed 0 --device cuda
```
```bash
python3 -m baselines.repro.gate G5 --run-dir $S/gates/G5/hdnnp4g_c10_s0 --out $S/gates/G5_c10.json
```
Expected: `TRAIN_DONE` in the run directory and a `metrics.json` with test energy, force and charge errors per charge (`energy_mae_meV_by_charge` and `force_mae_meV_per_A_by_charge`, keys `+0` for C10H2 and `+1` for C10H3+); the gate checks the four Table 1 entries (energy and force, two charge states) and the two RMSE entries (`test.energy_rmse_meV_per_atom` and `test.force_rmse_meV_per_A`, 1.194 meV/atom and 78.00 meV/A) and prints exit 0 or 4. **REPORT** the measured values next to 0.463 meV/atom and 0.032 eV/A (C10H2), 0.176 meV/atom and 0.042 eV/A (C10H3+), and 1.194 meV/atom and 78.00 meV/A (RMSE). For the other sets the references are the RMSE entries only: Ag3 1.323 meV/atom and 31.69 meV/A, NaCl 0.481 and 32.78, Au-MgO 0.219 and 66.00; run the gate on that set's run directory the same way.

### G6: FreeSolv GAFF column recomputed, and one GNN under the MoleculeNet random split
Needs section 3.7. The GAFF numbers are recomputed from the file (no literature value); the GNN band is a proposal; MoleculeNet Table 8 (verified) gives random-split GNN test RMSE of 1.15 to 1.63 kcal/mol. The E4 run model names are `solvation_schnet`, `solvation_painn`, `solvation_nequip`, `solvation_allegro`, `solvation_mace` and `solvation_equiformerv2`.
```bash
python3 -m baselines.slurm.campaign --phase phase4_e4_heads --models solvation_schnet --datasets freesolv --seeds 0 --epochs EP $COMMON
```
```bash
bash $O/submit_workers_phase4_e4_heads.sh
```
When the queue is idle:
```bash
python3 -m baselines.repro.gate G6 --run-dir $S/runs/phase4_e4_heads/solvation_schnet_freesolv_random_s0 --freesolv-file $S/Eq-FSA/src/stage_1/FreeSolv/database.txt --reference-id G6-gaff-recomputed --out $S/gates/G6_gaff.json
```
```bash
python3 -m baselines.repro.gate G6 --run-dir $S/runs/phase4_e4_heads/solvation_schnet_freesolv_random_s0 --reference-id G6-gnn-moleculenet-random --out $S/gates/G6_gnn.json
```
Expected: the first exits 0 (the GAFF MAE and RMSE recomputed from `database.txt` over its 642 molecules agree with an independent formula and with the run's `gaff_column_test` block); a mismatch is FAIL (exit 1, blocking) and means a bug in our GAFF column. The second exits 3 (band unverified, not blocking); the test RMSE it would compare is printed in the report.

### G7: the six baselines on QM9 and rMD17 after the refactor (regression smoke)
Starts from a base where QM9 exclusion, resume after a kill and the walltime signal have not been verified on this cluster (sections 3.2 and 6). The reference is `repro/g7_baselines/<model>_<dataset>.json` (`qm9`, `rmd17-aspirin`): the 5-epoch seed-0 smoke runs described in `docs/repro.md`, on a 5,000/500/500 QM9 subset and rMD17 aspirin with the wrapper defaults (an empty hparams directory). Rerun that recipe exactly; a rerun with tuned hyperparameters is a different experiment.
```bash
mkdir -p $S/hp_none
```
```bash
python3 -m baselines.slurm.campaign --phase phase1_export --datasets rmd17 qm9 --only qm9 rmd17:aspirin --cap qm9=5000,500,500 --hparams-dir $S/hp_none $COMMON
```
```bash
bash $O/submit_workers_phase1_export.sh
```
Wait until the export tasks are done:
```bash
python3 -m baselines.slurm.taskqueue --queue $Q status
```
Then:
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 qm9 --only qm9 rmd17:aspirin --cap qm9=5000,500,500 --epochs 5 --seeds 0 --hparams-dir $S/hp_none --models mace nequip allegro schnet painn equiformerv2 $COMMON
```
```bash
bash $O/submit_workers_phase2_train_calibration.sh
```
Expected: 12 runs (six on rMD17 aspirin, six on QM9; seed 0). Then:
```bash
python3 -m baselines.slurm.check_outputs --phase phase2_train_calibration --datasets rmd17 qm9 --only qm9 rmd17:aspirin --cap qm9=5000,500,500 --seeds 0 --models mace nequip allegro schnet painn equiformerv2 --scratch-root $S --log-dir $O/logs $Q/logs
```
```bash
python3 -m baselines.repro.gate G7 --run-dir $S/runs/phase2_train_calibration/schnet_rmd17-aspirin_rmd17_split_0_val50_s0 --baseline-metrics $S/Eq-FSA/src/baselines/repro/g7_baselines/schnet_rmd17-aspirin.json --out $S/gates/G7_schnet_rmd17.json
```
Repeat the gate line for each of the 12 run directories with its own `<model>_<dataset>.json`. Expected: `[check] 12/12 jobs complete` and exit 0; a test MAE more than 5% above the stored baseline is FAIL: it points at a code change to diagnose, and it never removes the model or the data set from the experiments.

## 8. Tuning and cost estimate (opt-in, recommended)
Hyperparameters and epoch counts are placeholders. Tuning runs a short grid on one representative instance per data-set family (QM9, rMD17, MD22, ANI-1x, SPICE) and writes `<model>_<family>.json` files. It does not cover the E2 and E4 data sets: the campaign says so and renders nothing for them (open item 10).
```bash
python3 -m baselines.slurm.campaign --phase phase1b_tune --tune-scope short $COMMON
```
Expected: `(90 GPU task(s), 0 CPU task(s) in this phase)` for the six baselines; add `--models mace_les painn_les mace_rsa painn_rsa mace_ewald painn_ewald lode lorem` for the add-ons and standalone models (their one-at-a-time grids are in `slurm/addon_grids.py` and `slurm/standalone_grids.py`; 80 tasks for `mace_les` and `lode` together). `--tune-scope full` is 4 x 2 grid points of 10 epochs.
```bash
bash $O/submit_workers_phase1b_tune.sh
```
When `pending=0 running=0`:
```bash
python3 -c "import json,glob; [print(p.split('/')[-2], round(json.load(open(p)).get('train_time_s', 0)/60, 1), 'min') for p in sorted(glob.glob('$S/runs/phase1b_tune/*/metrics.json'))]" > $S/tune_times.txt; head -40 $S/tune_times.txt
```
**REPORT** `tune_times.txt`; minutes per epoch are those minutes divided by 3. Adithya then gives `EP` per family. The estimate (expected output: a table of GPU-hours per model and family, then `total ... GPU-hours ... days on 8 GPUs` and a `NOT INCLUDED` list; with the placeholder timings the six baselines gave 5655 GPU-hours and all twelve models plus the standalone ones gave 19889 GPU-hours on the test box):
```bash
python3 -m baselines.slurm.estimate --epochs qm9=EP rmd17=EP md22=EP ani1x=EP spice=EP --seeds 5 --gpus 8 --models mace nequip allegro schnet painn equiformerv2 mace_les painn_les mace_rsa painn_rsa mace_ewald painn_ewald lode lorem hdnnp4g
```
Add measured numbers with `--timing nequip:qm9=MIN_PER_EPOCH ...`. Add-on and standalone rows are placeholders marked with `*`. For E2 and E4 give the family (`e2a` to `e2k`, `e4`) in `--epochs` and the minutes in `--timing` (for example `solvation_schnet:e4=MIN`); a model without a timing is listed under NOT INCLUDED (open item 10). Then write the tuned settings:
```bash
python3 -m baselines.slurm.tuning --runs-root $S/runs --out-dir $S/tuning --scope short --production-epochs EP
```
Expected: `[tuning] wrote N file(s) to $S/tuning` (N is 0 until tuning runs have finished). Pass them with `H="--hparams-dir $S/tuning"` (the repo has no `baselines/hparams` folder, so the repo default is empty). Do not run the last two lines until Adithya gives `EP`.

## 9. Production (5 seeds, priority order)
Queue priority is E2 and E2k first, then E4, then E1, then the deferred ids E3 and E5 (`experiments/README.md`). Adithya decides `EP` and the caps first. Do one family, check it, then the next. Check what each id will run (these only print):
```bash
python3 -m baselines.experiments.run --list
```
Expected (id, status, task count, paper item): `E1 | ready | 1200`, `E2a | ready | 420`, `E2b 80`, `E2c 70`, `E2d 70`, `E2e 320`, `E2f 1120`, `E2g 70`, `E2k 480`, `E3 | deferred | 480`, `E4 | ready | 240`, `E5 | deferred | 0` (4070 ready tasks). No task line may end in `launch=MISSING` (a model the launcher does not know):
```bash
for id in E1 E2a E2b E2c E2d E2e E2f E2g E2k E4; do python3 -m baselines.experiments.run $id --dry-run | grep -c "launch=MISSING"; done
```
Expected: ten lines, each `0`. The full list of one id is one line per task:
```bash
python3 -m baselines.experiments.run E2e --dry-run
```
`--json` gives one record per task and `--list` prints all ids with their status. E2h and E2i are refused on purpose (dropped).

### 9.1 E2 and E2k (first priority)
The campaign has one phase per E2 experiment (`docs/slurm_e2_phases.md`). Each phase adds its tasks to the queue `$Q` (nothing is submitted) and writes `submit_workers_<phase>.sh`. Run the phases in this order, one command each. `$H` is optional (section 8); without tuning add `--epochs EP` instead.

**Image digest first.** A job binds `<image>.sif.sha256` (written by section 2) to `/opt/image_digest.txt` when the file exists and otherwise prints `WARNING: no digest sidecar` and records an empty digest. So the six `$S/mlip-*.sif.sha256` files must exist before the first real run. After the first finished run (any phase), check what the run recorded:
```bash
python3 -c "import json,glob; print(sorted({json.load(open(p)).get('provenance', {}).get('image_digest') for p in glob.glob('$S/runs/*/*/metrics.json')}))"
```
Expected: only 64-character hex strings that appear in `$S/image_digests.txt`. A value that is empty, `None` or `UNVERIFIED-BUILD` means the bind did not reach the container: **REPORT** it and do not queue further phases. This has never been seen in a real container (the test box has no apptainer): it is the open verification (open item 7).

The export phase first (16 CPU tasks, one per export name; `dipeptides_crosscheck` is not queued). If you did section 5.2 by hand the tasks finish at once (`export already complete`):
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2_export $COMMON
```
Expected: `(0 GPU task(s), 16 CPU task(s) in this phase)` and `rendered 2 worker script(s)`. Export and group tasks are CPU tasks: `--cpu-partition` in `COMMON` names their partition.
```bash
bash $O/submit_workers_phase5_e2_export.sh
```
```bash
python3 -m baselines.slurm.check_outputs --phase phase5_e2_export --scratch-root $S --log-dir $O/logs $Q/logs
```
Expected: `[check] 16/16 jobs complete; 0 log file(s) with error text`. Then the training phases, each with its expected line (`... GPU task(s)`) and 4 worker scripts:
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2g $H $COMMON
```
Expected: `(70 GPU task(s), 0 CPU task(s) in this phase)`. The same line with `phase5_e2c` (70), `phase5_e2d` (70), `phase5_e2a` (420), `phase5_e2b` (80), `phase5_e2e` (320), `phase5_e2f` (1120) and `phase5_e2k` (480):
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2c $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2d $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2a $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2b $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2e $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2f $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2k $H $COMMON
```
The workers take any pending task of the queue, highest priority first (exports 0, E2 `16 + seed`, groups 40, E4 `60 + seed`, E1 100 and up, deferred 1000), so submit the GPU workers once:
```bash
bash $O/submit_workers_phase5_e2g.sh
```
Skip that line if `eqfsa_worker_gpu` jobs are already in `squeue`. The worker scripts of every phase are written to the one folder `$O/workers` (`eqfsa_worker_gpu_*` and `eqfsa_worker_cpu_*`); `submit_workers_<phase>.sh` only submits the ones that phase rendered, and `refill` (section 11) is pointed at that folder. Watch with the `status` line of section 5.1.

Two phases hold CPU tasks that wait for their member runs (a task is claimed only when every `metrics.json` it needs exists): `phase5_e2f_curve` (28 tasks, the learning curve of each model and water set from 40 runs) and `phase5_e2k_sweep` (4 tasks, the cutoff sweep of each data set from 120 runs). Queue them right after the training phases; they run when their members finish:
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2f_curve $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2k_sweep $COMMON
```
Their tasks need CPU workers; a CPU worker exits after 15 idle minutes, so submit again when `squeue` shows no `eqfsa_worker_cpu` job:
```bash
bash $O/submit_workers_phase5_e2f_curve.sh
```
Expected for the two campaign lines: `(0 GPU task(s), 28 CPU task(s) ...)` and `(0 GPU task(s), 4 CPU task(s) ...)`.

**Protocol steps.** A train task is one script: export check, trainer, evaluation (`metrics.json`), then for E2a, E2b and E2g the protocol step (`protocol_binding_curve.json`, `protocol_sn2_generalization.json`, `protocol_dipeptide.json` in the run directory). That file is the done-marker of the task; E2c, E2d, E2e, E2f and E2k runs finish on `metrics.json`. The group phases write `protocol_learning_curve.json` and `protocol_cutoff_sweep.json` into `$S/runs/phase5_e2f_curve/<group>` and `$S/runs/phase5_e2k_sweep/<group>`. Run directories of the E2 phases are `$S/runs/phase5_e2<x>/<task id>`.

**One slice only.** `--only` keeps the named models, data set ids and experiment ids (alternatives within a kind, AND across kinds; smoke tests are kept); `check_outputs` takes the same flag:
```bash
python3 -m baselines.slurm.campaign --phase phase5_e2c --only mace_rsa --seeds 0 $H $COMMON
```
Expected: `(1 GPU task(s), 0 CPU task(s) in this phase)`.

**Check each phase** when its tasks are done (exit code 0 means complete; a run lacking its protocol file is listed as `FAIL ... missing protocol_...`):
```bash
for p in phase5_e2g phase5_e2c phase5_e2d phase5_e2a phase5_e2b phase5_e2e phase5_e2f phase5_e2k phase5_e2f_curve phase5_e2k_sweep; do python3 -m baselines.slurm.check_outputs --phase $p --scratch-root $S --log-dir $O/logs $Q/logs | tail -1; done
```
Expected: `[check] 70/70`, `70/70`, `70/70`, `420/420`, `80/80`, `320/320`, `1120/1120`, `480/480`, `28/28`, `4/4 jobs complete` and `0 log file(s) with error text` on each line. **REPORT** each phase as it finishes. `lorem` tasks fail at import if section 2's driver check failed; in that case leave `lorem` out by passing every other model name to `--models` of the phase.

### 9.2 E4 solvation heads (second priority; 240 runs)
Needs section 3.7 and a passed or reported G6.
```bash
python3 -m baselines.slurm.campaign --phase phase4_e4_heads $H $COMMON
```
Expected: `(240 GPU task(s), 0 CPU task(s) in this phase)`.
```bash
bash $O/submit_workers_phase4_e4_heads.sh
```
Skip the submit line if `eqfsa_worker_gpu` jobs are already in `squeue` (they pick up new runs by themselves). When the queue is idle:
```bash
python3 -m baselines.slurm.check_outputs --phase phase4_e4_heads --scratch-root $S --log-dir $O/logs $Q/logs
```
Expected: `[check] 240/240 jobs complete`.

### 9.3 E1 reruns for the add-on models (third priority)
Baselines were run before (`RUNBOOK_FULL.md`); the new work is the six add-ons. The twelve E1 models are the six baselines plus `mace_les painn_les mace_rsa painn_rsa mace_ewald painn_ewald`; LODE, LOREM and 4G-HDNNP are not in E1.
```bash
M="mace nequip allegro schnet painn equiformerv2 mace_les painn_les mace_rsa painn_rsa mace_ewald painn_ewald"
```
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 qm9 md22 --models $M $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_ani1x --models $M $H $COMMON
```
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_spice --models $M $H $COMMON
```
```bash
bash $O/submit_workers_phase2_train_calibration.sh
```
Add `--epochs EP` instead of `$H` if tuning was skipped. Seed 0 of every model runs first, so a partial result is still complete. Watch with the `status` line of section 5.1 and your `squeue` listing. When idle, check each phase:
```bash
python3 -m baselines.slurm.check_outputs --phase phase2_train_calibration --datasets rmd17 qm9 md22 --models $M --scratch-root $S --log-dir $O/logs $Q/logs
```
The classical force fields (GAFF2, OpenFF) are unchanged from `RUNBOOK_FULL.md` step 8 (`--phase phase3_classical --datasets rmd17 md22 --exclude md22:buckyball-catcher`).

### 9.4 Deferred: E3 and E5
Not scheduled. The dry-run exists only to show the spec:
```bash
python3 -m baselines.experiments.run E3 --dry-run | sed -n 1p
```
Expected: `# E3: ... 480 tasks [deferred: spec only, not scheduled]` (E5 prints 0 tasks). Without a flag the campaign refuses them (`E3 is deferred (spec only); pass --allow-deferred to render it anyway`). Adithya decides when; then, and only then:
```bash
python3 -m baselines.slurm.campaign --phase phase5_e3 --allow-deferred $H $COMMON
```
Expected: `(480 GPU task(s), 0 CPU task(s) in this phase)` at priority 1000, below every E1 task. `phase5_e5` renders nothing (0 tasks). Do not run these until Adithya says so.

### 9.5 Eq-FSA: not in the queue
The Eq-FSA model joins no phase above until the requirements in `docs/eqfsa_requirements.md` are met (total-charge input, a no-SMILES input mode, Ag and Au, partial periodicity, force consistency, translation invariance, no silent unknown elements). `docs/eqfsa_conformance.md` lists the checks and the measured status on `main`. To re-measure after a change to `stage_1` (one file at a time, in the `mlip-mpnn` image):
```bash
$CT exec $B --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python -m pytest /repo/src/baselines/tests/test_eqfsa_stub.py -q -p no:cacheprovider
```
```bash
$CT exec $B --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python -m pytest /repo/src/baselines/tests/test_eqfsa_conformance.py -q -p no:cacheprovider -s -rxX
```
Expected on `new/longrange`: the stub file passes; the conformance file prints `38 passed, 7 xfailed, 1 skipped` (the seven expected failures are the open requirements; a strict xfail that starts to pass is reported as a failure of the test, which is the signal to move that requirement to done). `B` is the bind variable of section 4. Do not queue Eq-FSA runs; **REPORT** the two lines.

## 10. Aggregation and the results tarball
E1 tables:
```bash
python3 -m baselines.report.aggregate --runs-root $S/runs --out-dir $S/report --expected-seeds 5
```
Expected: `[aggregate] N run(s), ... wrote $S/report`; `head -n 40 $S/report/report.md` shows a macro table per family and a `Missing seeds` list. The report covers E1 only: every E2 and E4 run under the same root is listed under `Unusable files` with `run name not recognized`; that is expected, not an error.

E2 tables (one per E2a-E2g, from every `protocol_*.json` under the root; missing models and seeds are listed as `MISSING`):
```bash
python3 -m baselines.report.cli e2-tables --results-root $S/runs --out $S/report_e2
```
Expected: `N records; 0 problems`, then the paths of `e2_tables.md` and `e2_tables.tex` and `'gaps': G` (N is 0 until protocol files exist; a problem line names an unreadable or invalid file, add `--strict` to fail on it).

E4 tables (built from the solvation-head `metrics.json` files; the GAFF rows come from the `gaff_column_test` block of those files):
```bash
python3 -m baselines.report.cli e4-tables --results-root $S/runs --out $S/report_e4
```
Expected: `N records; 0 problems` and the paths of `e4_tables.md` and `e4_tables.tex`; rows are SchNet, PaiNN, NequIP, Allegro, MACE, EquiformerV2 and the GAFF rows, with `MISSING` for every model or seed without a run (a 2-epoch SchNet run on FreeSolv random gave `1.01 (n=1/5)` kcal/mol test MAE in its cell on the test box).

Figures (PNG and PDF per curve kind: binding curve E2a and E2b, learning curve E2c and E2f, cutoff sweep E2c, E2d and E2f, for each data set that has records):
```bash
python3 -m baselines.report.cli figures --results-root $S/runs --out $S/report_figures
```
Expected: `N records; 0 problems`, `K figure files` and one path per file named `<kind>_<id>_<dataset>.png` and `.pdf`.

The learning curves and cutoff sweeps behind those figures are written by the group phases of section 9.1. To write one by hand (for example after a rerun), from the run directories of one model (learning curve) or of one data set (cutoff sweep; the folder names end in `_cutoff<value>_s<seed>`):
```bash
python3 -m baselines.experiments.protocols.cli learning_curve --runs-glob "$S/runs/phase5_e2f/E2f__mace_water_random_80_10_10_train_fraction*_s0" --dataset-id water_random_80_10_10 --out $S/runs/phase5_e2f_curve/E2f__group_mace_water_random_80_10_10/protocol_learning_curve.json
```
```bash
python3 -m baselines.experiments.protocols.cli cutoff_sweep --runs-glob "$S/runs/phase5_e2k/E2k__*_random_charges_random_80_10_10_cutoff*_s*" --dataset-id random_charges_random_80_10_10 --out $S/runs/phase5_e2k_sweep/E2k__group_random_charges_random_80_10_10/protocol_cutoff_sweep.json
```
Expected: the written path and exit 0; a run without `metrics.json` exits 2 with `error: N run(s) have no metrics.json: ...`.

Provenance and the archive. Every `metrics.json` carries a provenance block (git SHA, image digest, data checksum, config):
```bash
python3 -c "import json,glob; ps=glob.glob('$S/runs/*/*/metrics.json'); bad=[p for p in ps if not all(k in json.load(open(p)).get('provenance', {}) for k in ('git_sha','image_digest','data_checksum','config'))]; print(len(ps), 'metrics files;', len(bad), 'without a full provenance block')"
```
Expected: `N metrics files; 0 without a full provenance block`. This checks only that the keys exist; the digest value is checked with the command of section 9.1.
```bash
git -C $S/Eq-FSA log -1 --format='%H' > $S/git_sha.txt
```
```bash
cd $S && tar -czf results_$(date +%Y%m%d).tar.gz report report_e2 report_e4 report_figures gates image_digests.txt git_sha.txt tune_times.txt tuning
```
(Leave out any name in that list that does not exist yet; `tar` stops on a missing one.) The tarball holds the tables, figures, gate reports, digests and the commit, not the checkpoints. The metrics files go in a second archive:
```bash
cd $S && find runs -name metrics.json | tar -czf metrics_$(date +%Y%m%d).tar.gz -T -
```

## 11. When something goes wrong
Each case is a heading, a cause and the command to run.

### A node died, or `squeue` shows a worker gone
Nothing to do: its runs return to `pending` after 20 minutes. To get them back at once:
```bash
python3 -m baselines.slurm.taskqueue --queue $Q reclaim --lease-minutes 0
```
Then run the `submit_workers_*.sh` of the phase again (it never duplicates runs).

### Workers keep ending and nothing restarts them (the walltime requeue is refused)
Keep 4 jobs alive from a `tmux` session (it checks every 10 minutes; add `--once` for a single check):
```bash
tmux new -s refill
```
```bash
python3 -m baselines.slurm.refill --queue $Q --workers-dir $O/workers
```

### `failed` is not 0
Read the log of each failed run, **REPORT** it, and only after the cause is fixed:
```bash
tail -n 60 $Q/logs/<run name>.log
```
```bash
python3 -m baselines.slurm.taskqueue --queue $Q retry-failed
```

### A run was killed and you want to know whether it resumes
Re-run the same task: the wrappers resume from the newest checkpoint and exit at once if `TRAIN_DONE` exists. To list the runs that still lack a `metrics.json` (exit code 0 means none), and to scan the logs for `Traceback`, `CUDA out of memory` and `slurmstepd: error`:
```bash
python3 -m baselines.slurm.check_outputs --phase <phase> --scratch-root $S --log-dir $O/logs $Q/logs
```

### CUDA out of memory
MACE (batch 32) and EquiformerV2 (batch 8) ran out of memory on a 24 GB card. Add this to the `campaign` line, render again, then run `retry-failed`:
```bash
--extra-adapter-args "--batch-size 4"
```

### `squeue` refuses a submit
The limit of 4 submitted jobs is reached; wait, or `scancel` an idle worker.

### `FileNotFoundError` for `database.txt` or `solvatum.sdf` in an E4 log
The head reads `src/stage_1/FreeSolv/database.txt` and `src/stage_1/solvatum/solvatum/data/solvatum.sdf` inside the repo checkout; redo section 3.7 and run `retry-failed`.

### A `lorem` run fails at import
The driver is below CUDA 13 (section 2). Stop and report.

### `ERROR: no export at ...` in a job log
Run the export of section 5 for that name first, then `retry-failed`.

### A run took far too long
Do not kill the worker; **REPORT** the run name and the length of its log:
```bash
grep -c "" $Q/logs/<run name>.log
```
Save for any report: the last 60 lines of the log, the queue `status` line of section 5.1, the one-line summary of `sinfo` and the container version from section 0.

## 12. Open items (what is NOT decided or NOT verified yet)
| # | Item | Who | What to do |
|---|---|---|---|
| 1 | Hyperparameters, epochs and loss weights are placeholders (`--epochs` defaults to 1; the E2 and E4 settings were never tuned) | Adithya | after section 8; send `EP` per family |
| 2 | The six images are built and verified on the test box (`docs/images.md`), not on this cluster; `mlip-lorem` needs a CUDA 13 driver | collaborator | section 2; **REPORT** the driver line and each build result |
| 3 | G1 "published recipe" (epochs, schedule, batch size for SchNet and PaiNN on QM9) is not coded; the wrappers run placeholder defaults | Adithya | give the recipe or accept the defaults for the gate |
| 4 | Gate tolerances are proposals (section 7), not decisions; every reference a gate uses is verified (2026-12-24); only the G5 later-papers placeholder is not, and no gate reads it; G3 runs with `repro/cace_eval.py` (section 7) | Adithya | read the numbers the gates print, confirm or change the tolerances (`--tolerances`) |
| 5 | Closed: gate runner merged; the document uses its interface (`--run-dir`, `--reference-id`, `--out`, `--selftest`; G4 takes the folder with `sr/` and `lr/`) | | |
| 6 | Closed: G7 threshold is 5% (proposed, from measured rerun noise) and the 12 reference files are in `repro/g7_baselines/` | | |
| 7 | Image digest: queue and sbatch jobs now bind `<image>.sif.sha256` to `/opt/image_digest.txt`, but this was never seen in a real container; until then `provenance.image_digest` may still be empty or `UNVERIFIED-BUILD` | collaborator | section 9.1: check the digest after the first real run |
| 8 | 4G-HDNNP: the CUDA path is merged and the launcher passes `--device cuda`; job class is 1 GPU, 8 CPUs, 32 GB, two days (placeholders); no GPU walltime was measured (on CPU one epoch on `ko_c10_random_90_10`, 8,115 frames, ran for over 25 minutes on 20 busy cores); it needs per-atom reference charges, so only E2e sets run it | Adithya | time one gate run (G5) before queueing E2e |
| 9 | CACE: commits found (`459e226` for the dimer fits, `f6f6afd` for the Ko-set fits, `ad93b84` for both; `repro/references.yaml`, `docs/repro.md`); CACE runs in its own virtual environment, not in an image (`numpy<2`, `ase==3.22.1`, `lightning==2.4.0`, torch 2.5.0) | collaborator | **REPORT** import errors when trying G3 on the cluster |
| 10 | Tuning has no grids for E2 and E4 (the campaign says so and renders nothing); the estimate covers them only with `--timing` numbers | Adithya | after the first E2 timings |
| 11 | E2h (phosphorene exfoliation) is dropped unless Adithya supplies the paper's source data; SN2 uses the whole data set including fragments and all halogens; G4 is qualitative | Adithya | nothing now |
| 12 | Licenses unknown or unverified: MD22, rMD17, the SPICE data record, fairchem, Ewald-MP code (Hippocratic 3.0, nothing copied), RSA paper text; Solv@TUM is CC-BY-SA-4.0 (decided 2026-12-23; `references.yaml` keeps `verified: false`, share-alike applies to derived data); ORCA 6 and openCOSMO-RS (deferred) | Adithya | section 3.0 stop lines |
| 13 | SPICE and MD22 caps are provisional (`config/caps.yaml`); the E2 exports have no cap flags; the cost of scoring 20,000 test frames per model is unmeasured; the SPICE file on the test box (37,485,904,252 bytes) is not the size of `SPICE-2.0.1.hdf5` (37,479,271,148) | Adithya | section 3.5 md5 check |
| 14 | Liquid NaCl split | closed | 80/10/10 (decided 2026-12-24): 811 / 101 / 102 of the 1,014 configurations, the same ratios as water and random charges |
| 15 | Solv@TUM solvent holdout with seeds 3 and 4 picks the same test solvents (accepted; report it with E4) | Adithya | nothing now |
| 16 | The walltime signal and the Slurm requeue were simulated on the test box and have not run on real Slurm (section 6b); resume of the add-ons and standalone models through the queue has not run (6c) | collaborator | section 6; **REPORT PASS/FAIL** |
| 17 | Same open items as `RUNBOOK_FULL.md` section 10 that still apply: per-partition limits, MACE energy weight, NequIP energy-only QM9 rescale, classical force fields on SPICE (not scheduled) | Adithya | nothing now |
| 18 | Eq-FSA is not in the benchmark: it is not queued until the requirements of `docs/eqfsa_requirements.md` are met (section 9.5) | Adithya | nothing now |

## 13. Known gotchas
- figshare answers `wget`, `curl` and browser-like user agents with HTTP 403 or 202; Python's default `urllib` user agent works (section 3). GitHub raw files and Zenodo (`wget`, `urllib`) work.
- Never read `SPICE.hdf5` over a network file system (about 1 MB/s); copy it to local scratch first.
- The queue limits you to 4 submitted jobs; `campaign` never submits. A worker with an empty queue exits after 15 minutes, so add the next phase before the current one finishes.
- Run test files one at a time.
- Tests that read git provenance need a real checkout; a copied tree without `.git` makes them fail.
- `schnetpack==2.0.4` on torch 2.5 needs the repo shim `ensure_schnetpack_importable()`; the wrappers call it, plain `import schnetpack` in your own shell fails with `T_co`.
- Trained MACE add-on models pickle classes from `baselines`, so `baselines` must be importable (`PYTHONPATH=/repo/src` inside the container) whenever a model is loaded.
- LOREM: the evaluator imports the installed sphericart ops before loading `model.pt`; loading both copies aborts the process.
- MACE 0.3.9 has no charge input; SchNet and PaiNN get the charge embedding unless run as `schnet_nocharge`/`painn_nocharge`.
- MD22 `buckyball-catcher` hangs in antechamber forever (always pass `--exclude md22:buckyball-catcher` to the classical phase); the 370-atom nanotube ends in seconds with a recorded skip.
- mace-torch 0.3.9 cannot save a model with one interaction layer; 128-atom frames at batch size 32 ran out of 40 GB (use `--batch-size 4`).
- float32 cannot hold a total energy of about 1e4 eV better than about 1 meV; the exporters round once in float64.
- A killed run resumes only from its last epoch-end checkpoint (MACE up to about 36 minutes on QM9 is lost).
- Never `pkill` by pattern on a shared machine; kill your own job ids with `scancel`.
- The repo checkout must stay clean: provenance records `git_dirty` from git's porcelain status listing, and every gate refuses a dirty run. Section 3.7 therefore hides `src/stage_1/FreeSolv/` with `.git/info/exclude`; do not add other files inside `$S/Eq-FSA`.
- A queue or sbatch job binds `<image>.sif.sha256` as the image digest only if the file exists when the job starts; build the images (section 2) before the first run, never after.
- E2 run directories are `$S/runs/phase5_e2<x>/<task id>`; the group phases write to `$S/runs/phase5_e2f_curve` and `$S/runs/phase5_e2k_sweep`. `report.aggregate` lists E2 and E4 runs as unusable files by design.
- Each shell on the test box was fresh: if you use `tmux` on the cluster, paste the variable block of the top of this file into every new pane.

## 14. What was tried on the test box
`yes` = run as written on the box with real code and the real files; `partially` = run with a substitute named in the note; `no` = could not run, reason given. The box has one A100, a fake Slurm (`sbatch`, `squeue`, `scancel`; no `srun`, `scontrol`, `sacctmgr`, `sinfo`, `quota`) and a stand-in for `apptainer` that runs the command in a per-image Python environment and does not bind the digest sidecar. The repo under test was `new/longrange` at commit `58453c3` plus this document. Where a command needs a trained model, a real image or a real Slurm it could not be run; the substitute is named.

| Section | Command | Tried on box | Note |
|---|---|---|---|
| 0 | `python3 --version`, `git --version`, `wget`, `unzip`, `tmux` present | yes | Python 3.10.12, git 2.34.1 |
| 0 | `sacctmgr`, `sinfo`, `squeue`, `scontrol`, `quota`, `nvidia-smi` on a real cluster | no | the box has no Slurm daemon (fake `squeue` only); `nvidia-smi` header and `torch.cuda` checked (CUDA 13.0 driver) |
| 1 | `git bundle list-heads`, `git clone` from the bundle, `git checkout`, `git log -1` | yes | earlier session; the branch name in the document is `new/longrange` |
| 1 | `git clone` from GitHub | no | not tried; the box used a bundle |
| 2 | `build_and_verify.sh` (six rootless `apptainer build` runs, Apptainer 1.6.0) | yes | all six built, imports and GPU compute checked with a clean environment and no home directory (`docs/images.md`); not built on the cluster |
| 2 | image digest loop over `*.sif.sha256` | yes | on dummy sidecar files |
| 2 | lorem driver check | partially | `nvidia-smi` and `torch.cuda.is_available()` in the lorem environment (13.0); not inside an image |
| 2 | `campaign --phase phase0_smoke` (six scripts; four with `--base-images-only`), also in queue mode | partially | rendered and read: six `smoke_mlip-*.sbatch`, five of them print `cuda_available=`; not submitted or run (no real images) |
| 3 | fetch blocks of QM9, uncharacterized.txt, ANI-1x, MD22, SPICE | partially | sizes confirmed by HEAD requests; QM9 and the file list parse (3054) done earlier; the full ANI-1x, MD22 and SPICE downloads were not repeated |
| 3 | fetch blocks of every E2 data set (dimers, SN2, random charges, NaCl, Ko sets, water, dipeptides) | partially | all checksums `OK` in an earlier session; this session only the manifest check below was repeated |
| 3 | manifest check one-liner | yes | `bad: []` on the box files |
| 3 | FreeSolv and Solv@TUM (download or clone at the pinned commit, both checksums) | yes | FreeSolv fetched to `src/stage_1/FreeSolv/`; the runbook's old path `src/FreeSolv/` was wrong (the loader reads `stage_1/FreeSolv`) and is fixed; `.git/info/exclude` step tried in a scratch git repo (status 1 line before, 0 after) |
| 4 | per-image unit test loops | partially | files added in this revision ran on the box in the `mlip-mpnn` environment (`test_eqfsa_stub` 10 passed; `test_eqfsa_conformance` 38 passed, 1 skipped, 7 xfailed; `test_gate` 17; `test_gate_deviates` 13; `test_gate_selftest` 3; `test_longrange_cli` 14; `test_protocols_cli` 12; `test_report_cli` 4; `test_repro_specs` 6; `test_run_eval_train_fraction` 3; `test_e2_campaign` 30; `test_hdnnp4g_cuda` 13 passed on the second run; the first run failed its SIGKILL-resume test under load average 26); `mlip-classical` has no environment on the box; the stand-in for `apptainer` does not map `/repo` paths on the command line (the loops printed `no tests ran`), so the files were run with direct paths in the `mlip-mpnn` environment; the real images are untried |
| 5.1 | `campaign --phase phase1_export` and worker run (rMD17) | partially | earlier session: 10 tasks done, `check_outputs` 10/10; not repeated |
| 5.1 | exports of qm9, md22, ani1x, spice | no | rMD17 only; the export code is covered by unit tests |
| 5.2 | `longrange_cli --list` and all 17 export names on the real data | yes | counts equal the table in section 5.2 |
| 5.2 | the count listing loop | yes | 17 lines |
| 6 | queue render of the safety test; worker run | yes | earlier session, hard kill and resume of MACE, NequIP, Allegro, EquiformerV2, SchNet, PaiNN (results in `RUNBOOK_FULL.md` 5a) |
| 6 | walltime signal test and `scontrol requeue` | partially | simulated: the fake Slurm delivers the pre-deadline signal and the walltime, and has requeue and job display (box-only tools); SchNet, MACE, NequIP and EquiformerV2 were interrupted, requeued and resumed; real Slurm semantics untested |
| 6 | safety test for add-ons and standalone models | no | |
| 7 | `gate --selftest`, `--show-tolerances` | yes | `selftest: PASS (0 unexpected verdicts)` |
| 7 | G4 with `--run-dir` holding `sr/` and `lr/` | partially | fixture runs written with the selftest helper: LR below SR exit 0 (PASS); LR above SR exit 4 (DEVIATES); no real G4 training this session (earlier session trained and evaluated both on 20% of random charges) |
| 7 | G5 gate on a fixture `ko_c10` run | partially | four reference entries listed (exit 3 `reference unverified` while they were unverified, `blocks_production` false); `--tolerances` file marks the source `user`; `ko_ag3` fixture answers `match no G5 reference`; `hdnnp4g_wrapper --device cuda --dry-run` printed the configuration; no timed GPU run |
| 7 | G6 GAFF with the real `database.txt` and `--freesolv-file` | yes | PASS, exit 0; with a fixture run lacking `gaff_column_test` the answer is a refusal |
| 7 | G6 GNN on a fixture `solvation_schnet` run | partially | exit 3 while the band was unverified; now verified |
| 7 | G1, G2 and G7 gate commands | partially | each gate id is covered by the selftest; no real run was gated |
| 7 | G5 training and evaluation (4G-HDNNP, Ko C10, 2% of the training set, 1 epoch, CPU) | yes | earlier session: train 431 s and evaluation 37 s, exit 0; a full epoch on the 8,115 frames was not finished; the GPU path was not timed |
| 7 | G4 training and evaluation commands (MACE and MACE-RSA, random charges) | yes | earlier session: 1 epoch on 20% of the training set, batch size 4, 2 layers: SR run 65 s and LR run 74 s plus evaluations |
| 7 | G3 stored evaluation and `--mode eval` gate on the test box | yes | see the G3 section; the cluster still needs the `mlip-cace` environment and the two CACE checkouts |
| 8 | `campaign --phase phase1b_tune` render, `estimate`, `tuning` | yes | render (90 tasks; 80 for `mace_les lode`), `estimate` with E2 and E4 families and `--timing`, `tuning` with no runs; the skip message for E2 and E4 data sets; no tuning runs |
| 9 | `experiments.run --list`, dry-run of every id, E3 and E5 lines | yes | |
| 9.1 | campaign render of `phase5_e2_export`, `phase5_e2g`, `e2c`, `e2d`, `e2a`, `e2b`, `e2e`, `e2f`, `e2k`, `e2f_curve`, `e2k_sweep`, with `--queue-dir` | yes | every task count equals the table (16, 70, 70, 70, 420, 80, 320, 1120, 480, 28, 4); `--only mace_rsa` gives 1 task |
| 9.1 | one export task script executed through the stand-in | yes | exit 0, `export already complete` |
| 9.1 | the digest bind in the rendered scripts (sidecar present and absent) | partially | the script text was read; with the sidecar absent the warning is printed on execution; the bind itself needs a real container |
| 9.1 | `check_outputs` per E2 phase | yes | export 16/16 complete (exit 0); train and group phases with no runs listed every run as FAIL (exit 1) |
| 9.1 | E2 train tasks, E2f learning-curve groups and E2e queue runs through workers | yes (pilot scale) | E2f: `water_rpbe`, schnet and painn_les at 8 fractions, 2 epochs, 16/16 train tasks and 2/2 group tasks, `check_outputs` exit 0; E2e: schnet, painn_les and hdnnp4g (`--device cuda`) on the four Ko sets, 12/12, `check_outputs` exit 0; fake Slurm slots, no real image |
| 9.4 | `campaign --phase phase5_e3 --allow-deferred`, and the refusal without the flag | yes | 480 tasks; `phase5_e5` renders nothing |
| 9.2 | E4 head run (SchNet, FreeSolv, 2 epochs) | yes | earlier session: 75 s per split |
| 9.3 | campaign renders for E1 (rMD17, QM9, MD22, ANI-1x, SPICE) | partially | earlier session; none of these were run to completion except a 1-epoch SchNet and PaiNN on rMD17 |
| 9.5 | Eq-FSA stub and conformance test files | partially | run with direct paths (see the section 4 row), not through `$CT exec $B ...` |
| 10 | `aggregate` | partially | ran on fixture runs: 0 usable runs and the E2 and E4 files listed as `run name not recognized` |
| 10 | `report.cli e2-tables`, `e4-tables`, `figures` | yes | on a tree of fixture `metrics.json` and protocol files; 4 figure files |
| 10 | `protocols.cli learning_curve` and `cutoff_sweep` | yes | on fixture runs: protocol files written, exit 0 |
| 10 | `protocols.cli binding_curve`, `sn2_generalization`, `dipeptide` | no | they load a trained model; covered by `test_protocols_cli` only |
| 10 | provenance check, tarball and metrics archive | yes | earlier session |
| 11 | `reclaim`, `retry-failed`, `refill --once` | yes | earlier session |
| 11 | CUDA out-of-memory advice (`--extra-adapter-args`) | no | not provoked |

Section 15 follows with the gaps.

## 15. Gaps: steps this runbook needs that the code has no command for
Closed gaps stay in the table with what closed them; open ones name the module and function.
| # | Step | Status | Where it stands |
|---|---|---|---|
| 1 | Export of the E2 data sets from the command line | closed | `baselines.export.longrange_cli` (commit c941395, `docs/export_longrange_cli.md`); also a queue phase (2b6809b) |
| 2 | Queueing E2, E2k (and E3, E5) tasks | closed | campaign phases `phase5_e2*`, `slurm/e2_phases.py` (commit 2b6809b, `docs/slurm_e2_phases.md`) |
| 3 | Running the E2 evaluation protocols after training | closed | `baselines.experiments.protocols.cli` (c941395) and the post-steps of the train tasks and group phases (2b6809b) |
| 4 | G3: evaluate the shipped cace-lr-fit checkpoint and retrain-versus-shipped comparison | closed on the test box | `repro/cace_eval.py` writes the stored evaluation and the calculator-path run file, the gate compares them (`docs/repro.md`); the dimer retrain comparison scores the run trained on the total energy on the binding scale with `repro/dimer_binding.py` (`docs/repro.md`) |
| 5 | E2 and E4 tables and figures from the command line | closed | `baselines.report.cli` (c941395, `docs/report.md`) |
| 6 | Image digests in queue-mode jobs | closed in code, unverified | `slurm/launch.py` and `slurm/run_local.py` bind the sidecar (2b6809b); see gap 10 |
| 7 | Smoke test of `mlip-lode` and `mlip-lorem` | closed | `slurm/launch.py: SMOKE_IMAGES` now has six images (58453c3) |
| 8 | Run one instance or one slice | closed | `campaign --only` and `check_outputs --only` (2b6809b) |
| 9 | Estimate and tuning for E2 and E4 | closed as a skip | `slurm/estimate.py: experiment_families` takes E2 and E4 families with `--timing`; `slurm/tuning.py: skip_messages` says no grid exists (2b6809b); there are still no tuning grids for E2 or E4 |
| 10 | Image digest in a real container | closed on the test box, open on the cluster | the container printed the sidecar digest for `mlip-legacy` and `mlip-transformer` (`tests/test_image_digest_real.py`, 5 passed each); the first cluster run must still show a real digest (section 9.1) |
| 11 | E2f learning-curve groups and E2e queue runs | closed at pilot scale | section 14 row 9.1 |
| 12 | E2 exports uncapped | OPEN | `export/longrange_cli.py: build_parser` has no cap flags (SN2 train 15,325 frames; other sets are small); decide whether a cap is wanted |
| 13 | Images on the cluster | OPEN | built on the test box; the cluster needs the six `.sif` files copied in or rebuilt (section 2) |
| 14 | Walltime signal and `scontrol requeue` | OPEN, partially simulated | section 6b, including the six things only real Slurm can answer |
| 15 | SPICE file on the box is 37,485,904,252 bytes, not the 37,479,271,148 of SPICE-2.0.1 | OPEN | section 3.5 md5 check |
| 16 | NaCl export split | closed | `datasets/vasp_mlab.py: MLAB_SPLIT` gives 811 / 101 / 102 (80/10/10); the export carves nothing from the training part |
| 17 | Solv@TUM license | closed | `repro/references.yaml` records CC-BY-SA-4.0 with `verified: false`; share-alike applies to anything derived from it |
| 18 | The commit of cace-lr-fit's CACE dependency is not recorded | closed | found from the pickled attributes of the checkpoints: `459e226` (dimers), `f6f6afd` (Ko sets); `repro/references.yaml` |
| 19 | `experiments/protocols/cli.py: build_parser` defaults `--device` to `cuda`, so a protocol step on a CPU-only machine needs `--device cpu` | OPEN | minor; the queue runs the steps on GPU nodes |
| 20 | `report/aggregate.py: collect` and E2 and E4 runs | closed | they are listed under "Runs of other experiments" with the `report.cli` command that builds their tables |
| 21 | Flaky resume tests | closed | LOREM `kill_then_rerun` polled for a checkpoint that was still being written (fixed in the test); the 4G-HDNNP kill test now kills at a deterministic marker, root cause of the one failure unproven |
| 22 | The trainers write no checkpoint on SIGTERM; SchNet and PaiNN resume from EMA weights | OPEN | a killed task loses up to one epoch (section 6a); not a code bug |
| 23 | `mlip-lorem` backward pass in the image | OPEN | one check reported `Failed to find C compiler`; a recheck passed without gcc; add gcc to the `.def` only if a real job reports it (`docs/images.md`) |
| 24 | NVIDIA license open items for the images | OPEN | Triton's bundled `ptxas`, `cuobjdump` and `nvdisasm`; nvSHMEM and cuSPARSELt in `mlip-lorem` (`docs/images.md`) |
