# Runbook: long-range and solvation benchmark on the Slurm cluster (from an empty scratch to 5-seed production)

This continues `RUNBOOK_FULL.md` (task queue, workers, safety tests) and adds the long-range baselines, the E2 data sets, the E4 solvation heads and the reproduction gates G1-G7. Follow the sections in order; each section ends only when its check prints what is written under **Expected**.
Run every command from `$HOME/scratch/Eq-FSA/src` (after section 1) unless a step says otherwise. Copy the commands exactly. When a step says **REPORT**, paste the output back to Adithya. A step that says **STOP** means do not continue until Adithya answers.

How to read the status of this document: every command was tried on a single Ubuntu box with a fake Slurm (`sbatch`, `squeue`, `scancel` stand-ins, no `scontrol`, no `sacctmgr`, no real `apptainer`) before it was written down. The table in section 14 says per command what was tried and what could not be; anything marked `no` or `partially` is the first place to look if it fails on the cluster. Section 15 lists the steps for which the code has no command yet.

Rules that hold for the whole document:
- Everything we keep goes under `$HOME/scratch` (images, data, exports, runs, logs, results). Nothing is written to `/tmp`, `~` or the repo's `containers/` folder.
- Nothing is submitted by `campaign`: it only adds runs to the queue and writes `submit_workers_*.sh`. Run a `submit_workers_*.sh` file only when your `squeue` listing shows no `eqfsa_worker_*` job of that kind (limit: 4 submitted jobs).
- A failed gate (section 7) blocks that model and data set from production until Adithya has read the report.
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
Riskiest steps, in order: (1) `mlip-transformer` compiles torch-scatter, torch-sparse and torch-cluster from source for the GPU architectures V100 (7.0), A100 (8.0) and A40 (8.6); if it fails, the `.def` comment says to fall back to the wheel index for torch 2.5.0 + cu124 (do not edit it yourself, **REPORT** the error). (2) `mlip-classical` needs a conda solve. (3) `mlip-lorem` installs torch 2.14.1 with CUDA 13 wheels and needs a driver that supports CUDA 13.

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
Record the digests (they go into every `metrics.json` provenance block only when the job binds the sidecar; see open item 7):
```bash
for f in $S/mlip-*.sif.sha256; do echo "$(basename $f .sha256) $(cat $f)"; done | tee $S/image_digests.txt
```
Expected: six lines `mlip-xxx.sif <64 hex characters>`. **REPORT** the six lines.
Smoke test on the GPU nodes (imports and CUDA passthrough of the four older images; `phase0_smoke` does not cover `mlip-lode` and `mlip-lorem`):
```bash
python3 -m baselines.slurm.campaign --phase phase0_smoke --scratch-root $S --out-dir $O --gpu-partition $GPU_PART
```
```bash
bash $O/submit_phase0_smoke.sh
```
Wait until your `squeue` listing is empty, then:
```bash
grep -h cuda_available $O/logs/*.out
```
Expected: four lines `cuda_available= True`. For the two new images:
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
- MACE-OFF23 weights (ASL, non-commercial) are optional for `solvation_mace`; the default backbone starts fresh. Do not download or pass weights unless Adithya approves in writing.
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
Expected: `bad: []` (the E2h entry is skipped by name; the command reads about 0.4 GB). The random-charge file is only a download: the exporter reads it by path in section 5.

### 3.7 E4 data: FreeSolv and Solv@TUM
```bash
mkdir -p $S/Eq-FSA/src/FreeSolv && wget -q -O $S/Eq-FSA/src/FreeSolv/database.txt https://raw.githubusercontent.com/MobleyLab/FreeSolv/master/database.txt
```
```bash
echo "2d13f095713bc39b85f85dd7b4e5483fbb12fc694bf253bb1d92a4c4d484f260  $S/Eq-FSA/src/FreeSolv/database.txt" | sha256sum -c -
```
Expected: `OK` (144,897 bytes, FreeSolv v0.52, CC BY 4.0). The E4 jobs read this exact path.
```bash
git clone https://github.com/hille721/solvatum.git $S/Eq-FSA/src/stage_1/solvatum
```
```bash
git -C $S/Eq-FSA/src/stage_1/solvatum checkout 711f195c6de5b64a1f62da8d8e525773841bf82a
```
```bash
echo "4ed8236e81a11030ebc09a8be0110b594afe8e235d8d27a9a05040982ccfe198  $S/Eq-FSA/src/stage_1/solvatum/solvatum/data/solvatum.sdf" | sha256sum -c -
```
Expected: `OK`. `src/stage_1/solvatum` exists as an empty folder in a checkout without submodules; cloning into an empty folder works. Both paths sit inside the repo checkout; git's status listing will show `src/stage_1/FreeSolv/`, which is fine.

### 3.8 Data not fetched on purpose
Liquid NaCl needs no converter (the loader reads the ML_AB file). Dipeptides (E2g) come from `SPICE.hdf5`; the cace-lr-fit dipeptide files in 3.6 are only a cross-check. Random charges (E2c) is the cace-lr-fit file; the classical energy function that generated it is used only by the unit test.

## 4. Unit tests (CPU, about 30 minutes in total)
Run **one file at a time** inside the image whose libraries the file needs; the whole directory at once has hung before. Files for the retired tier adapters (`test_tier0_tier1_adapters`, `test_tier2_tier3_adapters`) and `test_seeding` (hangs on macOS) are skipped on purpose.
```bash
cd $S/Eq-FSA/src; B="--bind $S:$S --bind $S/Eq-FSA:/repo:ro"
```
mlip-mpnn (79 files):
```bash
for f in test_adapter_checkpoint_rng test_aggregate test_campaign test_campaign_scale test_caps test_charge_export test_check_outputs test_ckpt_guard test_contract test_dataset_loading test_dimers test_dissimilar_split test_docs_and_size test_env_manifest test_estimate test_evaluate test_ewald_mp test_experiments_registry test_experiments_run test_export test_export_cell test_freesolv_splits test_gaff_column test_hdnnp4g test_hdnnp4g_naive test_hdnnp4g_wrapper test_ko_sets test_les test_longrange_export test_lr_kernels test_lr_kernels_naive test_mace_ewald test_mace_les test_mace_rsa test_mace_wrapper test_md_metrics test_nequip_wrapper test_protocol_binding_curve test_protocol_cutoff_sweep test_protocol_dipeptide test_protocol_learning_curve test_protocol_schema test_protocol_sn2 test_provenance_block test_qm9_exclusion test_queue_campaign test_random_charges test_references test_report_e2_tables test_report_e4_tables test_report_figures test_report_reader test_rsa test_run_eval test_run_local test_schema test_slurm_launch test_sn2 test_solvation_allegro test_solvation_head test_solvation_mace test_solvation_nequip test_solvtum_splits test_spice_dipeptides test_spice_empty_groups test_splits test_standalone_docs test_taskqueue_worker test_train_fraction test_tuning test_units test_vasp_mlab test_water test_wave3_launch test_wave3_registry test_wave3_wiring test_wave4_check_outputs test_wave4_hparams test_wave4_launch; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-legacy (11 files):
```bash
for f in test_schnetpack_wrapper test_dataset_loaders test_split_gaps test_charge_embed test_painn_les test_painn_rsa test_painn_ewald test_solvation_schnet test_solvation_painn test_spk_database_cell test_train_fraction_runs; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-legacy.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-transformer (2 files):
```bash
for f in test_fairchem_wrapper test_solvation_equiformer; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-transformer.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
```

mlip-classical (1 files):
```bash
for f in test_classical; do printf "%-30s" $f; $CT exec $B --env PYTHONPATH=/repo/src $S/mlip-classical.sif python -m pytest /repo/src/baselines/tests/$f.py -q -p no:cacheprovider 2>&1 | tail -n 1; done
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
Last, the runbook lint (checks that every module and file named in this document exists):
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

### 5.2 E2 exports (Python calls: no command-line entry point exists yet)
The E2 exporters are the functions of `baselines/export/longrange_export.py`; the file has no `__main__`, so each export is one Python one-liner (see gap 1 in section 15). The export folder names are the ones the registry expects (`DatasetSpec.name`); do not rename them. They are tiny and quick (4 to 25 seconds each on the test box), so run them on a compute node with the image's Python:
```bash
srun -p $CPU_PART -c 4 --mem 16G -t 01:00:00 --pty bash
```
```bash
cd $S/Eq-FSA/src; E="$CT exec --bind $S:$S --bind $S/Eq-FSA:/repo:ro --env PYTHONPATH=/repo/src $S/mlip-mpnn.sif python3 -c"
```
(`mlip-mpnn` has torch, ASE and e3nn, which `longrange_export` imports.) One call per export; every call writes `$S/exports/<name>` and returns silently:
```bash
$E "import os; from baselines.export import longrange_export as lx; from baselines.datasets.dimers import DimerConfig; [lx.export_dimers('$S/exports/dimer_%s_fixed_train_test' % c, dimer_cfg=DimerConfig(classes={i: c})) for i, c in {0: 'CC', 2: 'CA', 3: 'PA', 4: 'CP', 5: 'PP', 6: 'AA'}.items()]"
```
```bash
$E "from baselines.export import longrange_export as lx; lx.export_sn2('$S/data/longrange/e2b/sn2_reactions.npz', '$S/exports/sn2_dissimilar_90_10')"
```
```bash
$E "from baselines.export import longrange_export as lx; lx.export_random_charges('$S/data/longrange/e2c_random_charge/random_charge.xyz', '$S/exports/random_charges_random_80_10_10')"
```
```bash
$E "from baselines.export import longrange_export as lx; lx.export_nacl('$S/exports/nacl_liquid_mlab_80_20')"
```
```bash
$E "from baselines.export import longrange_export as lx; [getattr(lx, 'export_ko_' + k)('$S/exports/ko_%s_random_90_10' % k) for k in ('c10', 'ag3', 'nacl', 'aumgo')]"
```
```bash
$E "from baselines.export import longrange_export as lx; lx.export_water('$S/exports/water_random_80_10_10'); lx.export_water_rpbe('$S/exports/water_rpbe_test_50')"
```
```bash
$E "from baselines.export import longrange_export as lx; lx.export_dipeptides_spice('$S/exports/dipeptides_glu_arg_test')"
```
The loaders default to `$HOME/scratch/data` as the data root (override: `EQFSA_DATA_ROOT`). The dipeptide export reads `$S/data/spice/SPICE.hdf5` (about 40 seconds of scanning). Verify:
```bash
for d in $S/exports/*/; do python3 -c "import json,sys; r=json.load(open(sys.argv[1]+'split.json')); print(sys.argv[1].split('/')[-2], {k: v['n'] for k, v in r['splits'].items()})" $d; done | grep -v -e rmd17 -e md22 -e qm9 -e ani1x -e spice_
```
Expected (train, val, test; measured on the test box):
- `dimer_CC_fixed_train_test` and the five other classes: 9 / 1 / 3 each
- `dipeptides_glu_arg_test`: 495 / 55 / 50
- `ko_ag3_random_90_10`: 8921 / 991 / 1101; `ko_aumgo_random_90_10`: 4050 / 450 / 500; `ko_c10_random_90_10`: 8115 / 902 / 1002; `ko_nacl_random_90_10`: 4050 / 450 / 500
- `nacl_liquid_mlab_80_20`: 730 / 203 / 81
- `random_charges_random_80_10_10`: 800 / 100 / 100
- `sn2_dissimilar_90_10`: 15325 / 1703 / 1997 (the split removes 975 more training structures that are too close to the test set and leaves 432,709 unused; `split.json` records the counts)
- `water_random_80_10_10`: 1291 / 159 / 143; `water_rpbe_test_50`: 544 / 60 / 50

**REPORT** the listing. A count that differs means a different data file or a code change: **STOP**. The registry check that the export names exist is the dry run in section 9.

### 5.3 E4
The solvation heads read FreeSolv and Solv@TUM directly (section 3.7); there is no export step.

## 6. Safety tests (about 1 hour; do NOT skip, a lost node would otherwise waste days)
These prove that a killed run resumes instead of restarting, and that the walltime signal hands the runs back. Use a separate queue so nothing real is touched. Sections 5a and 5c of `RUNBOOK_FULL.md` are repeated here with the new model names; the walltime test (5b there, 6b here) has never been run anywhere and is the open verification.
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

### 6b. Walltime signal test (simulates the 10-minute warning before walltime): OPEN VERIFICATION
Not runnable on the test box (its fake Slurm has no `scontrol`); it has never run anywhere. It needs real Slurm.
```bash
scancel -s USR1 -b <one worker job id>
```
```bash
sleep 240; python3 -m baselines.slurm.taskqueue --queue $QT status; squeue -u $USER -o "%i %j %T"
```
```bash
tail -n 30 $S/campaign_test/logs/eqfsa_worker_gpu_*_<job id>.out
```
PASS = its runs are `pending` again (not stuck `running`), the job ended, and the log has the lines `stop requested: no new tasks; running ones are released before the deadline`, `stopping; queue now ...` and `task(s) left: scontrol requeue <id>`. If `squeue` shows the same job id again, requeue works.
If the log says `requeue failed`, that is acceptable but **REPORT it**: then keep the 4 slots full with the `refill` loop in `tmux` (section 11). The test box exercised exactly this branch once (worker log: `2 task(s) left: scontrol requeue 95067`, then `requeue failed ... use slurm.refill to resubmit`), so the message format above is real; the success branch (a requeued job id coming back) is the part nobody has seen.
```bash
scontrol show config | grep -i RequeueExit
```
Report that line too: it says whether Slurm lets a user requeue their own batch job.

### 6c. New models (optional, 30 minutes; not run anywhere): resume of the add-ons and standalone models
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
A gate compares one of our runs with a reference from `src/baselines/repro/references.yaml` (only `verified: true` entries can gate) and writes a PASS or FAIL report. The gate runner is written next to this document by another agent; this runbook uses its interface as specified:
```bash
python3 -m baselines.repro.gate --selftest
```
Expected: the runner's own self-test passes (exit code 0). Every gate below is then checked with the same module, the gate id (`G1` to `G7`), `--run-dir DIR`, optionally `--reference-id ID` and `--out report.json`. **A failed gate blocks that model on that data set from the production queue until Adithya has read the report; a refusal because a reference is unverified or a tolerance is unset is NOT a pass: report it.** Tolerances are not set yet (open item 4): read the numbers the gate prints and send them; Adithya sets the tolerance.
All gate runs live under `$S/gates` (direct runs) or `$S/runs` (queue runs). Direct runs need a GPU node and are written below with `srun` in front (run them inside `tmux`; shorten `-t` if your partition has a shorter limit).

### G1: SchNet and PaiNN on QM9 U0 (reference: SchNet 14 meV, PaiNN 5.85 meV, both verified)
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
Expected PASS evidence: the report lists the test energy MAE of the run next to 14 meV (SchNet) and 5.85 meV (PaiNN) and says PASS; the export has 110,000 / 10,000 / 10,831 molecules (check `split.json`).

### G2: MACE and NequIP on rMD17 aspirin (reference: MACE 2.2 meV and 6.6 meV/A verified; NequIP 2.3 and 8.2 unverified, so the NequIP gate refuses)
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
Expected PASS evidence: energy MAE near 2.2 meV and force MAE near 6.6 meV/A (950 train, 50 validation, `rmd17_split_0_val50`). Run the NequIP command as well, with `--reference-id G2-nequip-rmd17-aspirin-energy`: **REPORT** the refusal.

### G3: LES against the shipped cace-lr-fit checkpoints (needs the CACE code, not one of our images)
Reference: the shipped `best_model.pth` evaluated by us, then a retrain with their script. Requires CC BY-NC code: academic use only (section 3.0).
```bash
git clone https://github.com/BingqingCheng/cace-lr-fit.git $S/cace-lr-fit
```
```bash
git -C $S/cace-lr-fit checkout c009da6edf720b9302b7eadfe2a00b6694dfd70c
```
```bash
mkdir -p $S/gates/G3/work/fit && git clone https://github.com/BingqingCheng/cace.git $S/gates/G3/work/cace
```
```bash
git -C $S/gates/G3/work/cace log -1 --format=%H
```
Expected: `3f1a66552684d7f31710d5f9b98e8d56d53eb6a0` (the head on the day this was written; the commit used by cace-lr-fit is not recorded anywhere: open item 9). The training script expects `../cace/` and `../NaCl.xyz` relative to the folder it runs in, so lay it out like this:
```bash
cp $S/data/longrange/e2e_ko/NaCl.xyz $S/gates/G3/work/NaCl.xyz && cp $S/cace-lr-fit/fit-4hdnnp-NaCl/fit-cace-nnp.py $S/gates/G3/work/fit/
```
```bash
cd $S/gates/G3/work/fit && srun -p $GPU_PART --gres=gpu:1 -c 8 --mem 40G -t 1-00:00:00 $SING $S/mlip-mpnn.sif python3 fit-cace-nnp.py
```
Expected: training logs, then `best_model.pth` and `hydrocarbon-model.pth` in `$S/gates/G3/work/fit` (the script is hard-wired to `cuda`; `import cace` works in the `mlip-mpnn` Python with the clone on the path, which the script sets itself). The shipped checkpoint to compare with is `$S/cace-lr-fit/fit-4hdnnp-NaCl/best_model.pth` (78,242 bytes); the dimer checkpoints are `$S/cace-lr-fit/fit-lode/fit-lode-<class>-r5/model.pth` (classes AA, CA, CC, CP, PA, PP; `-sr` folders are the short-range fits). **There is no command that evaluates a shipped checkpoint and no command that turns the retrain into a gate input** (gap 4): CACE ships `cace.tasks.EvaluateTask(model_path=...)` but nobody has written the evaluation script, so G3 cannot be run to a PASS today. Do the clone and retrain only if Adithya asks; otherwise **REPORT** that G3 is blocked on gap 4.

### G4: RSA random charges and liquid NaCl, short range (SR) against long range (LR) at equal receptive field
Qualitative (decision of 2026-12-23): PASS when the long-range model has the lower force MAE than the short-range model on both data sets. RSA's published numbers are context only. The queue cannot run E2 sets yet (gap 2), so the four runs are direct commands (6 A cutoff and two message-passing layers: mace-torch 0.3.9 cannot save a model with one layer, so RSA's one-layer setting cannot be matched). MACE is the short-range model and `mace_rsa` the long-range one; `EP` is Adithya's epoch count.
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_20; do srun -p $GPU_PART --gres=gpu:1 -c 8 --mem 40G -t 2-00:00:00 $SING $S/mlip-mpnn.sif python3 -m baselines.trainers.mace_wrapper --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/sr --seed 0 --epochs EP --r-max 6 --num-interactions 2 --batch-size 4; done
```
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_20; do srun -p $GPU_PART --gres=gpu:1 -c 8 --mem 40G -t 2-00:00:00 $SING $S/mlip-mpnn.sif python3 -m baselines.trainers.mace_rsa --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/lr --seed 0 --epochs EP --r-max 6 --num-interactions 2 --batch-size 4; done
```
Evaluate (writes `metrics.json` next to each model):
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_20; do $SING $S/mlip-mpnn.sif python3 -m baselines.evaluation.run_eval --model mace --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/sr --out $S/gates/G4/$d/sr/metrics.json --seed 0; done
```
```bash
for d in random_charges_random_80_10_10 nacl_liquid_mlab_80_20; do $SING $S/mlip-mpnn.sif python3 -m baselines.slurm.addon_eval --model mace_rsa --data-dir $S/exports/$d --run-dir $S/gates/G4/$d/lr --out $S/gates/G4/$d/lr/metrics.json --seed 0; done
```
```bash
python3 -m baselines.repro.gate G4 --run-dir $S/gates/G4/random_charges_random_80_10_10 --out $S/gates/G4_random_charges.json
```
```bash
python3 -m baselines.repro.gate G4 --run-dir $S/gates/G4/nacl_liquid_mlab_80_20 --out $S/gates/G4_nacl.json
```
The gate interface names a single run directory, so these two commands assume the `sr` and `lr` folders under the given directory (open item 5: confirm after the merge). Expected PASS evidence: `lr` force MAE below `sr` force MAE in both reports. RSA's own values (random charges, NaCl, SR 175.1 and LR 141.9 meV/A for NaCl) are in `references.yaml` for context only.

### G5: 4G-HDNNP on the Ko et al. set (references unverified, so the gate refuses until Adithya compares them with the published table)
Needs `ko_c10_random_90_10` and `ko_ag3_random_90_10` (section 5.2). The wrapper trains on CPU by default (`--device`); a CUDA path for it is being added on a separate branch (open item 8): until it is merged, give the job CPUs, not a GPU.
```bash
srun -p $GPU_PART -c 16 --mem 64G -t 2-00:00:00 $SING $S/mlip-mpnn.sif python3 -m baselines.trainers.hdnnp4g_wrapper --data-dir $S/exports/ko_c10_random_90_10 --run-dir $S/gates/G5/hdnnp4g_c10_s0 --seed 0 --epochs EP
```
```bash
$SING $S/mlip-mpnn.sif python3 -m baselines.evaluation.run_eval --model hdnnp4g --data-dir $S/exports/ko_c10_random_90_10 --run-dir $S/gates/G5/hdnnp4g_c10_s0 --out $S/gates/G5/hdnnp4g_c10_s0/metrics.json --seed 0
```
```bash
python3 -m baselines.repro.gate G5 --run-dir $S/gates/G5/hdnnp4g_c10_s0 --reference-id G5-c10h2-4g-energy --out $S/gates/G5_c10.json
```
Repeat with `ko_ag3_random_90_10` and `hdnnp4g_ag3_s0`. Expected: the training finishes with `TRAIN_DONE` in the run directory and a `metrics.json` with test energy, force and charge errors; the paper's numbers (C10H2 4G: 0.463 meV/atom, 0.032 eV/A) are unverified. The paper's table is on DFT-optimized structures, not on our random 90/10 test split, so a quantitative comparison is only indicative (`docs/hdnnp4g.md`, section "G5 spec").

### G6: FreeSolv GAFF column recomputed, and one GNN under the MoleculeNet random split
Needs section 3.7. The GAFF numbers are recomputed from the file (no literature value); the GNN band is not set yet (reference unverified).
```bash
python3 -m baselines.slurm.campaign --phase phase4_e4_heads --models solvation_schnet --datasets freesolv --seeds 0 --epochs EP $COMMON
```
```bash
bash $O/submit_workers_phase4_e4_heads.sh
```
When the queue is idle:
```bash
python3 -m baselines.repro.gate G6 --run-dir $S/runs/phase4_e4_heads/solvation_schnet_freesolv_random_s0 --reference-id G6-gaff-recomputed --out $S/gates/G6_gaff.json
```
```bash
python3 -m baselines.repro.gate G6 --run-dir $S/runs/phase4_e4_heads/solvation_schnet_freesolv_random_s0 --reference-id G6-gnn-moleculenet-random --out $S/gates/G6_gnn.json
```
Expected: the first passes with the GAFF MAE and RMSE recomputed from `database.txt` over its 642 molecules; the second refuses until the band is set (report it).

### G7: the six baselines on QM9 and rMD17 after the refactor (regression smoke)
Starts from a base where QM9 exclusion, resume after a kill and the walltime signal have not been verified on this cluster (sections 3.2 and 6). No reference values are stored in `references.yaml` for G7 (open item 6): the comparison is against the earlier pilot logs.
```bash
python3 -m baselines.slurm.campaign --phase phase2_train_calibration --datasets rmd17 qm9 --pilot --epochs 1 --models mace nequip allegro schnet painn equiformerv2 $COMMON
```
```bash
bash $O/submit_workers_phase2_train_calibration.sh
```
Expected: 12 runs (six on rMD17 aspirin, six on QM9; seed 0). Then:
```bash
python3 -m baselines.slurm.check_outputs --phase phase2_train_calibration --datasets rmd17 qm9 --pilot --models mace nequip allegro schnet painn equiformerv2 --scratch-root $S --log-dir $O/logs $Q/logs
```
```bash
python3 -m baselines.repro.gate G7 --run-dir $S/runs/phase2_train_calibration/schnet_rmd17-aspirin_rmd17_split_0_val50_s0 --out $S/gates/G7_schnet_rmd17.json
```
Repeat the gate line for each of the 12 run directories. Expected: `[check] 12/12 jobs complete` and no regression in the report.

## 8. Tuning and cost estimate (opt-in, recommended)
Hyperparameters and epoch counts are placeholders. Tuning runs a short grid on one representative instance per data-set family (QM9, rMD17, MD22, ANI-1x, SPICE) and writes `<model>_<family>.json` files. It does not cover the E2 and E4 data sets (open item 10).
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
Add measured numbers with `--timing nequip:qm9=MIN_PER_EPOCH ...`. Add-on and standalone rows are placeholders marked with `*`. The estimate covers the E1 families only; there is none for E2 or E4 (open item 10). Then write the tuned settings:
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

### 9.1 E2 and E2k (first priority): BLOCKED
No command queues the E2 tasks: `campaign` has no E2 phase and the registry's `ExperimentTask.to_queue_task` has no caller (gap 2). Do not improvise a loop over `--dry-run --json`. When Adithya confirms the entry point exists, the order is E2g, E2c, E2d, E2a, E2b, E2e, E2f, E2k, the exports of section 5.2 must exist first, and `mlip-lorem` runs only if section 2's driver check passed. The E2 evaluation protocols (binding curve, SN2 generalization, dipeptide, learning curve, cutoff sweep) write `protocol_<name>.json` next to `metrics.json` through `experiments/protocols`, which also has no command (gap 3).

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
Expected: `# E3: ... 480 tasks [deferred: spec only, not scheduled]` (E5 prints 0 tasks). Do not queue them.

## 10. Aggregation and the results tarball
E1 tables:
```bash
python3 -m baselines.report.aggregate --runs-root $S/runs --out-dir $S/report --expected-seeds 5
```
Expected: `[aggregate] N run(s), ... wrote $S/report`; `head -n 40 $S/report/report.md` shows a macro table per family and a `Missing seeds` list. E2 and E4 tables and figures have no command-line entry point (gap 5); the Python one-liners are:
```bash
python3 -c "from baselines.report.schema_reader import read_records; from baselines.report.e2_tables import write_e2_reports; recs, problems = read_records('$S/runs'); print(len(recs), 'records;', len(problems), 'problems'); print(write_e2_reports(recs, '$S/report_e2'))"
```
Expected: the record count (0 until E2 protocol files exist), then `{'markdown': '$S/report_e2/e2_tables.md', 'latex': '.../e2_tables.tex', 'gaps': N}`; every table lists missing models and seeds as `MISSING`. E4 heads write `metrics.json` (not protocol files), so the E4 records are built from them:
```bash
python3 -c "import json,glob; from baselines.report.schema_reader import record_from_metrics_json as r; from baselines.report.e4_tables import write_e4_reports; recs=[r(p, 'E4', m['model'].removeprefix('solvation_'), m['seed'], m['dataset'], m['split_kind']) for p in glob.glob('$S/runs/phase4_e4_heads/*/metrics.json') for m in [json.load(open(p))]]; print(len(recs), 'records'); print(write_e4_reports(recs, '$S/report_e4'))"
```
Expected: the record count, then the paths of `e4_tables.md` and `e4_tables.tex` and the number of gaps; rows are SchNet, PaiNN, NequIP, Allegro, MACE, EquiformerV2 and the GAFF rows, with `MISSING` for every model or seed without a run (on the test box one 2-epoch SchNet run on FreeSolv random gave `1.01 (n=1/5)` kcal/mol test MAE in its cell).
Figures: `baselines.report.figures.binding_curve_figure`, `learning_curve_figure` and `cutoff_sweep_figure` take `(records, experiment_id, out_stem)` (not run: they need E2 protocol files).
Provenance and the archive. Every `metrics.json` carries a provenance block (git SHA, data checksum, config; the image digest only if the sidecar was bound, open item 7):
```bash
python3 -c "import json,glob; ps=glob.glob('$S/runs/*/*/metrics.json'); bad=[p for p in ps if not all(k in json.load(open(p)).get('provenance', {}) for k in ('git_sha','image_digest','data_checksum','config'))]; print(len(ps), 'metrics files;', len(bad), 'without a full provenance block')"
```
Expected: `N metrics files; 0 without a full provenance block`.
```bash
git -C $S/Eq-FSA log -1 --format='%H' > $S/git_sha.txt
```
```bash
cd $S && tar -czf results_$(date +%Y%m%d).tar.gz report report_e2 report_e4 gates image_digests.txt git_sha.txt tune_times.txt tuning
```
(Leave out any name in that list that does not exist yet; `tar` stops on a missing one.) The tarball holds the tables, gate reports, digests and the commit, not the checkpoints. The metrics files go in a second archive:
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
| 2 | No image has been built on this cluster; times and sizes of the six images are unknown; `mlip-lorem` needs a CUDA 13 driver | collaborator | section 2; **REPORT** the driver line and each build result |
| 3 | G1 "published recipe" (epochs, schedule, batch size for SchNet and PaiNN on QM9) is not coded; the wrappers run placeholder defaults | Adithya | give the recipe or accept the defaults for the gate |
| 4 | Gate tolerances are not set; unverified references cannot gate (G2 NequIP, all of G5, G6 GNN band); G7 has no reference values; G3 compares with the shipped checkpoint | Adithya | read the numbers the gates print and set the tolerances |
| 5 | The gate runner was written in parallel with this runbook: the document uses `python3 -m baselines.repro.gate <gate-id> --run-dir DIR [--reference-id ID] [--out report.json]` and `--selftest`; how G4 finds the short-range run is assumed (`sr` and `lr` folders under the run directory) | Adithya | recheck every gate command after the runner is merged |
| 6 | G7 reference values (the one-epoch pilot numbers) are not in `references.yaml` | Adithya | decide what "no regression" means |
| 7 | Queue-mode job scripts bind no `image_digest.txt` sidecar, so `provenance.image_digest` is the baked string `UNVERIFIED-BUILD`, not the digest | Adithya | the digests are in `$S/image_digests.txt` and the tarball (section 10); fix is gap 6 |
| 8 | 4G-HDNNP as a queue job class: resources and walltime are placeholders (`slurm/wave3.py`); the trainer computes on CPU (`--device cpu` default; a CUDA path is being added on its own branch); it needs per-atom reference charges, so only E2e sets run it. On the test box one epoch on `ko_c10_random_90_10` (8,115 frames) ran for over 25 minutes on 20 busy CPU cores | Adithya | time one gate run (G5) before queueing E2e |
| 9 | CACE: the commit used by cace-lr-fit is not recorded; its dependencies (`numpy<2`, `ase<=3.22.1`) were not checked against the images | collaborator | **REPORT** import errors when trying G3 |
| 10 | Tuning and the cost estimate cover the E1 families only; there is no estimate for E2 or E4 | Adithya | after the first E2 timings |
| 11 | E2h (phosphorene exfoliation) is dropped unless Adithya supplies the paper's source data; SN2 uses the whole data set including fragments and all halogens; G4 is qualitative | Adithya | nothing now |
| 12 | Licenses unknown or unverified: MD22, rMD17, the SPICE data record, fairchem, Ewald-MP code (Hippocratic 3.0, nothing copied), RSA paper text; Solv@TUM carries a CC BY-SA 4.0 `LICENSE` file but `references.yaml` says unknown; ORCA 6 and openCOSMO-RS (deferred) | Adithya | section 3.0 stop lines |
| 13 | SPICE and MD22 caps are provisional (`config/caps.yaml`); the cost of scoring 20,000 test frames per model is unmeasured; the SPICE file on the test box (37,485,904,252 bytes) is not the size of `SPICE-2.0.1.hdf5` (37,479,271,148) | Adithya | section 3.5 md5 check |
| 14 | Liquid NaCl: the registry names an 80/20 split, but the export gives 730 / 203 / 81 (train / val / test; the test set is carved from the training part) | Adithya | decide whether to keep it |
| 15 | Solv@TUM solvent holdout with seeds 3 and 4 picks the same test solvents (accepted; report it with E4) | Adithya | nothing now |
| 16 | The walltime signal and the Slurm requeue have never run (section 6b); resume of the add-ons and standalone models through the queue has not run (6c) | collaborator | section 6; **REPORT PASS/FAIL** |
| 17 | Same open items as `RUNBOOK_FULL.md` section 10 that still apply: per-partition limits, MACE energy weight, NequIP energy-only QM9 rescale, classical force fields on SPICE (not scheduled), Eq-FSA not in the benchmark yet | Adithya | nothing now |

## 13. Known gotchas
- figshare answers `wget`, `curl` and browser-like user agents with HTTP 403 or 202; Python's default `urllib` user agent works (section 3). GitHub raw files and Zenodo (`wget`, `urllib`) work.
- Never read `SPICE.hdf5` over a network file system (about 1 MB/s); copy it to local scratch first.
- The queue limits you to 4 submitted jobs; `campaign` never submits. A worker with an empty queue exits after 15 minutes, so add the next phase before the current one finishes.
- Run test files one at a time; `test_seeding.py` hangs on macOS and the retired tier adapter tests are not scheduled.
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
- Each shell on the test box was fresh: if you use `tmux` on the cluster, paste the variable block of the top of this file into every new pane.

## 14. What was tried on the test box
`yes` = run as written on the box with real code and the real files; `partially` = run with a substitute named in the note; `no` = could not run, reason given. The box has one A100, a fake Slurm (`sbatch`, `squeue`, `scancel`; no `srun`, `scontrol`, `sacctmgr`, `sinfo`, `quota`) and a stand-in for `apptainer` that runs the command in a per-image Python environment. The repo under test was this branch at commit `7eea819` plus this document.

| Section | Command | Tried on box | Note |
|---|---|---|---|
| 0 | `python3 --version`, `git --version`, `wget`, `unzip`, `tmux` present | yes | Python 3.10.12, git 2.34.1 |
| 0 | `sacctmgr`, `sinfo`, `squeue`, `scontrol`, `quota`, `nvidia-smi` on a real cluster | no | the box has no Slurm daemon (fake `squeue` only); `nvidia-smi` header and `torch.cuda` checked (CUDA 13.0 driver) |
| 1 | `git bundle list-heads`, `git clone` from the bundle, `git checkout`, `git log -1` | yes | bundle of this branch; the branch name in the document is `new/longrange` |
| 1 | `git clone` from GitHub | no | not tried; the box used a bundle |
| 2 | `build_and_verify.sh` (six `apptainer build` runs) | no | the box has no apptainer; riskiest steps (torch-scatter source build, conda solve) are untried |
| 2 | image digest loop over `*.sif.sha256` | yes | on dummy sidecar files |
| 2 | lorem driver check | partially | `nvidia-smi` and `torch.cuda.is_available()` in the lorem environment (13.0); not inside an image |
| 3 | fetch blocks of QM9, uncharacterized.txt, ANI-1x, MD22, SPICE | partially | sizes confirmed by HEAD requests; QM9 and the file list parse (3054) done earlier on the box; the full ANI-1x, MD22 and SPICE downloads were not repeated |
| 3 | fetch blocks of every E2 data set (dimers, SN2, random charges, NaCl, Ko sets, water, dipeptides) | yes | all checksums `OK` in a scratch folder (SN2 through urllib, Ko sets unzipped) |
| 3 | FreeSolv and Solv@TUM (clone at the pinned commit, both checksums) | yes | |
| 3 | manifest check one-liner | partially | prints `bad:` for `e2c_random_charge` because that file is in another place on the box; the command itself ran |
| 4 | per-image unit test loops | partially | every test file that was run passed (counts in the report); `mlip-classical` has no environment on the box, so `test_classical` was not run; with the box's stand-in for apptainer the lode loop printed `no tests ran` (a stand-in limitation: it needs the lode environment first on PATH); the real image is untried |
| 5 | `campaign --phase phase1_export` and worker run (rMD17) | yes | 10 tasks done, `check_outputs` 10/10 |
| 5 | exports of qm9, md22, ani1x, spice | no | rMD17 only; the export code is covered by unit tests |
| 5.2 | E2 exporters (all 16 names) | yes | counts match the list in the section |
| 6 | queue render of the safety test; worker run | yes | earlier session, hard kill and resume of MACE, NequIP, Allegro, EquiformerV2, SchNet, PaiNN (results in `RUNBOOK_FULL.md` 5a) |
| 6 | walltime signal test and `scontrol requeue` | no | the box has no `scontrol`; the log line `requeue failed ... use slurm.refill` was seen |
| 6 | safety test for add-ons and standalone models | no | |
| 7 | gate selftest and all gates | no | the gate runner is not merged, so no gate was evaluated |
| 7 | G5 training and evaluation commands (4G-HDNNP, Ko C10, 2% of the training set, 1 epoch, CPU) | yes | train 431 s and evaluation 37 s, both exit 0; a full epoch on the 8,115 frames was not finished (see open item 8) |
| 7 | G4 training and evaluation commands (MACE and MACE-RSA, random charges) | yes | 1 epoch on 20% of the training set, batch size 4, 2 layers: SR run 65 s and LR run 74 s plus evaluations; the first try failed twice (1 layer cannot be saved; batch 32 of 128-atom frames ran out of 40 GB) and the runbook now says 2 layers and batch size 4 |
| 7 | G3 | no | blocked, gap 4; `import cace` and the cace-lr-fit clone worked |
| 8 | `campaign --phase phase1b_tune` render, `estimate`, `tuning` | yes | render and `estimate` and `tuning` with no runs; no tuning runs |
| 9 | `experiments.run --list`, dry-run of every id | yes | |
| 9 | campaign renders for E4, E1 (rMD17, QM9, MD22, ANI-1x, SPICE) | yes | task counts match the section; none of these were run to completion except a 1-epoch SchNet and PaiNN on rMD17 and one E4 head |
| 9.1 | E2 and E2k production | no | blocked, gap 2 |
| 9.2 | E4 head run (SchNet, FreeSolv, 2 epochs) | yes | 75 s per split |
| 10 | `aggregate`, provenance check, tarball and metrics archive, E4 table one-liner, E2 table one-liner | yes | the E2 table had 0 records (105 gaps) |
| 11 | `reclaim`, `retry-failed`, `refill --once` | yes | |
| 11 | CUDA out-of-memory advice (`--extra-adapter-args`) | no | not provoked |

Section 15 follows with the gaps.


## 15. Gaps: steps this runbook needs that the code has no command for
Nothing here was written or worked around; each line names the module and function that would need an entry point.
| # | Step | Where the entry point is missing | What is missing |
|---|---|---|---|
| 1 | Export of the E2 data sets from the command line (section 5.2 uses Python one-liners) | `baselines/export/longrange_export.py`: `export_dimers`, `export_sn2`, `export_random_charges`, `export_nacl`, `export_ko_c10`, `export_ko_ag3`, `export_ko_nacl`, `export_ko_aumgo`, `export_water`, `export_water_rpbe`, `export_dipeptides_spice` | a `main` that takes the registry dataset name (`DatasetSpec.name`) and writes `$S/exports/<name>`, ideally as a `campaign` export phase so the queue builds them |
| 2 | Queueing E2, E2k (and E3, E5) tasks: section 9.1 is blocked | `baselines/slurm/campaign.py` (a phase for the registry ids) calling `baselines/experiments/registry.py`: `expand`, `ExperimentTask.to_queue_task`; script text from `baselines/slurm/launch.py`: `train_commands` | `campaign --datasets` knows only qm9, rmd17, md22, spice, ani1x, freesolv, solvtum, combined; no code turns an `ExperimentTask` (with `extra_args` such as `--train-fraction` and `--r-max`) into a job script, and `experiments.run` accepts `--dry-run` only |
| 3 | Running the E2 evaluation protocols after training (binding curve, SN2 generalization, dipeptide, learning curve, cutoff sweep) | `baselines/experiments/protocols/` (`binding_curve`, `sn2_generalization`, `dipeptide_test`, `learning_curve`, `cutoff_sweep`, `write_result`) | a command that reads a run's predictions and writes `protocol_<name>.json` next to `metrics.json` |
| 4 | G3: evaluate the shipped cace-lr-fit checkpoint and retrain-versus-shipped comparison | `baselines/repro` (gate runner and checks) and CACE's `cace.tasks.EvaluateTask` | a script that loads `best_model.pth` or `model.pth`, scores the cace-lr-fit test split and writes a `metrics.json` the gate can read; the shipped fit scripts also expect a different folder layout (`../cace`, `../NaCl.xyz`), see G3 |
| 5 | E2 and E4 tables and figures from the command line (section 10 uses Python one-liners) | `baselines/report/e2_tables.py: write_e2_reports`, `baselines/report/e4_tables.py: write_e4_reports`, `baselines/report/schema_reader.py: read_records` and `record_from_metrics_json`, `baselines/report/figures.py: binding_curve_figure`, `learning_curve_figure`, `cutoff_sweep_figure` | a `main` with `--runs-root` and `--out-dir`; E4 records must be built from `metrics.json` file by file (one call each) |
| 6 | Image digests in queue-mode jobs | `baselines/slurm/launch.py` and the queue-mode script writer in `baselines/slurm/campaign.py` (`render_sbatch` has `digest_sidecar`; the queue-mode `sing()` binds none) | bind `<image>.sif.sha256` to `/opt/image_digest.txt` so `provenance.image_digest` is the real digest |
| 7 | Smoke test of `mlip-lode` and `mlip-lorem` | `baselines/slurm/launch.py: SMOKE_IMAGES` | the two images are missing from `phase0_smoke` (their import checks exist in `_SMOKE_IMPORTS`) |
| 8 | Run one instance of a data set (as in `check_outputs --only`) | `baselines/slurm/campaign.py` | `campaign` has `--pilot` and `--exclude` but no `--only` |
| 9 | Estimate and tuning for E2 and E4 | `baselines/slurm/estimate.py`, `baselines/slurm/tuning.py`, `baselines/slurm/campaign.py: phase1b_tune` | cover only the five E1 families |
