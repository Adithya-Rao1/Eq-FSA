# Container images

Build, versions, sizes, digests and redistribution status of the six `mlip-*` images. Built rootless on the Lambda box with Apptainer 1.6.0 (BSD-3-Clause, unprivileged install under `~/eqfsa/apptainer`).

## Build

Install Apptainer without root (needs `rpm2cpio`; the box has none, a 20-line Python stand-in worked):
```bash
bash install-unprivileged.sh ~/eqfsa/apptainer
```
Build one image, rootless (`NO_SUDO=1` skips the passwordless-sudo branch of the script):
```bash
NO_SUDO=1 SINGULARITY_BIN=$HOME/eqfsa/apptainer/bin/apptainer OUT_DIR=$HOME/eqfsa/images SCRATCH_ROOT=$HOME/eqfsa/imgbuild bash containers/build_and_verify.sh mlip-lode
```
`--fakeroot` and plain user-namespace builds both work on the box (subuid ranges exist, `newuidmap` is setuid).

Run the checks from a directory outside `$HOME` (Apptainer binds the working directory, which brings `~/.local` back in):
```bash
cd $SCRATCH_ROOT && apptainer exec --nv --no-home --cleanenv <image>.sif python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

## Built images (2026-12-24)

| Image | Base | Size (bytes) | Build time | sha256 |
|---|---|---|---|---|
| mlip-classical | condaforge/miniforge3:24.9.2-0 | 1,459,351,552 | 538 s | f08a531dc4040c1fbcfe8f37ad951d391e093a5c5469ad54396b6f490cdd92b7 |
| mlip-legacy | python:3.10-slim-bookworm | 3,260,145,664 | 175 s | b3ee8c041d1705c67f9cb846d32fc54b3666ae23b4e63c7d62ec34bbce515c9c |
| mlip-lode | python:3.10-slim-bookworm | 3,245,424,640 | 352 s | 8a8dae4723ff168db6f4394e148d0483b1eab274678490d2ec253dde674ffa6c |
| mlip-lorem | python:3.12-slim-bookworm | 3,283,030,016 | 344 s | e4c0e25d97fff3e90c996efbebfc53c25f508ef21985c381eceb6336653c19ac |
| mlip-mpnn | python:3.10-slim-bookworm | 3,252,518,912 | 171 s | 005faa13cadedc657589ac9f824431989fd13130129e5c8021345b6ce769a774 |
| mlip-transformer | python:3.10-slim-bookworm | 3,414,654,976 | 213 s | 4e0504db19f9967f011042d714d7763998ab867630795afc6affaa8be07c4c21 |

Build time covers build, hashing and the import smoke test of `build_and_verify.sh`. Each `.sif.sha256` sidecar holds the bare hex digest; a job binds it over `/opt/image_digest.txt`. Total 17,915,125,760 bytes (16.7 GiB). `mlip-legacy`, `mlip-mpnn` and `mlip-transformer` are built on `python:3.10-slim-bookworm` with `torch==2.5.0+cu124` wheels (the NGC base they used before is gone); `mlip-transformer` takes torch-scatter 2.1.2, torch-sparse 0.6.18 and torch-cluster 1.6.3 from the PyG prebuilt wheel index for torch 2.5.0+cu124 instead of a source build.

## Verified versions

All checks ran with `--no-home --cleanenv` from a directory outside `$HOME`, on an A100 through `--nv`, with the repo bound at `/repo` and `PYTHONPATH=/repo`.

| Image | Python | torch | cuda_available | Pins in the .def |
|---|---|---|---|---|
| mlip-classical | 3.11.18 | 2.5.1 (conda, CPU, unused) | False | openmm 8.6.1, openff-toolkit 0.18.0, openmmforcefields 0.16.0, ase 3.29.0 match; ambertools 26.0, rdkit 2026.09.3 unpinned |
| mlip-legacy | 3.10.22 | 2.5.0+cu124 | True | all pins match |
| mlip-lode | 3.10.22 | 2.5.0+cu124 | True (CUDA 12.4) | all pins match |
| mlip-lorem | 3.12.16 | 2.14.1+cu130 | True | all pins match |
| mlip-mpnn | 3.10.22 | 2.5.0+cu124 | True | all pins match; allegro installed from the v0.3.0 tag tarball (same commit 0cb3ec8 the box venv uses) |
| mlip-transformer | 3.10.22 | 2.5.0+cu124 | True | all pins match |

Full `pip freeze` of each new image against its box venv: identical except MarkupSafe 3.0.4 (venv 3.0.3) and packaging 26.3 (venv 26.4) in all three, plus plotly 7.3.0 (venv 7.2.0) in `mlip-transformer`; none is pinned in a .def.

Imports and a tiny real GPU pass per image:

| Image | Import smoke (`launch.smoke_commands` plus library imports) | Real compute |
|---|---|---|
| mlip-legacy | schnetpack, baselines.trainers.schnetpack_wrapper, h5py, rdkit, pytest | SchNet 2-interaction forward and backward on H2O on GPU, finite |
| mlip-mpnn | nequip, allegro, mace, baselines nequip and mace wrappers, export_splits | MACE (2 interactions) energy and forces on H2O on GPU, finite |
| mlip-transformer | fairchem.core, baselines.trainers.fairchem_wrapper, torch_geometric, torch_scatter, torch_sparse, torch_cluster | torch_scatter, torch_cluster radius_graph and torch_sparse on GPU with backward; EquiformerV2Backbone imports |
| mlip-lode | featomic.torch, torchpme, metatensor.torch, metatomic.torch, lode wrapper | torch-pme Ewald energy and gradient on GPU, finite |
| mlip-lorem | metatrain lorem, torchpme, metatomic_ase, lorem wrapper | forward passes; backward passes in a recheck, see below |
| mlip-classical | openmm, openff.toolkit, openmmforcefields, rdkit, ase, baselines.classical.run | AM1-BCC charges for ethanol (antechamber, sqm) |

`mlip-lorem` backward pass: one earlier check failed with `Failed to find C compiler` (torch 2.14 routes some backward kernels through Triton). A recheck with `--nv --no-home --cleanenv` did not reproduce it: a `torch.compile` backward and a torch-pme Ewald backward both passed in the image without gcc. With `--no-home` torch cannot create its kernel and Inductor cache under the read-only home, so set `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to a writable path. If the first real LOREM job reports the compiler error, add `gcc` and `libc6-dev` to `mlip-lorem.def` and rebuild.

`test_image_digest_real.py` with `EQFSA_REAL_SIF` set to `mlip-transformer.sif` and to `mlip-legacy.sif`: 5 passed each (the container prints the sidecar digest, not `UNVERIFIED-BUILD`).

## Redistribution

Read from the license files inside the images (`*.dist-info/License.txt` of the NVIDIA wheels) and the online CUDA Toolkit EULA (docs.nvidia.com/cuda/eula); this is a technical reading, not legal advice.

| Component | License as found | Handing the image to a collaborator |
|---|---|---|
| python:3.x-slim-bookworm | PSF license plus Debian packages (GPL, LGPL and others) | Permitted; source for GPL parts available from Debian |
| condaforge/miniforge3 and conda-forge packages | Miniforge BSD-3-Clause; AmberTools parts GPL v2/v3 and LGPL, OpenFF force fields CC-BY-4.0 | Permitted; GPL source on request, keep attribution |
| PyTorch 2.5.0 and 2.14.1, torch-geometric, PyG extension wheels, fairchem-core, mace-torch, nequip, allegro, schnetpack, e3nn, featomic, metatensor, metatomic, metatrain, torch-pme, rdkit, h5py, numpy, scipy, pytest, triton (code) | BSD-3-Clause, MIT or Apache-2.0 | Permitted with license notices kept (they stay in the image) |
| ase, matscipy | LGPL-2.1-or-later | Permitted; unmodified, source public |
| python_hostlist (`mlip-mpnn`) | GPL-2.0-or-later | Permitted; source public |
| lmdb (`mlip-transformer`), certifi, orjson, tqdm | OpenLDAP 2.8, MPL-2.0 | Permitted |
| NVIDIA CUDA 12.4 libraries in the torch wheels: cuBLAS, cuFFT, cuRAND, cuSOLVER, cuSPARSE, cudart, NVRTC, CUPTI, NVTX, nvJitLink | CUDA Toolkit EULA; all are in Attachment A (distributable) | Conditional, see below |
| cuDNN 9.1 / 9.24 | NVIDIA SDK license, its own supplement: the runtime `.so` and `.h` are distributable | Conditional, see below |
| NCCL 2.21.5 / 2.30.7 | BSD-3-Clause | Permitted |
| nvidia-nvtx 13.0 (`mlip-lorem`) | Apache-2.0 | Permitted |
| cuFile (`mlip-lorem`) | CUDA Toolkit EULA; Attachment A lists libcufile in the online text | Conditional |
| triton wheel: `ptxas`, `cuobjdump`, `nvdisasm` | NVIDIA developer tools; not listed in Attachment A, and EULA 1.1.2(4) makes unlisted developer tools internal-use only | Undetermined |
| nvSHMEM, cuSPARSELt (`mlip-lorem`) | Ship under the NVIDIA proprietary license text; neither is in Attachment A | Undetermined |

Conditions of the CUDA EULA section 1.1.2 for the listed libraries: the application must have material additional functionality beyond the NVIDIA libraries, the libraries may only be accessed by that application, the distribution terms must be consistent with the EULA (no sublicensing, no reverse engineering), the license files stay with the libraries, and NVIDIA is notified of any known non-compliant distribution. A research image whose payload is PyTorch plus the MLIP stack meets the first two; the libraries are the same ones every PyTorch wheel pulls in. The bundled EULA text predates nvJitLink and cuFile (the online text lists both).

Per image:

| Image | Verdict |
|---|---|
| mlip-classical | May be handed over (no NVIDIA components; GPL parts need source on request) |
| mlip-legacy, mlip-mpnn, mlip-transformer, mlip-lode | May be handed to a named collaborator under the EULA conditions above, without publishing; open item: Triton's bundled `ptxas`, `cuobjdump`, `nvdisasm` (internal-use-only developer tools by the EULA unless the Triton wheel carries its own grant, which was not found) |
| mlip-lorem | Same, plus open items nvSHMEM and cuSPARSELt |

Nothing found forbids passing the images on, but the undetermined items are Adithya's call before sending; questions go to nvidia-compute-license-questions@nvidia.com (address from the EULA). No model weights are baked into any image.

## Download

Run on the Mac, not the box (replace `<key>` and `<host>`):
```bash
scp -i <key> 'ubuntu@<host>:eqfsa/images/mlip-*.sif*' <dest>/
```
Check on arrival:
```bash
cd <dest> && for f in mlip-*.sif; do [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$(cat "$f.sha256")" ] && echo "$f ok"; done
```
