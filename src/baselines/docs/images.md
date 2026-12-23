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

## Built images (2026-12-23)

| Image | Base | Size (bytes) | Build time | sha256 |
|---|---|---|---|---|
| mlip-classical | condaforge/miniforge3:24.9.2-0 | 1,459,351,552 | 538 s | f08a531dc4040c1fbcfe8f37ad951d391e093a5c5469ad54396b6f490cdd92b7 |
| mlip-lode | python:3.10-slim-bookworm | 3,245,424,640 | 352 s | 8a8dae4723ff168db6f4394e148d0483b1eab274678490d2ec253dde674ffa6c |
| mlip-lorem | python:3.12-slim-bookworm | 3,283,030,016 | 344 s | e4c0e25d97fff3e90c996efbebfc53c25f508ef21985c381eceb6336653c19ac |

Each `.sif.sha256` sidecar holds the bare hex digest; a job binds it over `/opt/image_digest.txt`. Total 7,987,806,208 bytes (7.4 GiB).

## Not built: NGC-based images

`mlip-legacy`, `mlip-mpnn` and `mlip-transformer` start from `nvcr.io/nvidia/pytorch:24.08-py3`, which is under the NVIDIA Deep Learning Container License. Section 4c forbids distributing the container as a stand-alone product; section 1c allows a derived container that includes the entire container plus other software, subject to section 2 (material additional functionality, terms at least as protective as the NVIDIA license, notify NVIDIA of non-compliant distribution). Whether a baseline image meets that is not clear, so none of the three was built.

## Verified versions

All checks ran with `--no-home --cleanenv`; without them the host `~/.local` site-packages leak into the container (numpy 1.26.4, mace-torch, nequip showed up in `mlip-lode`).

| Image | Python | torch | cuda_available | Pins in the .def |
|---|---|---|---|---|
| mlip-classical | 3.11.18 | 2.5.1 (conda, CPU, unused) | False | openmm 8.6.1, openff-toolkit 0.18.0, openmmforcefields 0.16.0, ase 3.29.0 match; ambertools 26.0, rdkit 2026.09.3 unpinned |
| mlip-lode | 3.10.22 | 2.5.0+cu124 | True (CUDA 12.4) | all pins match |
| mlip-lorem | 3.12.16 | 2.14.1 (CUDA 13.0) | True | all pins match |

The smoke commands of `launch.smoke_commands` exit 0 in all three.

## Base images and licenses

| Component | License as found | Redistribution of a built .sif |
|---|---|---|
| condaforge/miniforge3 (Ubuntu layers, Miniforge, conda-forge packages) | Miniforge BSD-3-Clause; AmberTools and other packages carry their own open licenses | Permitted; GPL parts need source on request |
| python:3.x-slim-bookworm | PSF license plus Debian packages; the Docker Hub page says users must check the licenses of the bundled software | Permitted |
| NVIDIA CUDA runtime libraries pulled in by the torch wheels (`nvidia-*`) | CUDA Toolkit EULA, Attachment A lists distributable libraries; needs material additional functionality and consistent terms | Conditional: Adithya decides before the images go to the collaborator |
| nvcr.io/nvidia/pytorch:24.08-py3 | NVIDIA Deep Learning Container License | Not clearly permitted: not built |
