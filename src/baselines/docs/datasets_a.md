# datasets_a

Loaders for the E2 sets dimers (E2a), liquid NaCl (E2d), bulk water (E2f) and SPICE dipeptides (E2g); the phosphorene loader is kept but unused (E2h is dropped). Each returns `Labeled` (a contract `Batch` with total charge, energies in eV, forces in eV/A) per split, and checks sha256 and frame count against `data/manifests/e2_longrange.json`.

| Function | Location | Implements |
|---|---|---|
| `dimer_charge` | `dimers.py:18` | total charge = chargeA + chargeB |
| `load_dimers` | `dimers.py:22` | E2a fixed train/test files for id 0,2,3,4,5,6 |
| `class_indices` | `dimers.py:49` | frame indices per monomer class (CC, CA, ...) |
| `data_root` | `water.py:41` | `$EQFSA_DATA_ROOT` or `$HOME/scratch/data` |
| `load_manifest` | `water.py:45` | manifest entries keyed by relative path |
| `file_sha256` | `water.py:49` | chunked sha256 of a file |
| `checked_path` | `water.py:57` | path plus manifest entry, sha256 verified |
| `check_frame_count` | `water.py:65` | read frame count equals manifest frames |
| `labels_of` | `water.py:70` | energy and forces from `energy`, `forces` or `force` |
| `structure_from_atoms` | `water.py:79` | ASE frame to a `collate` dict, cell as columns |
| `read_xyz` | `water.py:88` | extended-XYZ file to structure dicts |
| `to_labeled` | `water.py:94` | structure dicts to `Labeled` |
| `split_indices` | `water.py:101` | seeded train/val/test index split |
| `split_labeled` | `water.py:107` | non-empty splits as `Labeled` |
| `load_water` | `water.py:111` | E2f revPBE0-D3 water, 1593 frames |
| `load_water_rpbe` | `water.py:119` | E2f RPBE-D3 water, 654 frames, seeded 50-frame test |
| `load_phosphorene` | `water.py:124` | frames with config_type phosphorene (E2h, dropped; not registered) |
| `pair_of` | `spice_dipeptides.py:35` | residue pair of a SPICE group name |
| `mbis_total_charge` | `spice_dipeptides.py:44` | round of the summed MBIS charges |
| `read_spice_pairs` | `spice_dipeptides.py:53` | formation energy, gradient, conformations from SPICE.hdf5 |
| `load_dipeptides_spice` | `spice_dipeptides.py:79` | E2g glu-arg test, 10 percent validation |
| `xyz_charge` | `spice_dipeptides.py:90` | round of summed `mbi_charges` |
| `load_dipeptides_xyz` | `spice_dipeptides.py:94` | cace-lr-fit 495/55/50 cross-check split |
| `parse_config` | `vasp_mlab.py:38` | one ML_AB configuration to a structure dict |
| `read_mlab` | `vasp_mlab.py:59` | all configurations of an ML_AB file |
| `write_extxyz` | `vasp_mlab.py:66` | structure dicts to extended-XYZ |
| `load_nacl` | `vasp_mlab.py:80` | E2d split 80/10/10 by `MLAB_SPLIT`: 811 / 101 / 102 of 1,014 configurations (decided 2026-12-24) |
| `main` | `vasp_mlab.py:88` | converter CLI: ML_AB path, extxyz path |
