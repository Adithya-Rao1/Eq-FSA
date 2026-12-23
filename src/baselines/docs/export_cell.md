# export_cell

Extended-XYZ export that carries the lattice, pbc and total charge of every frame, so periodic E2 sets are not trained as molecules. Frame dicts use ASE's convention (cell rows = lattice vectors); loaders and the contract `Batch` store columns, and the exporters transpose.

| Function | Location | Implements |
|---|---|---|
| `format_frame` | extxyz.py:55 | one frame; `Lattice` and `pbc` written only when a cell is given, `REF_charges` (per-atom reference charges, e) only when `charges` is given, legacy header otherwise |
| `write_extxyz` | extxyz.py:92 | frame dicts with optional `cell`, `pbc`, `charge`, `charges`, `tags` |
| `read_extxyz` | extxyz.py:104 | ASE read; cell and pbc come back on the `Atoms` |
| `frame_charge` | extxyz.py:110 | `total_charge`, 0 when absent |
| `frame_is_periodic` | extxyz.py:114 | any pbc flag set |
| `sha256_file` | record.py:11 | file digest stored in split.json |
| `new_seen` | record.py:19 | accumulator for elements, compositions, charges, periodicity |
| `track` | record.py:23 | updates the accumulator from one frame |
| `finish_record` | record.py:33 | species, fixed_composition, periodic, charge_states in split.json |
| `labeled_frames` | longrange_export.py:25 | `Labeled` batch to frame dicts (column cell to rows, zero cell means molecule) |
| `complete_splits` | longrange_export.py:55 | carves a missing val or test split from train |
| `write_splits` | longrange_export.py:66 | train/val/test extxyz plus split.json |
| `export_dimers` | longrange_export.py:93 | E2a |
| `export_water` | longrange_export.py:99 | E2f |
| `export_water_rpbe` | longrange_export.py:105 | E2f RPBE-D3 |
| `export_nacl` | longrange_export.py:111 | E2d |
| `export_dipeptides_spice` | longrange_export.py:117 | E2g from the SPICE file |
| `export_dipeptides_xyz` | longrange_export.py:123 | E2g cross-check xyz |
| `export_random_charges` | longrange_export.py:129 | E2c |
| `export_sn2` | longrange_export.py:142 | E2b with the dissimilar split |
| `export_ko` | longrange_export.py:158 | E2e set by registry name, seeded 90/10 split, validation carved from train |
| `export_ko_c10` | longrange_export.py:165 | E2e `ko_c10` |
| `export_ko_ag3` | longrange_export.py:169 | E2e `ko_ag3` |
| `export_ko_nacl` | longrange_export.py:173 | E2e `ko_nacl` |
| `export_ko_aumgo` | longrange_export.py:177 | E2e `ko_aumgo` |
| `atom_charges` | ko_sets.py:39 | per-atom reference charges of a frame (`charge` is read through ASE's calculator result `charges`) |
| `total_charge` | ko_sets.py:48 | total charge: header `tot_charge`, composition, or rounded charge sum, always checked against the charge sum |
| `read_ko` | ko_sets.py:65 | one Ko file to structure dicts with `charges` |
| `split_ko` | ko_sets.py:77 | seeded random split, test fraction 0.1 |
| `load_ko` | ko_sets.py:88 | checked path, frame count, split |
| `load_ko_c10` | ko_sets.py:97 | `both.xyz` |
| `load_ko_ag3` | ko_sets.py:101 | `Ag-cluster.xyz` |
| `load_ko_nacl` | ko_sets.py:105 | `NaCl.xyz` |
| `load_ko_aumgo` | ko_sets.py:109 | `Au-MgO-Al.xyz` |
| `check_fraction` | train_fraction.py:18 | fraction in (0, 1] |
| `fraction_arg` | train_fraction.py:24 | argparse type of `--train-fraction` |
| `add_argument` | train_fraction.py:31 | registers `--train-fraction` on a wrapper parser |
| `subset_size` | train_fraction.py:36 | ceil(fraction * n), at least 1 |
| `subset_indices` | train_fraction.py:41 | seeded permutation prefix, sorted; nested across fractions for one seed |
| `write_subset_xyz` | train_fraction.py:48 | copies the selected extxyz frames text for text |
| `prepare_data_dir` | train_fraction.py:75 | `<run_dir>/train_subset`: subset train.xyz, links to val and test, its own split.json; the export is untouched |
| `record_fields` | train_fraction.py:104 | fraction, seed, n_train for wrapper.json (empty at fraction 1) |

## Per-atom charges

An export frame may carry `charges` (per-atom reference charges, e); they are written as the extxyz array `REF_charges`, which is what `hdnnp4g_wrapper` reads (`--charge-key default`), and `split.json` then has `keys.charges`. Exports without charges are byte-identical to before.

## E2e Ko et al. sets (`ko_c10`, `ko_ag3`, `ko_nacl`, `ko_aumgo`)

Files from cace-lr-fit c009da6 (`fit-4hdnnp-*`), energies in eV and forces in eV/A (the repository's fit notebook labels its plots eV and eV/A). Charge arrays: `initial_charges` (carbon chain, Ag3), `charge` (NaCl, Au-MgO-Al). Total charge: header `tot_charge` for Ag3; derived from the composition for the carbon chain (C10H2 is 0, C10H3 is +1, which has no header key); the rounded charge sum for NaCl (+1) and Au-MgO-Al (0). Every value is checked against the reference charge sum (measured worst deviation 5.4e-7 e). Cell and pbc are kept as in the file: the three cluster sets carry a box with pbc F F F, Au-MgO-Al is periodic. The split is a seeded random 10% test (`ExportConfig.test_fraction`, seed `ExportConfig.seed`) and a validation set carved from train (the paper has none). cace-lr-fit uses `valid_fraction=0.1, seed=1` on the whole file instead; we do not reproduce that split.

## Train fraction

`--train-fraction F` (default 1.0) on every training wrapper trains on `ceil(F * n)` frames of the exported train split (a seeded permutation prefix, so one seed gives nested subsets across fractions and different seeds give different subsets). The subset is written under `<run_dir>/train_subset` and the trainer is pointed at it; the export is not changed, val and test stay whole, and evaluation reads the original export. A restarted run rebuilds the identical subset. `wrapper.json` (where a wrapper writes one) and `<run_dir>/train_fraction.json` carry `train_fraction`, `seed`, `n_train`, `n_train_source`; at fraction 1 nothing is written or changed.
