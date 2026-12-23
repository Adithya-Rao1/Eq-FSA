# export_cell

Extended-XYZ export that carries the lattice, pbc and total charge of every frame, so periodic E2 sets are not trained as molecules. Frame dicts use ASE's convention (cell rows = lattice vectors); loaders and the contract `Batch` store columns, and the exporters transpose.

| Function | Location | Implements |
|---|---|---|
| `format_frame` | extxyz.py:54 | one frame; `Lattice` and `pbc` written only when a cell is given, legacy header otherwise |
| `write_extxyz` | extxyz.py:84 | frame dicts with optional `cell`, `pbc`, `charge`, `tags` |
| `read_extxyz` | extxyz.py:96 | ASE read; cell and pbc come back on the `Atoms` |
| `frame_charge` | extxyz.py:102 | `total_charge`, 0 when absent |
| `frame_is_periodic` | extxyz.py:106 | any pbc flag set |
| `sha256_file` | record.py:11 | file digest stored in split.json |
| `new_seen` | record.py:19 | accumulator for elements, compositions, charges, periodicity |
| `track` | record.py:23 | updates the accumulator from one frame |
| `finish_record` | record.py:33 | species, fixed_composition, periodic, charge_states in split.json |
| `labeled_frames` | longrange_export.py:25 | `Labeled` batch to frame dicts (column cell to rows, zero cell means molecule) |
| `complete_splits` | longrange_export.py:52 | carves a missing val or test split from train |
| `write_splits` | longrange_export.py:63 | train/val/test extxyz plus split.json |
| `export_dimers` | longrange_export.py:88 | E2a |
| `export_water` | longrange_export.py:94 | E2f |
| `export_water_rpbe` | longrange_export.py:100 | E2f RPBE-D3 |
| `export_nacl` | longrange_export.py:106 | E2d |
| `export_dipeptides_spice` | longrange_export.py:112 | E2g from the SPICE file |
| `export_dipeptides_xyz` | longrange_export.py:118 | E2g cross-check xyz |
| `export_random_charges` | longrange_export.py:124 | E2c |
| `export_sn2` | longrange_export.py:137 | E2b with the dissimilar split |
