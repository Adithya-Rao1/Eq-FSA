# datasets_e

Split algorithms for the E4 solvation sets (FreeSolv, Solv@TUM, combined) over the existing `stage_1/experiments` loaders, and the error of FreeSolv's bundled GAFF column. Splits are 80/10/10 with seeds 0-4; the seed changes the split.

| Function | Location | Implements |
|---|---|---|
| `split_sizes` | `datasets/freesolv_splits.py:26` | n_val = n_test = round(0.1 n), train is the rest |
| `random_split` | `datasets/freesolv_splits.py:33` | seeded shuffle of indices (FreeSolv random, Solv@TUM random pairs) |
| `murcko_scaffold` | `datasets/freesolv_splits.py:40` | Bemis-Murcko scaffold SMILES, chirality ignored |
| `scaffold_split` | `datasets/freesolv_splits.py:46` | whole scaffold groups; groups above half of val/test size go to train, the rest are shuffled into test, val, train |
| `freesolv_split` | `datasets/freesolv_splits.py:69` | dispatch on `random` or `scaffold` |
| `load_freesolv_split` | `datasets/freesolv_splits.py:77` | reads database.txt through `load_freesolv_dataset` and splits it |
| `canonical_smiles` | `datasets/solvtum_splits.py:17` | RDKit canonical SMILES, the key for solutes and solvents |
| `solute_extrapolation_split` | `datasets/solvtum_splits.py:30` | held-out solutes: unique solutes split 80/10/10, pairs follow their solute |
| `farthest_point_sample` | `datasets/solvtum_splits.py:38` | greedy max-min selection on a distance matrix from a seeded start |
| `solvent_descriptors` | `datasets/solvtum_splits.py:56` | Morgan (r=2, 2048 bits) and z-scored RDKit properties, returned separately |
| `solvent_distance_matrix` | `datasets/solvtum_splits.py:68` | D = (1 - Tanimoto)/2 + d/2 (README), d = Euclidean property distance divided by its maximum, so D is in [0, 1] |
| `solvent_extrapolation_split` | `datasets/solvtum_splits.py:79` | held-out solvents: test then val by farthest-point sampling; `always_train` solvents stay in train |
| `pair_split` | `datasets/solvtum_splits.py:100` | dispatch on `random`, `solute` or `solvent` |
| `load_solvtum_split` | `datasets/solvtum_splits.py:114` | Solv@TUM pairs and their split |
| `load_combined_split` | `datasets/solvtum_splits.py:121` | FreeSolv plus Solv@TUM pairs; water stays in train for the solvent split |
| `gaff_column_metrics` | `evaluation/gaff_column.py:13` | MAE and RMSE of gaff_calc_dG minus exp_dG in kcal/mol and meV |

Solvent holdout on Solv@TUM: seeds 3 and 4 select the same 15 test solvents (731 test pairs each), because farthest-point sampling from different starts can reach the same set. The five seeds are therefore not five independent solvent holdouts there; this is accepted and reported.
