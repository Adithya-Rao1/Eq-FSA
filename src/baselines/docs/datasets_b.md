# datasets_b

SN2 and random-charge loaders plus the dissimilar 90/10 split (design in PLAN_WAVES.md section 4). The split lives in `datasets/splits/dissimilar.py` (`datasets/splits/` is a package). SN2 uses all 452,709 frames with every halogen (F, Cl, Br, I) and the fragments (decided 2026-12-23).

| Function | Location | Implements |
|---|---|---|
| `file_digests` | sn2.py:27 | md5 and sha256 of the npz |
| `load_sn2` | sn2.py:36 | E2b loader, md5-checked |
| `elements_present` | sn2.py:58 | element report |
| `load_random_charges` | random_charges.py:36 | E2c extxyz loader |
| `pair_energy_forces` | random_charges.py:57 | Coulomb + 4 eps (sigma/r)^12, exact |
| `write_extxyz` | random_charges.py:70 | fixture writer |
| `SplitResult.counts` | dissimilar.py:41 | reported counts |
| `sorted_distance_descriptor` | dissimilar.py:45 | PLAN_WAVES section 4 step 2 |
| `farthest_point_sample` | dissimilar.py:65 | step 3 |
| `dissimilar_split` | dissimilar.py:92 | steps 1-5 |
