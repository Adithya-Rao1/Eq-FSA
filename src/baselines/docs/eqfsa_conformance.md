# eqfsa_conformance

Whether the current Eq-FSA model (`src/stage_1`, `SPICEEnergyForceModel`, backbones `lr_restructure` and `production`) and the contract stub satisfy the model contract in `docs/contract.md`. Verdicts come from `tests/test_eqfsa_stub.py` and `tests/test_eqfsa_conformance.py`, which wrap the model in a test-local adapter (`tests/eqfsa_adapter_stage1.py`); nothing in `stage_1/` or `contract/` was changed.

Run on the Lambda box, tiny random instances (feature_dim 8, 2 layers), CPU, one test file at a time.

```bash
cd src && python -m pytest baselines/tests/test_eqfsa_stub.py -q -p no:cacheprovider
```

```bash
cd src && python -m pytest baselines/tests/test_eqfsa_conformance.py -q -p no:cacheprovider -s -rxX
```

The conformance file needs rdkit and ase (the `mlip-mpnn` environment); without them it is skipped. Results on the box: stub 10 passed; conformance 38 passed, 7 strict xfails, 1 opt-in skip (the 3000-atom run, `EQFSA_SCALE_3000=1`).

## Adapter choices (how the contract Batch reaches the model)

| Model input | Source in the adapter |
|---|---|
| `x`, `node_types`, `node_mask` | contract positions and atomic numbers, padded to (B, N); element to type index through `ATOM_TYPE_MAP`; an element outside the map raises `ValueError` |
| `atomic_masses` | `atom_types_to_masses` |
| `V` (box, lattice vectors as columns) | the cell if pbc is T T T; otherwise `compute_molecular_box` (PCA box, 12 A padding) from the positions, cell ignored |
| `mol_props`, `edge_feats` | the dataset fallback when no SMILES exists: zero descriptors, bond tensor of zeros with the "unreliable" flag set |
| total charge | dropped: the model has no input for it |
| forces | autograd of the energy at fixed `V`, as in training (`compute_energy_and_forces`, `conservative`) |

## Requirement table

| Requirement | Verdict | Evidence (float64 unless stated) |
|---|---|---|
| Shapes (B,), (N,3) | PASS | error 0 |
| dtype follows the input | PASS | error 0, float64 and float32 |
| Force = -dE/dx, contract check (autograd vs autograd) | PASS | 0.0 (trivially true; see the two rows below) |
| Force = -dE/dx by finite differences, periodic cell | PASS | max error 3.5e-10 eV/A at h=1e-6 (falls as h^2; 8.9e-6, 8.9e-8, 9e-10 at h=1e-4, 1e-5, 1e-6 on another geometry) |
| Force = -dE/dx by finite differences, molecule, box held fixed | PASS | 2.5e-11 eV/A |
| Force = -dE/dx by finite differences, molecule, box rebuilt from the positions | FAIL (xfail) | 3.2e-5 eV/A against max force 1.0e-2 on the fixture; 1.8e-5 to 1.4e-4 on three other random molecules (0.25 to 0.8 percent of max force); does not shrink with h; cause: the PCA box depends on x, autograd holds it fixed |
| Rotation invariance of E, covariance of F | PASS | 5.6e-17 and 3.7e-16; float32 2.2e-8 and 1.3e-6 (tol 1e-5) |
| Translation invariance | PASS | 5.6e-17 and 7.8e-16; float32 2.2e-8 and 5.5e-7 |
| Permutation invariance | PASS | 2.8e-17 and 2.2e-16; float32 3.0e-8 and 3.5e-7 |
| Lattice-vector shift, fully periodic cell | PASS | a batch of two triclinic periodic graphs passes `assert_conforms` (all checks, errors below 6e-15); per-graph shift 0.0 in E |
| Lattice-vector shift, partial pbc (slab T T F) | FAIL (xfail) | `make_test_batch`: E 4.6e-2, F 9.0e-3 (float32 5.8e-3, 2.2e-2); the model has one box and minimum image on all three axes, no per-axis pbc |
| Total charge as an input | FAIL (xfail) | max change of E for q = +1 and -1: 0.0; no charge input anywhere in `EnergyModel`, `LREnergyModel` or `SPICEEnergyForceModel` |
| Batch independence, graphs of different sizes | PASS | graph in a padded batch vs alone: dE 0.0, dF 1.1e-16 |
| Species coverage (22 elements) | PASS for E1 (QM9, rMD17, MD22, ANI-1x, SPICE), E2b (H C F Cl Br I), E2d (Na Cl), E2f (H O), E2h (P) | `ATOM_TYPE_MAP`: H C N O S P F Cl Br I B Si Se Na K Mg Ca Zn Fe Cu Mn Li |
| Species coverage for E2e (Ag3+/-, Au2 on MgO) | FAIL (xfail) | no Ag, no Au in `ATOM_TYPE_MAP` |
| Unsupported element is loud | PASS in the adapter | He raises `ValueError`; NOT the dataset code: `md17_dataset.py` and `spice_dataset.py` map an unknown element to type 0, the padding index, silently |
| Direct force head vs conservative forces | NOT-APPLICABLE | the contract wants autograd forces and the adapter uses them; the direct head (`force_mode="direct"`) is a separate, non-conservative output: |F_autograd - F_direct| 0.45 eV/A with untrained weights |
| Units | PASS | eV and A throughout; the SPICE loader converts Hartree and Bohr, the rMD17 loader kcal/mol. Energy zero is dataset-specific (SPICE formation energy, rMD17 minus the training mean), so the exported total energies need a reference offset when training |
| Cutoffs | NOTE | `edge_cutoff` 5 A is lowered to half the smallest cell width: 1.99 A in the 4 to 5 A test cell; 5 A for the 30 A dimer boxes |
| SMILES-derived inputs | FAIL for datasets without a bond graph | the energy depends on `mol_props` (random vector changes E by 2.5e-3) and `edge_feats` (8.7e-5); the contract Batch has neither, the adapter sends the no-SMILES fallback; SN2 fragments, random charges, NaCl and Ko clusters have no SMILES |
| Neighbor cost, 128 atoms (periodic, density 0.1 per A^3, float32, feature_dim 64, 4 layers, 8 master nodes) | PASS | forward plus autograd force 5.3 s, 1.44 GB peak RSS, box 10.9 A |
| Neighbor cost, 3000 atoms (box 31 A) | PASS on CPU, GPU not measured | 55.6 s (29 s on an idle box), 22.8 GB peak RSS; 512 atoms 3.6 GB, so memory is about linear in N (7.6 MB per atom); the pair tensors are dense N x N, and a training step (double backward) was not measured |
| ASE calculator on exported extxyz, `evaluate.py` scoring | PASS | 3 frames (two molecules, one charged, one periodic): reference set to model + 10 meV and + 20 meV/A gives energy MAE 10.000000000000009 meV, force MAE 20 meV/A, by-charge keys `+0` and `+1`, `metrics.json` written |
| Stub fails loudly | PASS | `build("eqfsa", ...)` raises `ModelNotWired` (a `NotImplementedError`) for every argument set; `assert_conforms` and `run_checks` cannot run on it; the factory body is one `raise` |
| `production` backbone | same as `lr_restructure` | same failing set (lattice shift only, 5.3e-3 and 4.9e-2); all other checks below 6e-15 |

## What must change in Eq-FSA to join the benchmark, by importance

1. Total-charge input. E2b (SN2, charges -2 to +1) and E2e (Ko et al. charged clusters) cannot be told apart from neutral ones by the model today; the baselines' charge embedding is the template.
2. A source for `mol_props` and `edge_feats` that does not need SMILES, or an agreed no-SMILES mode. Every non-molecular dataset in E2 (SN2 fragments, random charges, NaCl, water) lacks them; the adapter feeds constants, and whether the model trains well that way is untested.
3. Species: add Ag and Au (E2e) to `ATOM_TYPE_MAP` and the mass table, and make the dataset loaders raise on an unknown element instead of mapping it to the padding index.
4. Periodic support for partial pbc (slabs and 2D materials) or an explicit rule (vacuum along the open axis). Fully periodic triclinic cells already work.
5. Make forces consistent with the energy for molecules: either differentiate through the PCA box, or replace the per-frame PCA box by a fixed, position-independent box so energy and force describe one function (matters for MD and for the conservative-force claim; the force MAE is affected at the 0.3 to 0.8 percent level).
6. Cost at scale: the model runs 3000 atoms on CPU at 22.8 GB and 56 s per force evaluation, which is feasible for E5 timing but untested on GPU and in training; the 128-atom random-charge and NaCl sets are cheap (1.4 GB, 5 s). The edge cutoff silently shrinks in cells narrower than 10 A.
7. Training with `force_mode="direct"` yields forces that are not -dE/dx; use `conservative` (or `both`) for any run scored against the contract.

## Ambiguities in `stage_1` read while writing this

- The conformance check `force_is_minus_energy_gradient` compares autograd with autograd and cannot detect an inconsistent force; the finite-difference rows above are the real check.
- `compute_molecular_box` is called in the dataset, outside the model, so the "model" input V for molecules is a data-pipeline product; the adapter reproduces that, and the choice not to differentiate through it follows `compute_energy_and_forces`.
- Which backbone Eq-FSA means for the paper (`lr_restructure` default in `train_spice.py`, or `production`) is not stated in the code; both were tested and agree.
- Whether `mol_props` should carry the net charge (RDKit descriptors such as the partial-charge extremes respond to it) is not stated; the model has no explicit charge input.

## main re-run (2026-12-23)

The same suite against `stage_1` on `main` (01eb7e2), through a scratch copy of the adapter without the three constructor keywords `main` dropped; 30 passed, 8 failed, 7 strict xfails, 1 skipped. Details and design notes are in `docs/eqfsa_requirements.md`.

| Finding | On main |
|---|---|
| Total charge | FAIL, dE 0.0 for q = +1 and -1 |
| SMILES-derived inputs | FAIL, random `mol_props` 2.2e-2 eV, `edge_feats` 6.8e-4 eV |
| Ag, Au (plus Al and He found in the data) | FAIL, same 22-element map |
| Partial pbc | FAIL, lattice shift E 6.6e-2, F 1.0e-2 |
| Molecule forces against finite differences | FAIL, 2.1e-8 to 1.9e-7 eV/A, h-independent |
| Unknown element maps to padding, cutoff shrink, `.pt` files in cwd | FAIL, unchanged |
| Direct force head, `production` backbone | removed from `main`, tests obsolete |
| Translation invariance | FAIL, new: E 2.9e-3, F 3.8e-2 |
