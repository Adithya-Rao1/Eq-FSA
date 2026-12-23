# eqfsa_requirements

What the Eq-FSA model (`src/stage_1`) needs to join the benchmark contract (`docs/contract.md`), written for concurrent model development. Status is measured against the `main` branch (HEAD 01eb7e2, 2026-12-23) with the conformance suite in `tests/test_eqfsa_conformance.py`; every `file:LINE` below is that revision of `main` unless it says `baselines`.

Nothing in `stage_1` or the benchmark protocol was changed. Prototypes were run on scratch copies only (section "Prototypes") and are evidence, not patches.

## Status on main, measured

Lambda box, venv `mlip-mpnn` (torch 2.5.0+cu124), tiny random models (feature_dim 8, 2 layers), float64 unless stated. The adapter in `tests/eqfsa_adapter_stage1.py` was copied to scratch with its three constructor keywords that `main` no longer has (`backbone`, `num_broadcast_heads`, `edge_feat_dim`) removed; the tests were not weakened. Result: 30 passed, 8 failed, 7 strict xfails, 1 skipped (3000 atoms, opt-in), against 38 passed and 7 strict xfails on `new/longrange`.

| Earlier finding | Verdict on main | Measured |
|---|---|---|
| No total-charge input | FAIL (still open) | max change of E for q = +1 and -1 is 0.0; no charge argument in `EnergyModel.forward` (`model.py:326`) or `SPICEEnergyForceModel.forward` (`train_spice.py:74`) |
| Model reads SMILES-derived `mol_props` and `edge_feats` | FAIL (still open) | random `mol_props` changes E by 2.2e-2 eV, random `edge_feats` by 6.8e-4 eV; the contract Batch carries neither |
| Ag and Au missing | FAIL (still open) | `ATOM_TYPE_MAP` (`utils/mappings.py:3`) has the same 22 elements; the data scan found two more gaps, Al and He (section 3) |
| Partial periodicity (slab T T F) | FAIL (still open) | lattice-shift error E 6.6e-2, F 1.0e-2 (float32 2.3e-2 and 9.1e-2); one box, `minimum_image` on all three axes (`utils/pw_bases.py:60`) |
| Molecule forces vs the PCA box | FAIL (still open, smaller) | four random molecules: max abs error of F against finite differences 2.1e-8 to 1.9e-7 eV/A at h = 1e-4, 1e-5, 1e-6 (does not shrink), max force 6.5e-3 to 2.0e-2, so 1e-6 to 2e-5 relative; with the box frozen 5e-10 to 9e-10. The earlier 0.25 to 0.8 percent was a different model |
| Unknown element silently maps to type 0 | FAIL (still open) | `spice_dataset.py:323` and `experiments/load_combisolv.py:117` use `ATOM_TYPE_MAP.get(symbol, 0)`; type 0 is the padding index. The test adapter raises `ValueError` for He, Al, Ag, Au |
| Effective cutoff shrinks to half the smallest cell width | FAIL (still open) | 1.988 A in the 4 to 5 A test cell, nominal 5.0 (`model.py:47`, used at `model.py:183`) |
| Import writes `sh1_cartesian.pt` and `sh2_cartesian.pt` into the cwd | FAIL (still open) | both files appear in an empty cwd after `import stage_1.model` (`model.py:14-23`) |
| Direct force head (non-conservative) | FIXED (removed) | `SPICEEnergyForceModel.forward` has no `force_mode`; the old test now errors with `TypeError` |
| `production` backbone | NOT APPLICABLE | `main` has no `backbone` argument |
| Neighbor cost | CHANGED | 128 atoms, CPU, float32, feature_dim 64, 4 layers, 8 master nodes: 0.68 s per force evaluation, 1.26 GB (was 5.3 s, 1.44 GB); GPU in section 6 |
| New: translation invariance of the energy | FAIL (new, found by this re-run) | contract check `translation_energy` 2.9e-3, `translation_forces` 3.8e-2 (float32 1.3e-2 and 3.5e-2); the fully periodic test graph is the one that fails |

Passing and unchanged: shapes, dtype, rotation (3.7e-16 and 5.2e-17), permutation (1.8e-16 and 5.6e-17), batch independence (2.2e-16), force against finite differences on the periodic graph (7.7e-10), the ASE-calculator and `evaluate.py` chain (energy MAE 10.000 meV, force MAE 20 meV/A, by-charge keys `+0` and `+1`).

### The translation failure, in one paragraph

The energy changes when a translation moves atoms across the wrap cut of `minimum_image`, because `EnergyLayer.forward` builds pair vectors as a difference of two individually wrapped positions (`model.py:175-178` and `model.py:187`), which is not the minimum-image vector, and the centers of mass are plain means of wrapped positions (`model.py:65-66`, `model.py:359-360`). Sweeping a 6-atom periodic structure over 49 shifts (0 to 12 A) gives |dE| up to 0.108 eV on 5 shifts and exactly 0 elsewhere; a 5-atom molecule in its PCA box fails on 4 of 121 shifts (max 0.102 eV), so a molecule far from the origin can break silently in training data too. Prototype fix in the scratch copy: pair vectors through `minimum_image` of the difference, and a center of mass taken around a circular-mean anchor. After it the sweeps give 8.9e-16 and 1.3e-15 and the contract checks pass (translation 3.7e-16 and 6.4e-17, float32 2.3e-7).

## 1. Total-charge input

Needed by: E2a charged classes (`dimer_charge`, docs/datasets_a.md), E2b SN2 (charge -2 to +1, `charge_varies`), E2e Ko clusters (`ko_c10`, `ko_ag3` vary; `ko_nacl` is +1 in every frame), and the explicit no-charge rows. E1, E4, E2c, E2d, E2f carry total charge 0 (SPICE loader keeps neutral molecules only, `spice_dataset.py:229`). The contract carries `Batch.charge` (B,) (`contract/batch.py:18`).

Status: absent (table above). The current model is exactly the "no charge input" row, so it can already enter E2 as that row once the other items are done; it cannot enter the charge-aware rows.

Smallest change: a `total_charge` (B,) argument threaded through `SPICEEnergyForceModel.forward` (`train_spice.py:74`) and `EnergyModel.forward` (`model.py:326`), used in two places. First, a per-atom share of Q added to `f0_raw` at `model.py:338`: the same form as `ChargeEmbedding` in `baselines/longrange/addons/charge_embed.py:19` (a softmax over the atoms of one graph weights a learned per-element, per-sign vector, scaled by Q). It is a scalar per atom, so SE(3) invariance holds; the softmax is over a set, so permutation invariance holds; it is exactly zero at Q = 0, so every neutral dataset (all of E1, E4) is unchanged bit for bit. Second, a global term `charge_emb(Q)` added to `mol_ctx` at `model.py:341` (already broadcast over atoms), which reaches the seeds through `combined_scalar` (`model.py:344`) and the master token through `pooled` (`model.py:363`) because `agg_per_atom` is built from the seeded features. The master token is the long-range channel, so charge must reach it; if it does not train, add `charge_to_master(Q)` to `pooled` directly.

Flips: `test_total_charge_changes_the_energy` (xfail to pass; do not zero-initialize the charge parameters, or the energy change stays 0 until trained). Remove its `xfail` marker or the strict xfail turns the pass into a failure.

Effort and risk: small (about 40 lines plus data plumbing); the risk is data plumbing, because the SPICE loader drops every non-neutral molecule (`spice_dataset.py:229`), so no existing training set exercises the charge path. The registry marks the charge-varying sets with `charge_varies` (`experiments/registry.py:99`), and Eq-FSA has no registered model entry yet.

## 2. No-SMILES mode

Needed by: every E2 set (E2a to E2g) and E1 sets without SMILES. The model reads 55 RDKit descriptors `mol_props` (`utils/calc_props.py:37`, read at `model.py:341`) and an 8-channel bond tensor `edge_feats` (`spice_dataset.py:131-132`, read in `SRAttention`). The contract Batch carries neither.

What exists: both inputs already have a fallback. `calc_rdkit_mol_props_smiles(None)` returns zeros (`calc_props.py:121`), and `build_rdkit_edge_features` sets the "unreliable" channel on every pair when it cannot parse (`spice_dataset.py:141-150`). The conformance adapter feeds exactly that, and the suite passes with it. What is untested is whether the model trains well on it, and whether a model trained with SMILES copes with it (the dependence is real: 2.2e-2 and 6.8e-4 eV at random initialization).

Smallest change: train and evaluate each benchmark set in the no-SMILES mode by default (same constants everywhere), and make the SMILES path an option, with "SMILES dropout" during SPICE training (replace descriptors and bonds by the fallback with probability about 0.2) so the model has seen both. Do not build the bond graph from geometry for reactive sets: a covalent-radius graph changes discontinuously along an SN2 path (E2b), which makes the energy discontinuous; constants avoid that. For non-reactive molecules a geometry graph is possible (ASE `natural_cutoffs`, topological distance by breadth-first search) but gives no bond order. Composition-only descriptors (molecular weight, heavy-atom count, valence electrons) can be filled from atomic numbers; the rest stay at `_MASK_VALUE` (`calc_props.py:41`). `mol_props` has no "missing" flag (zero is also a legal value); adding one changes `_MOL_FEAT_DIM` and breaks existing checkpoints.

How each dataset is served (measured on the box files):

| Set | SMILES in the source | Plan |
|---|---|---|
| QM9 (E1) | yes: last two lines of every `dsgdb9nsd_*.xyz` (GDB-9 and relaxed); `datasets/qm9.py` does not read them | SMILES mode possible after a loader change; otherwise no-SMILES |
| rMD17 (E1) | no (npz keys `nuclear_charges coords energies forces old_*`) | ten molecules known by name: a fixed SMILES table, or no-SMILES |
| MD22 (E1) | no (npz keys `R z E F`) | seven systems known by name; AT-AT, AT-AT-CG-CG (multi-fragment), buckyball catcher (host-guest) and the nanotube have no single SMILES: no-SMILES |
| ANI-1x (E1) | no (HDF5 groups are formulas) | no-SMILES |
| SPICE (E1, E2g) | yes, all 113,986 groups, atom-mapped | SMILES mode available; the contract Batch drops it, so the export must carry it or the run uses no-SMILES |
| Dimers, SN2, random charges, NaCl, Ko, water (E2a to E2f) | none | no-SMILES |
| FreeSolv, Solv@TUM, combined (E4) | yes (the task is defined on SMILES) | separate solvation-head path, not through the energy-force contract |

Flips: none in the current suite (it asserts the dependence exists). `test_smiles_derived_inputs_are_outside_the_contract` would fail if a no-SMILES mode removed the dependence; replace it by a test that the fallback inputs give finite, rotation-invariant energies.

Effort and risk: small in code, large in validation (a training comparison with and without SMILES on one E1 set and one E2 set is the real test; not run).

## 3. Elements: Ag, Au and the rest

Needed by: E2e `ko_ag3` (Ag), `ko_aumgo` (Au), and, found by scanning the files, Al (`Au-MgO-Al.xyz`, formula Al3Au2Mg51O54) and He (E2c `random_charge.xyz`, H64He64: He is the sign marker of the random charges). The existing test list in `test_eqfsa_conformance.py` omits Al and He.

Measured element union on the box (files in `$S/data`; MD22 and ANI-1x not on the box, taken from the papers):

| Set | Elements | In main's map |
|---|---|---|
| QM9 | H C N O F | yes |
| rMD17, MD22, ANI-1x | H C N O (MD22 and ANI-1x not scanned) | yes |
| SPICE (all groups) | H Li B C N O F Na Mg Si P S Cl K Ca Br I | yes (all 17) |
| Dimers E2a | H C N O | yes |
| SN2 E2b | H C F Cl Br I (padding Z = 0) | yes |
| Random charges E2c | H He | He missing |
| NaCl liquid E2d | Na Cl (VASP header) | yes |
| Ko `both`, `NaCl` | H C; Na Cl | yes |
| Ko `Ag-cluster` | Ag | Ag missing |
| Ko `Au-MgO-Al` | O Mg Al Au | Al and Au missing |
| Water E2f | H O | yes |

Smallest change: append Ag, Au, Al, He as types 23 to 26 in `ATOM_TYPE_MAP` and `_MASS_LOOKUP` (`utils/mappings.py:3` and `:28`; appending keeps the existing indices) and raise `num_atom_types` to 27 or more (the adapter passes 23). Replace the `.get(symbol, 0)` calls (`spice_dataset.py:323`, `load_combisolv.py:117`) by one function keyed on atomic number that raises on an unknown element; the padding index must never be reachable from data. Recommend loud failure everywhere: an unknown element in a benchmark run is a configuration error, not something to skip.

Flips: `test_species_coverage[E2e_ko]` (xfail to pass); add `E2c_random_charge` and Al to its `ELEMENTS` dict, and a model-level (not adapter-level) test that the dataset path raises. Effort: trivial; risk: checkpoint compatibility only for the embedding table size.

## 4. Partial periodicity

Needed by: the contract (`pbc` (B,3) bool, `cell` (B,3,3) with lattice vectors as columns, `contract/batch.py:16-18`) and `make_test_batch` (graph 2 is a slab T T F). No benchmark file actually has partial pbc: dimers, water, random charges, Au-MgO-Al (a 9.05 x 9.05 x 26.46 A cell with a 15.6 A slab and vacuum) are all T T T in the files; Ko clusters F F F; SN2 has no cell. E2h (phosphorene) was dropped. So partial periodicity is a contract requirement, not a data requirement today. ASE extxyz stores lattice vectors as rows; the adapter transposes (`eqfsa_adapter_stage1.py` calculator), and the model's `to_fractional` (`pw_bases.py:43`) already treats columns correctly.

Status: one box per graph, `minimum_image` on all axes (`pw_bases.py:60-63`), 3-D k grid (`pw_bases.py:85`, used at `attention.py:241`), cutoff from all three heights (`model.py:47-54`). The adapter sends a slab to the molecular PCA box and ignores its cell, which is why the lattice-shift check fails.

Smallest change (adapter only, no model edit): for a graph with pbc T T F, keep a1 and a2, replace a3 by the plane normal times (slab thickness + 2 x 12 A padding), and recenter the positions along the normal. Along the open axis the system then sees vacuum, exactly as molecules see their padded box. Prototype result in the scratch copy (with the translation fix from the status section): every contract check passes in float64 and float32, including the slab lattice shift (before: E 6.6e-2, F 1.0e-2). Two caveats: the thickness must be a fixed constant (not measured from the positions) or the box becomes a position-dependent function and re-creates the force inconsistency in section 5; and with a vacuum-padded axis the long-range term sees a slab-with-vacuum image sum, not a 2-D Ewald sum, which is an approximation to state in the paper.

Model-level alternative (larger): thread a `pbc` mask into `minimum_image` (`ds - round(ds) * pbc`, `pw_bases.py:62`), into the cutoff heights (`model.py:47-54`, open-axis height set to infinity) and into `make_wavevectors` (`pw_bases.py:85`, which already returns a per-graph `mode_mask`, so zeroing modes with a nonzero Miller index on an open axis fits there). This drops the z-structure from the long-range channel, so it is a design decision, not a bug fix.

Related silent behavior: the cutoff shrinks to half the smallest cell width (`model.py:47`); in `Au-MgO-Al.xyz` (9.05 A) the effective cutoff is 4.5 A, not the nominal 5. Report it in the paper or warn when it triggers.

Flips: the four `test_contract_check_*[lattice_shift_*]` parameters (xfail to pass), and `test_the_failing_set_is_exactly_the_documented_one` once `XFAIL` is emptied. Effort: adapter version small; model version medium. Risk: low for the adapter version.

## 5. Force consistency for molecules

Needed by: the contract (forces are -dE/dx) and any run scored on forces (E1 molecular sets, E2a, E2e clusters, E2g).

Status: the PCA box (`pw_bases.py:112-125`) is a function of the positions, but forces hold it fixed (as in training, where `V` is precomputed in the dataset, `spice_dataset.py:332`). Measured above: 2e-8 to 2e-7 eV/A absolute on random-weight models, h-independent, so it is a real but small inconsistency (the 0.25 to 0.8 percent of the older model does not carry over; a trained model may differ, not measured).

Two measured facts that bound the options. First, simply letting autograd see the box does not work: with the box attached, three of four test molecules give NaN forces and the fourth is wrong (1.1e-3 against max force 9.2e-3), because for compact molecules all three half-extents are clamped to the same minimum (`pw_bases.py:124`), the box is a rotated cube with equal singular values, and the SVD-based `safe_inv` (`pw_bases.py:14`) has an undefined backward there. Second, the PCA frame is ambiguous for molecules with equal covariance eigenvalues, so the energy is not exactly rotation invariant for them: CH4 changes by up to 1.1e-8 eV over six random rotations, a Na4Cl4 cube by 3.5e-7 eV, benzene and generic molecules by 4e-16.

Smallest change that keeps the design: declare the box a gauge (a fixed frame attached to the molecule) and document that conservative forces hold at fixed gauge, with the measured size; or replace `safe_inv` for orthogonal-column boxes by the closed form (transpose and 1 / length), which removes the SVD NaN, and test the eigh backward on non-degenerate molecules. A rotation-invariant long-range term (no lattice for molecules) would remove both issues but is a model change. I did not test any of these beyond the box-attached run above.

Flips: `test_molecule_forces_equal_the_finite_difference_of_the_energy` (xfail to pass, tolerance 1e-8); remove its `xfail`.

Effort and risk: medium, with a numerical-stability risk (eigh and SVD backward on degenerate spectra).

## 6. Scale and cost

Needed by: E2c and E2f (128 and 192 atoms), E2e Au-MgO-Al (110 atoms), E2d (128 atoms), E5 timing, and the SN2 set (452,709 frames of at most 6 atoms).

Measured on the A100 40 GB (float32, one periodic graph, density 0.1 atoms per A^3, feature_dim 64, hidden 64, 4 layers, 8 master nodes, 1.48 M parameters, `n_max` 1, batch of one graph, 3 repetitions after warm-up; the model is a small stand-in for a production size):

| Atoms | Force evaluation | Training step (double backward, Adam) |
|---|---|---|
| 128 | 0.34 s, 0.67 GB peak | 1.05 s, 1.96 GB |
| 512 | 0.36 s, 3.15 GB | 1.06 s, 9.37 GB |
| 1024 | not measured | 0.99 s, 19.6 GB |
| 3000 | 0.43 s, 21.1 GB (one repetition) | CUDA out of memory |

Times are flat in N because they are launch-bound at this size; memory is the limit and grows about linearly over this range (about 7 MB per atom for a force evaluation, 19 MB per atom for a training step, so about 57 GB for 3000 atoms by extrapolation, which agrees with the out-of-memory result). The pair tensors are dense N x N (`model.py:175-178`) but are not what dominates at these sizes. Not measured: a production-size model (feature_dim 128 or more), batches of many graphs, the 3000-atom CPU run on `main` (the opt-in test, previously 22.8 GB and 56 s on the older model), mixed precision, multi-GPU. The `grad_checkpoint` option (`model.py:259`, used at `model.py:369`) and a sparse neighbor list in place of the dense pair tensors are the candidates for 3000-atom training; neither was tried.

Flips: none; `test_dense_pair_cost_at_scale[128]` passes (CPU 0.68 s, 1.26 GB).

## Prototypes (scratch copies, not in any branch)

| Prototype | Result |
|---|---|
| Translation fix: `minimum_image` of pair differences at `model.py:178` and `:187`, circular-mean anchored center of mass for `model.py:65-66` and `:359-360`, fusion attention fed anchor-unwrapped positions (`attention.py:350`) | conformance on the test batch: 37 passed, 1 failed (the obsolete direct-head test), 7 xfails unchanged; translation checks 3.7e-16 (E) and 6.4e-17 (F); shift sweeps 8.9e-16 and 1.3e-15 |
| Slab by vacuum padding in the adapter, on top of the fix above | all contract checks pass, float64 and float32, empty failing set |
| Box attached to autograd | NaN or wrong forces (section 5) |

The fix changes center-of-mass and pair vectors only for structures that straddle a wrap cut or are far from the origin, so existing checkpoints trained on centered molecules should behave the same; not verified on a trained model.

## Priority checklist

1. Fix translation invariance of the energy (new regression; breaks E2c, E2d, E2f, E2e Au-MgO where atoms sit anywhere in the cell, and any molecule not centered): pair vectors through `minimum_image`, circular-mean anchor for the center of mass.
2. Raise on unknown elements and add Ag, Au, Al, He (blocks E2c and E2e outright; the loader silently maps them to padding today).
3. Total-charge input (blocks the charge-aware rows of E2a, E2b, E2e).
4. No-SMILES mode as the default for benchmark sets, with a training check (blocks all of E2 and the SMILES-less E1 sets).
5. Slab handling (adapter-only vacuum padding with a fixed thickness; needed for the contract test, not for any current file).
6. Force consistency for molecules (document the gauge or stabilize the box; small today).
7. 3000-atom training memory (E5 only): try `grad_checkpoint`, then sparse neighbors.
8. Hygiene: stop writing `sh*_cartesian.pt` into the cwd at import; warn when the cutoff shrinks.

## How to re-check against a new model version

The suite imports the model through `tests/eqfsa_adapter_stage1.py`; give it a scratch tree that holds the new `stage_1`, `utils`, `diagnostics` and `log_setup` next to `baselines`. Replace `<rev>` by the branch or commit to test and `<scratch>` by an empty scratch directory.

```bash
git archive <rev> src/stage_1 src/utils src/diagnostics src/log_setup src/__init__.py | tar -x -C <scratch>/eqfsa_model
```

```bash
rsync -a --exclude __pycache__ <repo>/src/baselines <scratch>/eqfsa_model/src/
```

If the new model dropped the constructor keywords `backbone`, `num_broadcast_heads` or `edge_feat_dim` (as `main` did), remove them from the scratch copy of the adapter; if it renamed other arguments, edit the same call.

```bash
perl -0pi -e 's/ backbone=backbone,\n\s+num_broadcast_heads=2, edge_feat_dim=self.edge_dim,//' <scratch>/eqfsa_model/src/baselines/tests/eqfsa_adapter_stage1.py
```

```bash
rsync -a --delete <scratch>/eqfsa_model/ ubuntu@<box>:eqfsa/work/eqfsa_model/
```

On the box, detached with a status file (the suite takes about 20 s when the box is idle).

```bash
cd ~/eqfsa && nohup bash -c 'cd ~/eqfsa/work/eqfsa_model/src && OMP_NUM_THREADS=4 ~/eqfsa/venvs/mlip-mpnn/bin/python -m pytest baselines/tests/test_eqfsa_conformance.py -q -p no:cacheprovider -s -rxXfE > ~/eqfsa/logs/eqfsa_model_conf.log 2>&1; echo "exit=$? $(tail -1 ~/eqfsa/logs/eqfsa_model_conf.log)" > ~/eqfsa/logs/eqfsa_model_conf.status' > /dev/null 2>&1 < /dev/null &
```

```bash
cat ~/eqfsa/logs/eqfsa_model_conf.status
```

```bash
grep -n "^float64 \|^float32 \|^FAILED\|^XPASS\|XFAIL" ~/eqfsa/logs/eqfsa_model_conf.log
```

A fixed item shows as `XPASS(strict)` under `FAILED`: delete the matching `xfail` marker (and entry in `XFAIL`, `CHARGE_REASON` and similar) in the repo test file, which is the signal to move the row to PASS here. The stub test and the shared contract suite are unaffected:

```bash
cd ~/eqfsa/work/eqfsa_model/src && ~/eqfsa/venvs/mlip-mpnn/bin/python -m pytest baselines/tests/test_eqfsa_stub.py -q -p no:cacheprovider
```

The 3000-atom opt-in run needs about 23 GB of RAM:

```bash
cd ~/eqfsa/work/eqfsa_model/src && EQFSA_SCALE_3000=1 ~/eqfsa/venvs/mlip-mpnn/bin/python -m pytest baselines/tests/test_eqfsa_conformance.py -q -p no:cacheprovider -s -k scale
```

For the translation sweep (the check that caught the regression), run this in the same directory with `PYTHONPATH=.`; it prints the number of shifts with |dE| above 1e-9, which must be 0 of 49.

```python
import torch
from baselines.contract.batch import collate
from baselines.tests.eqfsa_adapter_stage1 import Stage1Adapter

a = Stage1Adapter(torch.float64)
g = torch.Generator().manual_seed(1)
pos = 3.0 + torch.rand(6, 3, generator=g) * 3.0
mk = lambda p: collate([{"positions": p, "atomic_numbers": [6, 8, 1, 1, 11, 17], "cell": torch.eye(3) * 12.0, "pbc": [True] * 3}], torch.float64)
e0 = a(mk(pos)).energy
bad = sum(float((a(mk(pos + torch.tensor([0.25 * i, 0.0, 0.0], dtype=torch.float64))).energy - e0).abs()) > 1e-9 for i in range(49))
print(bad, "of 49")
```

## Not verified

- No trained Eq-FSA model was used: every number above is from tiny random-weight models (feature_dim 8 for conformance, 64 for cost), so magnitudes of the force inconsistency, SMILES dependence and rotation error on a trained model are unknown.
- Which model the paper means: `main` (per-master-node, vacuum model) and `new/longrange` (backbones `lr_restructure` and `production`) are different `stage_1` lines; the older line was not re-run here and its earlier numbers stand only for it.
- MD22 and ANI-1x element sets come from the papers, not from files on the box; the SPICE element union is over all groups, not over the neutral subset the loader keeps.
- The no-SMILES training quality, the charge design, the slab approximation and the cost of a production-size model were not trained or benchmarked; the prototypes only show that the contract checks pass.
- The scratch prototypes were not run through the full `stage_1` training script, and their effect on checkpoints trained on `main` is untested.
- Uncommitted work on `main` by the model developer (if any) is not seen: only the committed revision 01eb7e2 was read.
