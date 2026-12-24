# Reproduction references

`src/baselines/repro/references.yaml` holds the reference values for gates G1-G6 and the license of every data and code source. These values are for gates only and are never quoted in results tables.

Check the file schema with:

```
python3 src/baselines/tests/test_references.py
```

`src/baselines/repro/comparability.yaml` (proposed values, to be confirmed) says how comparable each entry is with our run: `comparable`, `partly_comparable` or `apples_to_oranges`, with a note and the known caveats. It is a sidecar; `references.yaml` is not edited for it.

Each reference has `value`, `unit`, `source` (paper, table, link), `verified` and `notes`. Only `verified: true` entries can gate. `value: null` marks a number the gate computes itself (`value_kind: computed`) or one still to be set.

## Gate entries

| Gate | Entry | Value | Source | Verified |
|---|---|---|---|---|
| G1 | SchNet QM9 U0 | 14 meV | SchNet JCP 2018, Table I | yes |
| G1 | PaiNN QM9 U0 | 5.85 meV | PaiNN, Table II | yes |
| G2 | MACE aspirin energy, force | 2.2 meV, 6.6 meV/A | MACE, Table 1 | yes |
| G2 | NequIP aspirin energy, force | 2.3 meV, 8.2 meV/A | NequIP Nat. Commun. 2022, Table 2 (l = 3) | yes |
| G3 | LES shipped checkpoints | computed on cluster | cace-lr-fit repository | yes (files exist) |
| G4 | RSA random charges and NaCl, SR and LR (8 numbers) | see YAML | RSA Table I | yes |
| G5 | 4G-HDNNP C10H2 and C10H3+ (4 numbers) | see YAML | Ko et al. Nat. Commun. 2021, Table 1 (DFT-optimized structures) | yes |
| G5 | 4G-HDNNP test RMSE on C10, Ag3, NaCl, Au-MgO (8 numbers) | see YAML | Ko et al. Nat. Commun. 2021, Supplementary Tables 1, 5, 9, 12 (4G, test; whole data sets) | yes |
| G5 | numbers from two later papers | not located | none | no |
| G6 | GAFF MAE and RMSE | recomputed from file | FreeSolv v0.52 | yes |
| G6 | GNN band, MoleculeNet random split | band 0.6 to 2.0 (proposed); published GNN test RMSE 1.15 to 1.63 | MoleculeNet, Table 8 | yes |

## Still unverified

- G5 numbers from two later papers: a placeholder, no gate uses it; the PLAN_WAVES text does not name the papers.
- The G6 band 0.6 to 2.0 kcal/mol is a proposal; the paper gives GNN means, not a band, and the 0.6 kcal/mol FreeSolv uncertainty is a default value for most rows.

## Licenses

All of cace-lr-fit, LES and CACE are CC BY-NC 4.0 (LES algorithm has a provisional patent, academic use unrestricted). Verified: SN2 Zenodo, FreeSolv (CC BY 4.0), QM9 and ANI-1x (CC0), RSA repo, MACE, NequIP, Allegro, SchNetPack (MIT), torch-pme, featomic, metatrain, metatomic-torch, metatensor-torch (BSD-3, package metadata read), the LOREM paper and its Zenodo archive and the Ko et al. paper (CC BY 4.0), RuNNer (GPL-3) and n2p2 (GPL-3.0-or-later).

Unknown or unverified, needs a human: Solv@TUM, MD22, rMD17, SPICE data record, openCOSMO-RS, ORCA 6, fairchem/EquiformerV2, Ewald message passing code, RSA paper text license.

## Gate runner

`repro/gate.py` compares a run's `metrics.json` with the matching `references.yaml` entry and writes a JSON report and a Markdown summary. It only compares results; it never runs a model.

```
python -m baselines.repro.gate G1 --run-dir $S/runs/<run> --out report.json
```

```
python -m baselines.repro.gate G4 --run-dir <LR run> --sr-run-dir <SR run>
```

```
python -m baselines.repro.gate G4 --run-dir <folder holding lr/ and sr/>
```

```
python -m baselines.repro.gate G3 --run-dir <run> --reference-metrics <stored metrics.json> --mode eval
```

```
python -m baselines.repro.gate G6 --freesolv-file <FreeSolv database.txt> --reference-id G6-gaff-recomputed
```

```
python -m baselines.repro.gate G7 --run-dir <rerun> --baseline-metrics <pilot metrics.json>
```

```
python -m baselines.repro.gate --selftest
```

### Verdicts and exit codes

Gates catch bugs in our pipeline; they do not exclude experiments. A measured value outside its tolerance is DEVIATES, never FAIL.

| Verdict | Exit | Meaning | Action |
|---|---|---|---|
| PASS | 0 | every check is inside its tolerance | none |
| FAIL | 1 | an integrity check broke: the evaluator disagrees with itself (G3 evaluation against the stored evaluation, G6 GAFF recomputation, G7 regression after a refactor) | find the bug in our code before trusting that code path; the model stays in the experiment |
| ERROR | 2 | unusable input: missing file, unit that does not convert, G4 folder without `lr/` or `sr/` | fix the input and rerun |
| REFUSED | 3 | the comparison could not be made | fix the cause and rerun; the two cases below are only reported |
| DEVIATES | 4 | a measured value is outside the tolerance | read the possible reasons and decide; the model stays |

A REFUSED report with `reference unverified: comparison skipped` (or a tolerance not confirmed under `--require-confirmed-tolerance`) has `blocks_production: false`; the exit code stays 3 so scripts can tell. Every other refusal blocks: unverified or missing provenance, `git_dirty` true or unknown (`--allow-dirty` for local tests), non-finite metric, a model, dataset or split that the reference does not describe, a run trained with `--train-fraction` below 1, a missing metric, a missing second run or stored file. When checks mix, FAIL wins, then a blocking REFUSED, then DEVIATES.

### Reading a DEVIATES report

A deviation never removes a model/dataset pair from the queue; read possible_reasons, decide, and record the decision. Each deviating check carries:

- `deviation` and `ratio` (measured over reference, or LR over SR for G4) and `direction` (`worse` or `better` than the reference).
- `comparability` and `comparability_note` from `comparability.yaml` (the least comparable entry for a G4 pair).
- `possible_reasons`: the gate's known causes, the entry's caveats and the generic causes for that direction (`repro/checks/reasons.py`). The top level repeats them without duplicates.
- `suspiciously_better`: true when the error is below half the reference (below the band's lower bound for G6 GNN). Look for leakage between train and test, a shared frame or a convention that changes the error before anything else; the entry is also listed at the top level.
- `apples_to_oranges` means the comparison itself is not fair (for example the G5 Table 1 entries, whose reference is on DFT-optimized structures; the G5 RMSE entries are `partly_comparable`: same data set and metric, but our split and our retraining without the paper's unpublished hyperparameters): the experiment still runs as our own experiment applied to that domain.

### Pass rules

| Gate | Rule | Needs |
|---|---|---|
| G1, G2, G5 | measured value within the tolerance of the reference value, both in the reference's unit; a miss is DEVIATES | `--run-dir` |
| G3 | every common MAE and RMSE key of the run equals the stored evaluation (`--mode eval`, a miss is FAIL) or is within the retrain tolerance (`--mode retrain`, a miss is DEVIATES); a dimer retrain is REFUSED until the run is scored on the binding scale | `--reference-metrics` |
| G4 | LR force MAE below SR force MAE on the same dataset and split, else DEVIATES; the RSA values and their SR/LR ratio are context only (`--ratio-factor F` adds a ratio band) | `--sr-run-dir`, or `--run-dir` with `lr/` and `sr/` |
| G6 GAFF | MAE and RMSE recomputed from the file agree with an independent formula and with the run's `gaff_column_test`; the file must hold 642 rows | `--freesolv-file` |
| G6 GNN | test RMSE inside a band, else DEVIATES | `--run-dir` |
| G7 | no common test MAE is more than the relative threshold above the baseline (a miss is FAIL) | `--baseline-metrics` |

Units come from the reference entry: meV, eV, kcal/mol, optionally per atom or per Angstrom. A total energy converts to per atom only with a fixed atom count (G5 uses 12 for C10H2 and 13 for C10H3+ with the per-charge test MAE); any other mismatch raises.

### Tolerances

Tolerance precedence is the `--tolerances` file (source user), a `tolerance` field in `references.yaml`, then the defaults in `repro/checks/tolerances.py`. Every report marks the source and whether a default or a proposal was used; `--require-confirmed-tolerance` turns an unconfirmed tolerance into a non-blocking REFUSED.

| Gate | Default | Source | User must confirm |
|---|---|---|---|
| G1 | 15% of the reference, at least 1 meV | proposed | yes |
| G2 | 25% | proposed | yes |
| G3 eval | relative 1e-6 | plan_default | no |
| G3 retrain | 25% | proposed | yes |
| G4 | none (LR beats SR) | plan_default | no |
| G5 | 50% | proposed | yes |
| G6 GAFF | relative 1e-9 | plan_default | no |
| G6 GNN | band 0.6 to 2.0 kcal/mol | proposed | yes |
| G7 | 5% | proposed | threshold |

## Functions

| Function | Location | Does |
|---|---|---|
| `read_database` | `repro/checks/gaff.py:18` | FreeSolv database.txt rows with experimental and calculated free energy |
| `independent_metrics` | `repro/checks/gaff.py:29` | MAE and RMSE by a direct numpy formula |
| `default_loader` | `repro/checks/gaff.py:34` | the repository's FreeSolv split loader (needs rdkit) |
| `stored_for_run` | `repro/checks/gaff.py:43` | GAFF metrics over the run's own test split |
| `gaff_check` | `repro/checks/gaff.py:59` | recompute from the file, cross-check, compare with a run's stored numbers (G6 GAFF) |
| `overall` | `repro/checks/report.py:19` | REFUSED when a run is refused or a blocking check is refused, FAIL if any fail, then DEVIATES, REFUSED about the reference only, PASS |
| `build` | `repro/checks/report.py:33` | report dictionary with verdict, exit code, `blocks_production`, runs, checks, possible reasons and unconfirmed tolerances |
| `markdown` | `repro/checks/report.py:52` | short Markdown summary |
| `clean` | `repro/checks/report.py:78` | non-finite floats to strings so the JSON is strict |
| `write` | `repro/checks/report.py:86` | JSON report and the `.md` beside it |
| `tolerance_block` | `repro/checks/rules.py:18` | tolerance plus `confirmed` and `default_used` flags |
| `identity_refusals` | `repro/checks/rules.py:22` | model, dataset or split of the run does not match the spec |
| `reference_refusals` | `repro/checks/rules.py:33` | reference not verified or without a numeric value |
| `measure` | `repro/checks/rules.py:42` | run metric converted to the reference unit |
| `base_check` | `repro/checks/rules.py:61` | check record shell with its refusals |
| `within` | `repro/checks/rules.py:79` | absolute or relative band around a reference value (G1, G2, G5) |
| `band` | `repro/checks/rules.py:97` | measured value inside a lower and upper bound (G6 GNN) |
| `compare_keys` | `repro/checks/rules.py:113` | common MAE and RMSE keys of two runs |
| `exact` | `repro/checks/rules.py:128` | all common keys equal within a relative tolerance (G3 evaluation and retrain) |
| `regression` | `repro/checks/rules.py:155` | no key above the baseline by more than the relative threshold (G7) |
| `paired` | `repro/checks/rules.py:172` | LR force MAE below SR force MAE, optional ratio factor, reference ratio as context (G4) |
| `Run.model` | `repro/checks/runs.py:24` | model name of the metrics file |
| `Run.dataset` | `repro/checks/runs.py:28` | dataset id of the metrics file |
| `Run.split` | `repro/checks/runs.py:32` | split name, or `split_kind` for solvation runs |
| `Run.test` | `repro/checks/runs.py:36` | test section |
| `Run.provenance` | `repro/checks/runs.py:40` | provenance block |
| `Run.summary` | `repro/checks/runs.py:43` | identity and provenance fields copied into the report |
| `test_section` | `repro/checks/runs.py:51` | test scores: the `test` section of ML runs, the flat file of a classical run |
| `train_fraction` | `repro/checks/runs.py:58` | train fraction recorded in a provenance config (1 when absent) |
| `metrics_path` | `repro/checks/runs.py:63` | metrics.json of a run directory, or the path itself |
| `read_metrics_file` | `repro/checks/runs.py:67` | parsed metrics file; raises `GateError` when unreadable |
| `non_finite` | `repro/checks/runs.py:78` | dotted paths of NaN and infinite numbers |
| `provenance_problems` | `repro/checks/runs.py:91` | (refusals, warnings): missing block, no git sha or data checksum, dirty tree, train fraction below 1 |
| `load_run` | `repro/checks/runs.py:114` | `Run` with its run-level refusals (provenance, empty or non-finite sections) |
| `write_run` | `repro/checks/selftest.py:19` | synthetic run directory with a metrics.json |
| `write_references` | `repro/checks/selftest.py:30` | references.yaml copy with chosen entries marked verified or unverified |
| `write_database` | `repro/checks/selftest.py:45` | synthetic FreeSolv-format file |
| `run_selftest` | `repro/checks/selftest.py:134` | every gate type with known verdicts, exit codes and `blocks_production`, including DEVIATES in each comparability class; exit 0 only if all match |
| `Spec.matches_dataset` | `repro/checks/specs.py:29` | dataset id fullmatches the spec's regex |
| `Spec.matches_split` | `repro/checks/specs.py:32` | split name matches the spec's regex |
| `specs_for` | `repro/checks/specs.py:66` | specs of one gate by reference id |
| `tol` | `repro/checks/tolerances.py:11` | tolerance record with kind, source and reason |
| `load_overrides` | `repro/checks/tolerances.py:36` | user tolerance file (JSON or YAML), entries marked source user |
| `resolve` | `repro/checks/tolerances.py:44` | tolerance of a reference: user file, then a `tolerance` field in references.yaml, then the defaults |
| `confirmed` | `repro/checks/tolerances.py:57` | true when the source is user, verified or references.yaml |
| `parse_unit` | `repro/checks/units.py:18` | meV per unit and the denominator (atom, Angstrom or none) of a unit string |
| `unit_of_key` | `repro/checks/units.py:26` | unit of a metrics key from its suffix |
| `convert` | `repro/checks/units.py:33` | exact conversion; total to per atom only with an atom count; raises `UnitError` otherwise |
| `load_references` | `repro/gate.py:21` | {reference id: entry} from references.yaml, each with its gate id and comparability fields |
| `select_ids` | `repro/gate.py:44` | reference ids of a gate that apply to the run's model and dataset, or the one named by `--reference-id` |
| `evaluate` | `repro/gate.py:73` | one check per applicable reference, dispatched on the pass rule |
| `run_gate` | `repro/gate.py:104` | loads runs, applies the shared refusals, evaluates, assembles the report |
| `build_parser` | `repro/gate.py:133` | CLI flags |
| `main` | `repro/gate.py:156` | CLI: gate id and run directory, `--selftest`, `--show-tolerances`; exit 0 PASS, 1 FAIL, 2 error, 3 REFUSED, 4 DEVIATES |
| `load_comparability` | `repro/checks/reasons.py:27` | entries of comparability.yaml |
| `attach` | `repro/checks/reasons.py:32` | copies comparability, note and caveats into each reference entry (`unclassified` when missing) |
| `describe` | `repro/checks/reasons.py:47` | ratio, direction, `suspiciously_better`, comparability and `possible_reasons` of one miss |
| `blocks_production` | `repro/checks/report.py:14` | true for FAIL and integrity refusals, false for DEVIATES, PASS and refusals about the reference or tolerance |
| `deviates` | `repro/checks/rules.py:68` | check record with status DEVIATES and the `describe` fields |
| `resolve_g4_dirs` | `repro/gate.py:29` | (LR dir, SR dir) from `--sr-run-dir` or from a `--run-dir` holding `lr/` and `sr/` |
| `valid_indices` | `repro/cace_eval.py:48` | validation indices of CACE's `random_train_valid_split` (numpy generator, same shuffle) |
| `FrameIndex.find` | `repro/cace_eval.py:64` | stored frame with the same elements and positions within 1e-6 A, or None |
| `source_forces` | `repro/cace_eval.py:73` | forces of a cace-lr-fit frame, whether ASE put them in the arrays or in a calculator |
| `sha256_file` | `repro/cace_eval.py:81` | checksum of the evaluated checkpoint |
| `git_head` | `repro/cace_eval.py:89` | commit and dirty flag of a checkout (the CACE source), None outside git |
| `held_out_frames` | `repro/cace_eval.py:99` | frames the shipped fit did not train on, matched to the export, with the shipped energy key; raises if one is a training frame or is missing |
| `load_cace` | `repro/cace_eval.py:140` | imports CACE (optionally from `--cace-src`) or stops with a clear message |
| `cace_predictions` | `repro/cace_eval.py:154` | energies and forces from CACE's `EvaluateTask` (the stored-evaluation path) |
| `source_energy` | `repro/cace_eval.py:77` | energy of a cace-lr-fit frame under the shipped fit's energy key (`energy` or `inter_energy`) |
| `reference_energies` | `repro/cace_eval.py:150` | per-frame sum of the per-element reference energies of the shipped fit, in float64 |
| `WithReferenceEnergies.calculate` | `repro/cace_eval.py:172` | CACE calculator output with the reference energies added back in float64 (CACE's own add rounds to float32) |
| `cace_metrics` | `repro/cace_eval.py:180` | CACE's own validation metrics (`Metrics` on a `load_data_loader` loader), in meV, as the cross-check |
| `metrics_block` | `repro/cace_eval.py:205` | metrics.json dictionary with test scores, environment and provenance (checkpoint sha256, CACE commit) |
| `write_json` | `repro/cace_eval.py:210` | JSON file, directories created |
| `build_parser` | `repro/cace_eval.py:216` | CLI flags of the evaluator |
| `main` | `repro/cace_eval.py:231` | CLI: stored file from `EvaluateTask`, run file from `CACECalculator` and the shared ASE evaluator |
| `monomer_sum` | `repro/dimer_binding.py:18` | energyA + energyB of a dimer frame (constant within a class) |
| `binding_frames` | `repro/dimer_binding.py:22` | copies of the test frames with `inter_energy` as the reference; raises when total - energyA - energyB disagrees with it by more than 1e-6 eV |
| `binding_scores` | `repro/dimer_binding.py:35` | scores predicted totals on the binding scale (predicted total - energyA - energyB against `inter_energy`) |
| `evaluate_binding` | `repro/dimer_binding.py:41` | runs the trained model on the export's test frames and writes the binding `metrics.json` |
| `build_parser` | `repro/dimer_binding.py:57` | CLI flags of the binding evaluator |
| `main` | `repro/dimer_binding.py:67` | CLI: binding `metrics.json` of a dimer run |

## G3 stored evaluation

`repro/cace_eval.py` evaluates a shipped cace-lr-fit CACE checkpoint on the frames its own fit held out, taken from our export, and writes the stored `metrics.json` that gate G3 reads. CACE is CC BY-NC (academic use only), runs in its own environment and is never added to an image or committed.

Command (one dimer class; `--calculator-out` is the run file of the `--mode eval` check):

```
python -m baselines.repro.cace_eval --recipe dimer_CC --lr-fit-dir $S/cace-lr-fit --data-dir $S/exports/dimer_CC_fixed_train_test --cace-src $S/cace-459e226 --out $S/gates/G3/dimer_CC.stored.json --calculator-out $S/gates/G3/dimer_CC.run/metrics.json --device cpu
```

```
python -m baselines.repro.gate G3 --run-dir $S/gates/G3/dimer_CC.run --reference-metrics $S/gates/G3/dimer_CC.stored.json --mode eval
```

The two files score the same frames by two code paths: `EvaluateTask` for the stored file, `CACECalculator` through `baselines.evaluation.evaluate` for the run file. The stored file also carries `cace_validation_metrics` (CACE's own `Metrics` class), which agrees to float32 rounding (about 1e-7 relative). Both CACE entry points (`EvaluateTask` and `CACECalculator`) add the per-element reference energies to the model output in float32: on NaCl, where |E| is about 1.4e5 eV, that rounds every energy to about 0.016 eV and inflated the energy MAE roughly two- to threefold in the first run, with a different value on each path. The evaluator therefore asks CACE for the model output only and adds the reference energies in float64 (`WithReferenceEnergies` for the calculator path). On CUDA the evaluator switches on deterministic algorithms: with the default scatter-add two repeats of the same evaluation differ in the sixth digit (energy and force MAE by about 2e-6 relative), which would break the 1e-6 check without any bug in the evaluation. The tests (`tests/test_cace_eval.py`) run with a stub and skip the CACE-specific check when `cace` is not installed. The stored and run files produced on the test box are in `repro/g3_stored/` (`<recipe>.stored.json`, `<recipe>.run.json`; only metrics, no checkpoints or data); `tests/test_g3_stored.py` runs the exact gate on each pair.

| Recipe | Checkpoint | Held-out frames | Energy target |
|---|---|---|---|
| `dimer_<CC,CA,PA,CP,PP,AA>`, `_sr` | `fit-lode/fit-lode-<class>-r5[-sr]/model.pth` | the shipped `test-id<N>.xyz` (3 frames); the fit's validation set was the same file | `inter_energy` (the export holds the total energy and the tags `energyA`, `energyB`, `inter_energy`; the evaluator substitutes the shipped value) |
| `nacl` | `fit-4hdnnp-NaCl/best_model.pth` | the 500 validation frames of the shipped fit (`valid_fraction=0.1`, `seed=1`) | `energy` minus the script's per-element averages, added back |
| `carbon_chain`, `aumgo`, `aumgo_sr` | `fit-4hdnnp-carbon-chain`, `fit-4hdnnp-Au2-MgO-Al/{lr,sr}` | validation part of the same split rule (the Au-MgO file is zipped in the clone: unzip it and pass `--source-xyz`) | as `nacl` |

The shipped Ko fits have no test set, so the held-out frames are their validation frames (used for model selection, never for gradient steps). Those frames are spread over the export's train, val and test files (the export draws its own random 90/10 split); the counts are in `held_out` of each metrics file.

### Dimer retrain on the binding scale

Our E2a runs train on the total energy (all-electron, about -5,400 to -14,000 eV per dimer); the shipped fits learn `inter_energy`, with total = energyA + energyB + `inter_energy` and energyA + energyB constant within a class. The E2a export keeps `energyA`, `energyB` and `inter_energy` as frame tags, and `repro/dimer_binding.py` scores our trained model on the test frames as predicted total minus (energyA + energyB) against `inter_energy`, in float64. The gate reads that file as `--run-dir`.

```
python -m baselines.repro.dimer_binding --model mace_les --data-dir $S/exports/dimer_CC_fixed_train_test --run-dir <run> --out <run>/binding/metrics.json --device cuda
```

```
python -m baselines.repro.gate G3 --run-dir <run>/binding --reference-metrics repro/g3_stored/dimer_CC.stored.json --mode retrain
```

Because energyA + energyB is the same constant in the prediction and in the reference, the energy errors equal the errors of the total energy frame by frame (the run's own `test` numbers); the step adds the per-frame identity check, the binding scale label and the `inter_energy` reference values. The reported errors are meV/atom of the binding energy and meV/A of the force, against the stored evaluation of the shipped fit. A miss is DEVIATES, with the G3 reasons plus the dimer caveat (our target is the total energy, the shipped fit used `inter_energy`; hyperparameters differ); the experiment is never dropped. The tolerance stays 25% (proposed).

### Which CACE commit

The pickled checkpoints hold the attributes each module had when it was saved, so the commit is found by comparing them with the `__init__` of each CACE commit and then by evaluating the checkpoint at each candidate. Probe: 3 to 6 frames, `EvaluateTask`, batch size 1, float32.

| Question | Evidence | Result |
|---|---|---|
| Dimer fits (`fit-lode`) | `Cace` has `forward_features` and `Atomwise` takes a list `feature_key` (first in `459e226`, 2024-08-28; at the commit before, `b147e15`, the checkpoint fails with `TypeError: unhashable type: 'list'`); `EwaldPotential` lacks `external_field` (added in `f4bbc6b`, 2024-09-19) | `459e226` is the only pushed state in that window |
| Same, by date | the checkpoints were uploaded on 2024-08-15, 13 days before `459e226` was pushed | the fits came from an unpushed working copy with the same attributes; this is why the commit is "attribute-identical", not date-proven |
| Ko-set fits (`fit-4hdnnp-NaCl` and siblings) | `EwaldPotential` has `compute_field` (added in `f09c648`, 2024-10-17) and lacks `charge_neutral_lambda` (added in `89d8d09`, 2024-11-26) | window `f09c648` to `f6f6afd`; the files were uploaded on 2024-12-17 |
| Which commits evaluate alike | NaCl, 6 frames: energies bit-identical and forces within 1.3e-5 eV/A (GPU nondeterminism) for every commit from `f4bbc6b` to `04a68f5`; `459e226` differs by 6.4e-3 eV. Dimer CC, 3 frames: forces identical, energies within 3.6e-7 eV from `459e226` to `04a68f5` | `ad93b84` evaluates both groups to float noise |
| Current CACE `main` (`3f1a665`) | `EvaluateTask` with batch size 1 writes to `xyz_output=None` and raises `TypeError` | not used; unrelated to the checkpoints |

Confidence: high for "this commit loads the checkpoints and evaluates them identically to any other plausible commit"; medium for "this is the commit the author trained with", because the history does not date the dimer fits.

## G7 baselines

`repro/g7_baselines/` holds the stored reference for G7: the `metrics.json` of a 5-epoch seed-0 smoke run of the six baselines on a QM9 subset and on rMD17 aspirin, one `<model>_<dataset>.json` each (`qm9`, `rmd17-aspirin`), plus `manifest.json` (commit, environments, commands, checksums). `tests/test_g7_baselines.py` checks that all 12 files are present, clean, finite and listed in the manifest. The reruns used to choose the threshold are summarized below.

Recipe: QM9 energy-only on a seeded 5,000/500/500 subset of `gilmer_110k_10k_rest` (`--cap qm9=5000,500,500`), rMD17 aspirin with `rmd17_split_0_val50`, seed 0, `--epochs 5`, wrapper defaults for every other hyperparameter (empty `--hparams-dir`). The train and evaluate lines are the ones `slurm/launch.py` renders for the campaign, run through `slurm.run_local`.

```
python -m baselines.slurm.run_local --phase phase1_export --datasets qm9 rmd17 --only qm9 rmd17:aspirin --cap qm9=5000,500,500 --scratch-root $S --hparams-dir $S/hp_none
```

```
python -m baselines.slurm.run_local --phase phase2_train_calibration --datasets qm9 rmd17 --only qm9 rmd17:aspirin --cap qm9=5000,500,500 --seeds 0 --epochs 5 --scratch-root $S --hparams-dir $S/hp_none --models schnet painn nequip allegro mace equiformerv2
```

```
python -m baselines.repro.gate G7 --run-dir $S/runs/phase2_train_calibration/<model>_<dataset>_<split>_s0 --baseline-metrics src/baselines/repro/g7_baselines/<model>_<dataset>.json
```

`$S/hp_none` is an empty directory, so the rerun must use the same one; a rerun with tuned hyperparameters is a different experiment and the gate will say so. Run from a clean checkout of the commit named in the manifest or any later one.

Measured run-to-run variation on identical code, data and seed (a second independent run of eleven of the twelve pairs, five more runs of PaiNN on rMD17; EquiformerV2 on QM9 was not rerun):

| Pair | Largest relative difference of a test MAE between two runs |
|---|---|
| SchNet, NequIP, Allegro, MACE (both data sets), PaiNN on QM9 | below 1e-5 |
| PaiNN on rMD17 aspirin (6 runs) | energy MAE coefficient of variation 1.7%, range 5.2% (the second run was 2.6% above the baseline, which the former 2% default failed); force MAE 0.5%, range 1.3% |
| EquiformerV2 on rMD17 aspirin | energy MAE 1.5% below the baseline, force MAE 0.5% above |

The G7 default is 5% (`repro/checks/tolerances.py`), set from the noise above so that a rerun of unchanged code passes. The gates are a diagnostic for our own code and are never run inside a campaign or training job.

Classical force-field runs (`classical/run.py`) write the same `provenance` block as ML runs, with `config` holding the force-field name, charge method (`am1bcc`), seed, platform and the openmm, openff-toolkit, openmmforcefields, ambertools and rdkit versions. Older classical files without the block still load; `load_run(..., provenance=False)` skips the check and the default call reports the missing block as a refusal.
