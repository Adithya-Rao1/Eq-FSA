# Reproduction references

`src/baselines/repro/references.yaml` holds the reference values for gates G1-G6 and the license of every data and code source. These values are for gates only and are never quoted in results tables.

Check the file schema with:

```
python3 src/baselines/tests/test_references.py
```

Each reference has `value`, `unit`, `source` (paper, table, link), `verified` and `notes`. Only `verified: true` entries can gate. `value: null` marks a number the gate computes itself (`value_kind: computed`) or one still to be set.

## Gate entries

| Gate | Entry | Value | Source | Verified |
|---|---|---|---|---|
| G1 | SchNet QM9 U0 | 14 meV | SchNet JCP 2018, Table I | yes |
| G1 | PaiNN QM9 U0 | 5.85 meV | PaiNN, Table II | yes |
| G2 | MACE aspirin energy, force | 2.2 meV, 6.6 meV/A | MACE, Table 1 | yes |
| G2 | NequIP aspirin energy, force | 2.3 meV, 8.2 meV/A | MACE Table 1 (NequIP column) | no |
| G3 | LES shipped checkpoints | computed on cluster | cace-lr-fit repository | yes (files exist) |
| G4 | RSA random charges and NaCl, SR and LR (8 numbers) | see YAML | RSA Table I | yes |
| G5 | 4G-HDNNP C10H2 and C10H3+ (4 numbers) | see YAML | Ko et al., arXiv v1 Table I | no |
| G5 | numbers from two later papers | not located | none | no |
| G6 | GAFF MAE and RMSE | recomputed from file | FreeSolv v0.52 | yes |
| G6 | GNN band, MoleculeNet random split | to be set | MoleculeNet | no |

## Unverified items a human must check

- G2 NequIP: read the NequIP paper (Batzner et al., Nat. Commun. 2022) or its rMD17 supplement for the aspirin numbers and the recipe.
- G5 4G-HDNNP: compare the arXiv v1 Table I values with the published Nat. Commun. Table 1 (the publisher site and PMC blocked automated access), and name the two later papers.
- G6 GNN band: read the MoleculeNet FreeSolv table and the source of the 0.6 kcal/mol noise floor.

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

Exit codes: 0 PASS, 1 FAIL, 2 unusable input (missing file, unit that does not convert), 3 REFUSED. A REFUSED report says why and is never a pass: unverified reference, no value to compare, missing provenance, `git_dirty` true or unknown (`--allow-dirty` for local tests), non-finite metric, model, dataset or split that the reference does not describe, a run trained with `--train-fraction` below 1, a missing second run or stored file.

### Pass rules

| Gate | Rule | Needs |
|---|---|---|
| G1, G2, G5 | measured value within the tolerance of the reference value, both in the reference's unit | `--run-dir` |
| G3 | every common MAE and RMSE key of the run equals the stored evaluation (`--mode eval`) or is within the retrain tolerance (`--mode retrain`) | `--reference-metrics` |
| G4 | LR force MAE below SR force MAE on the same dataset and split; the RSA values and their SR/LR ratio are context only (`--ratio-factor F` adds a ratio band) | `--sr-run-dir` |
| G6 GAFF | MAE and RMSE recomputed from the file agree with an independent formula and with the run's `gaff_column_test`; the file must hold 642 rows | `--freesolv-file` |
| G6 GNN | test RMSE inside a band | `--run-dir` |
| G7 | no common test MAE is more than the relative threshold above the baseline | `--baseline-metrics` |

Units come from the reference entry: meV, eV, kcal/mol, optionally per atom or per Angstrom. A total energy converts to per atom only with a fixed atom count (G5 uses 12 for C10H2 and 13 for C10H3+ with the per-charge test MAE); any other mismatch raises.

### Tolerances

Tolerance precedence is the `--tolerances` file (source user), a `tolerance` field in `references.yaml`, then the defaults in `repro/checks/tolerances.py`. Every report marks the source and whether a default or a proposal was used; `--require-confirmed-tolerance` turns an unconfirmed tolerance into REFUSED.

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
| G7 | 2% | plan_default | threshold |

## Functions

| Function | Location | Does |
|---|---|---|
| `read_database` | `repro/checks/gaff.py:18` | FreeSolv database.txt rows with experimental and calculated free energy |
| `independent_metrics` | `repro/checks/gaff.py:29` | MAE and RMSE by a direct numpy formula |
| `default_loader` | `repro/checks/gaff.py:34` | the repository's FreeSolv split loader (needs rdkit) |
| `stored_for_run` | `repro/checks/gaff.py:43` | GAFF metrics over the run's own test split |
| `gaff_check` | `repro/checks/gaff.py:59` | recompute from the file, cross-check, compare with a run's stored numbers (G6 GAFF) |
| `overall` | `repro/checks/report.py:13` | REFUSED if any refusal, else FAIL if any fail, else PASS |
| `build` | `repro/checks/report.py:20` | report dictionary with verdict, exit code, runs, checks and unconfirmed tolerances |
| `markdown` | `repro/checks/report.py:34` | short Markdown summary |
| `clean` | `repro/checks/report.py:55` | non-finite floats to strings so the JSON is strict |
| `write` | `repro/checks/report.py:63` | JSON report and the `.md` beside it |
| `tolerance_block` | `repro/checks/rules.py:15` | tolerance plus `confirmed` and `default_used` flags |
| `identity_refusals` | `repro/checks/rules.py:19` | model, dataset or split of the run does not match the spec |
| `reference_refusals` | `repro/checks/rules.py:30` | reference not verified or without a numeric value |
| `measure` | `repro/checks/rules.py:39` | run metric converted to the reference unit |
| `base_check` | `repro/checks/rules.py:57` | check record shell with its refusals |
| `within` | `repro/checks/rules.py:69` | absolute or relative band around a reference value (G1, G2, G5) |
| `band` | `repro/checks/rules.py:85` | measured value inside a lower and upper bound (G6 GNN) |
| `compare_keys` | `repro/checks/rules.py:98` | common MAE and RMSE keys of two runs |
| `exact` | `repro/checks/rules.py:113` | all common keys equal within a relative tolerance (G3 evaluation and retrain) |
| `regression` | `repro/checks/rules.py:133` | no key above the baseline by more than the relative threshold (G7) |
| `paired` | `repro/checks/rules.py:150` | LR force MAE below SR force MAE, optional ratio factor, reference ratio as context (G4) |
| `Run.model` | `repro/checks/runs.py:24` | model name of the metrics file |
| `Run.dataset` | `repro/checks/runs.py:28` | dataset id of the metrics file |
| `Run.split` | `repro/checks/runs.py:32` | split name, or `split_kind` for solvation runs |
| `Run.test` | `repro/checks/runs.py:36` | test section |
| `Run.provenance` | `repro/checks/runs.py:40` | provenance block |
| `Run.summary` | `repro/checks/runs.py:43` | identity and provenance fields copied into the report |
| `train_fraction` | `repro/checks/runs.py:51` | train fraction recorded in a provenance config (1 when absent) |
| `metrics_path` | `repro/checks/runs.py:56` | metrics.json of a run directory, or the path itself |
| `read_metrics_file` | `repro/checks/runs.py:60` | parsed metrics file; raises `GateError` when unreadable |
| `non_finite` | `repro/checks/runs.py:71` | dotted paths of NaN and infinite numbers |
| `provenance_problems` | `repro/checks/runs.py:84` | (refusals, warnings): missing block, no git sha or data checksum, dirty tree, train fraction below 1 |
| `load_run` | `repro/checks/runs.py:107` | `Run` with its run-level refusals (provenance, empty or non-finite sections) |
| `write_run` | `repro/checks/selftest.py:18` | synthetic run directory with a metrics.json |
| `write_references` | `repro/checks/selftest.py:29` | references.yaml copy with chosen entries marked verified |
| `write_database` | `repro/checks/selftest.py:42` | synthetic FreeSolv-format file |
| `run_selftest` | `repro/checks/selftest.py:111` | every gate type with known PASS, FAIL and REFUSED answers; exit 0 only if all match |
| `Spec.matches_dataset` | `repro/checks/specs.py:27` | dataset id fullmatches the spec's regex |
| `Spec.matches_split` | `repro/checks/specs.py:30` | split name matches the spec's regex |
| `specs_for` | `repro/checks/specs.py:61` | specs of one gate by reference id |
| `tol` | `repro/checks/tolerances.py:11` | tolerance record with kind, source and reason |
| `load_overrides` | `repro/checks/tolerances.py:36` | user tolerance file (JSON or YAML), entries marked source user |
| `resolve` | `repro/checks/tolerances.py:44` | tolerance of a reference: user file, then a `tolerance` field in references.yaml, then the defaults |
| `confirmed` | `repro/checks/tolerances.py:57` | true when the source is user, verified or references.yaml |
| `parse_unit` | `repro/checks/units.py:18` | meV per unit and the denominator (atom, Angstrom or none) of a unit string |
| `unit_of_key` | `repro/checks/units.py:26` | unit of a metrics key from its suffix |
| `convert` | `repro/checks/units.py:33` | exact conversion; total to per atom only with an atom count; raises `UnitError` otherwise |
| `load_references` | `repro/gate.py:20` | {reference id: entry} from references.yaml, each with its gate id |
| `select_ids` | `repro/gate.py:27` | reference ids of a gate that apply to the run's model and dataset, or the one named by `--reference-id` |
| `evaluate` | `repro/gate.py:56` | one check per applicable reference, dispatched on the pass rule |
| `run_gate` | `repro/gate.py:87` | loads runs, applies the shared refusals, evaluates, assembles the report |
| `build_parser` | `repro/gate.py:114` | CLI flags |
| `main` | `repro/gate.py:136` | CLI: gate id and run directory, `--selftest`, `--show-tolerances`; exit 0 PASS, 1 FAIL, 2 error, 3 REFUSED |
