# experiments

Registry of the paper experiment ids (E1-E5) and the `run` CLI that prints each id's task list. `expand(id)` returns one record per (dataset, model, seed, sweep point); `ExperimentTask.to_queue_task` turns a record into a `taskqueue.Task` for the campaign.

| Function | Location | Implements |
|---|---|---|
| `ModelInfo.in_launch` | `registry.py:46` | true when the name exists in `launch.all_specs()` (base, add-on, standalone, no-charge and `solvation_<backbone>` models) |
| `DatasetSpec.name` | `registry.py:107` | export-style dataset name, `<key>_<split>` (E1 adds the campaign cap suffix) |
| `ExperimentTask.task_id` | `registry.py:203` | `<id>__<model>_<dataset><sweep>_s<seed>` |
| `ExperimentTask.line` | `registry.py:207` | one dry-run line: model, dataset, split, seed, resource, sweep, charge handling, protocol |
| `ExperimentTask.to_queue_task` | `registry.py:212` | `taskqueue.Task` with the caller-supplied script, log, requires and marker; the caller is `slurm/e2_phases.py:queue_task` (phases `phase5_e2a` ... `phase5_e2k`) |
| `load_manifest` | `registry.py:219` | reads `data/manifests/e2_longrange.json` |
| `check_manifest` | `registry.py:224` | every manifest path of a dataset exists with the dataset's manifest id, else `RegistryError` |
| `check_pair` | `registry.py:234` | rejects scalar/energy-force, periodic and missing-label (`ModelInfo.requires` against `DatasetSpec.provides`) mismatches; returns the charge handling of the pair |
| `get_experiment` | `registry.py:249` | spec of an id; unknown, dropped (E2h, E2i) and unregistered (E2j) ids raise |
| `expand` | `registry.py:263` | tasks = datasets x (models + no-charge rows on charge-varying sets) x seeds x sweep points |
| `build_parser` | `run.py:13` | `<id> --dry-run [--json] [--manifest]`, `--list` |
| `list_lines` | `run.py:23` | `id | status | task count | paper item` per id |
| `dry_run_lines` | `run.py:31` | header plus one line (or JSON record) per task |
| `main` | `run.py:40` | exit 0, or 2 with `error: ...` on stderr for a bad id, missing manifest entry or missing `--dry-run` |

## Protocols (`experiments/protocols/`)

Evaluation protocols for the E2 experiments (binding curves, SN2 generalization, dipeptide test, learning curves, cutoff sweep). Each is a pure function of predictions and reference frames that returns a `ProtocolResult`; `write_result` validates it and writes `protocol_<name>[_<tag>].json` next to `metrics.json`.

Schema (version 1), one JSON object with exactly these fields: `schema_version`, `protocol` (one of the five names), `model`, `seed` (int or null for aggregated protocols), `dataset_ids` (non-empty list of strings), `split`, `metrics` (non-empty, finite numbers), `details` (points and diagnostics). Aggregation groups by `protocol`, `model`, `seed`, `dataset_ids`.

| Function | Location | Implements |
|---|---|---|
| `make_result` | schema.py:32 | builds a `ProtocolResult` with `schema_version` 1 |
| `to_jsonable` | schema.py:36 | numpy scalars and arrays to JSON types |
| `validate` | schema.py:57 | rejects missing or unknown fields, wrong types, unknown protocol, non-finite numbers |
| `result_path` | schema.py:89 | `protocol_<name>[_<tag>].json` |
| `write_result` | schema.py:93 | validates, then atomic write |
| `read_result` | schema.py:105 | reads and validates |
| `frames_from_arrays` | common.py:12 | ASE frames with `REF_energy`, `REF_forces`, `total_charge` |
| `score_subset` | common.py:30 | `evaluation.evaluate.score` on an index subset |
| `sn2_reaction_coordinate` | binding_curve.py:26 | d(C,X_a) - d(C,X_b), EXPERIMENTS E2b |
| `force_range` | binding_curve.py:38 | smallest coordinate beyond which max force < threshold |
| `binding_curve` | binding_curve.py:59 | EXPERIMENTS E2a, E2b: test-region MAE and tail |
| `sn2_frames` | sn2_generalization.py:16 | padded `SN2Data` rows to ASE frames |
| `sn2_generalization` | sn2_generalization.py:25 | E2b: all, six-atom and fragment subsets |
| `dipeptide_test` | dipeptide.py:15 | E2g: glu-arg MAE per frame and per atom |
| `sweep_plan` | learning_curve.py:15 | training-size by seed job list |
| `loglog_fit` | learning_curve.py:22 | least-squares line of ln(error) on ln(n) |
| `learning_curve` | learning_curve.py:30 | E2f, E2c: points and slope |
| `cutoff_sweep` | cutoff_sweep.py:46 | E2k: per-model change with cutoff, short-range versus long-range |
