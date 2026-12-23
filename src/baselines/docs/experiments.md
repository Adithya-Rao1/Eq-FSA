# experiments

Registry of the paper experiment ids (E1-E5) and the `run` CLI that prints each id's task list. `expand(id)` returns one record per (dataset, model, seed, sweep point); `ExperimentTask.to_queue_task` turns a record into a `taskqueue.Task` for the campaign.

| Function | Location | Implements |
|---|---|---|
| `ModelInfo.in_launch` | `registry.py:42` | true when the name exists in `launch.MODEL_SPECS` (add-ons and solvation heads do not yet) |
| `DatasetSpec.name` | `registry.py:90` | export-style dataset name, `<key>_<split>` (E1 adds the campaign cap suffix) |
| `ExperimentTask.task_id` | `registry.py:184` | `<id>__<model>_<dataset><sweep>_s<seed>` |
| `ExperimentTask.line` | `registry.py:188` | one dry-run line: model, dataset, split, seed, resource, sweep, charge handling, protocol |
| `ExperimentTask.to_queue_task` | `registry.py:193` | `taskqueue.Task` with the caller-supplied script, log, requires and marker |
| `load_manifest` | `registry.py:200` | reads `data/manifests/e2_longrange.json` |
| `check_manifest` | `registry.py:205` | every manifest path of a dataset exists with the dataset's manifest id, else `RegistryError` |
| `check_pair` | `registry.py:215` | rejects scalar/energy-force and periodic mismatches; returns the charge handling of the pair |
| `get_experiment` | `registry.py:225` | spec of an id; unknown, dropped (E2h, E2i) and unregistered (E2j) ids raise |
| `expand` | `registry.py:239` | tasks = datasets x (models + no-charge rows on charge-varying sets) x seeds x sweep points |
| `build_parser` | `run.py:13` | `<id> --dry-run [--json] [--manifest]`, `--list` |
| `list_lines` | `run.py:23` | `id | status | task count | paper item` per id |
| `dry_run_lines` | `run.py:31` | header plus one line (or JSON record) per task |
| `main` | `run.py:40` | exit 0, or 2 with `error: ...` on stderr for a bad id, missing manifest entry or missing `--dry-run` |
