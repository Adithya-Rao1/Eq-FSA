# report

Aggregation of benchmark results into Markdown and LaTeX tables and PNG/PDF figures: `aggregate.py` for E1 metrics.json files, and `schema_reader.py`, `e2_tables.py`, `e4_tables.py`, `figures.py` for E2 and E4 from protocol JSON records. Every table lists expected models x seeds and marks gaps MISSING; all numbers come from our runs.

Input is the `protocol_<name>[_<tag>].json` files of `experiments/protocols/schema.py` (validated; the reader adds nothing the schema lacks) plus plain `metrics.json` through `record_from_metrics_json`. The experiment id is the prefix before `__` of the nearest ancestor directory (registry task ids `<id>__<model>_<dataset><sweep>_s<seed>`); the dataset is `dataset_ids[0]`.

Metric keys: nested metric blocks are flattened as `<key>_<block>` (`all` keeps the bare key), so the SN2 blocks give `force_mae_meV_per_A_six_atom` and `energy_mae_meV_per_atom_fragment`. `binding_tail_mae_meV` is the test-region (12-15 A) energy MAE in meV per frame, `learning_curve_slope` is `loglog_slope`. Curves come from `details`: `binding_curve` and `binding_curve_reference` from `points` (predicted and reference energy against the scan coordinate), `learning_curve` from `points` (n_train against the seed-mean error), `cutoff_sweep` from `mean_by_cutoff`. The reference series of a figure is the model `reference`.

Seedless files (seed null: `learning_curve`, and `cutoff_sweep` with model `all`) are pooled over seeds already and no seed is invented for them. A cutoff-sweep file becomes one seedless Record per swept model and is filed under the E2 table of its dataset (`random_charges` E2c, `nacl_liquid` E2d, `water*` E2f; other datasets keep the id of the run directory). A table cell takes the seeded values when there are any; otherwise the per-seed samples the file kept (cutoff sweep, so mean and std are exact and n is the number of seeds) or the pooled value with n set to the seeds it pooled (learning-curve slope, no std). A model with only seedless records is not flagged for missing seeds, only for missing metrics.

E4 metric names are `mae_kcal_per_mol`, `rmse_kcal_per_mol`, `mae_meV`, `rmse_meV`; the bundled GAFF column is model `gaff_column`.

| Function | Location | Implements |
|---|---|---|
| `other_experiment` | report/aggregate.py:38 | phase directory of an E2/E3/E4/E5 run, counted and pointed at its own report command instead of listed as unusable |
| `parse_run_name` | report/aggregate.py:43 | run directory name to model, family, instance, seed |
| `collect` | report/aggregate.py:56 | metrics.json files under runs/<phase>/<run> |
| `per_instance` | report/aggregate.py:97 | mean and sample std over seeds per (model, instance) |
| `macro` | report/aggregate.py:115 | per-seed mean over a family's instances, common seeds only |
| `missing` | report/aggregate.py:138 | groups with fewer than the expected seeds |
| `markdown_table` | report/aggregate.py:149 | Markdown table of mean ± std cells |
| `latex_table` | report/aggregate.py:161 | LaTeX table of macro averages |
| `write_reports` | report/aggregate.py:178 | report.md, tables.tex, per_run.csv |
| `main` | report/aggregate.py:209 | CLI |
| `flatten_metrics` | report/schema_reader.py:37 | numeric metrics plus nested blocks as `<key>_<block>` |
| `experiment_id_from_path` | report/schema_reader.py:46 | id before `__` of the nearest run directory |
| `records_from_result` | report/schema_reader.py:72 | one result to Records, curves mapped from `details`, cutoff sweeps split per model |
| `read_records` | report/schema_reader.py:90 | all `protocol_*.json` under a directory plus problem list |
| `record_from_metrics_json` | report/schema_reader.py:102 | nested ML or flat classical metrics.json to `Record` |
| `learning_curve_slope` | report/e2_tables.py:80 | slope of log10(error) vs log10(n_train), least squares |
| `metric_value` | report/e2_tables.py:87 | metric of a record, slope derived from the curve when absent |
| `build_table` | report/e2_tables.py:116 | mean, sample std and n per model and column; gaps listed for missing models, seeds and metrics |
| `format_cell` | report/e2_tables.py:149 | `mean ± std (n=k)`, `(n=k/N)` when short, MISSING when empty |
| `to_markdown` | report/e2_tables.py:161 | Markdown table with units in headers and the gap list |
| `to_latex` | report/e2_tables.py:176 | LaTeX tabular |
| `write_tables` | report/e2_tables.py:185 | writes `<stem>.md` and `<stem>.tex` |
| `write_e2_reports` | report/e2_tables.py:193 | one table per E2a-E2g |
| `e4_specs` | report/e4_tables.py:15 | one table spec per dataset and split kind |
| `gaff_column_record_metrics` | report/e4_tables.py:20 | strips the gaff_ prefix from `gaff_column_metrics` keys |
| `write_e4_reports` | report/e4_tables.py:25 | one table per dataset and split kind |
| `curve_series` | report/figures.py:25 | mean and sample std over seeds of a named curve per model |
| `plot_curves` | report/figures.py:46 | line plot with std bands, reference dashed, missing models in the legend, PNG and PDF |
| `binding_curve_figure` | report/figures.py:80 | binding energy vs distance with the reference |
| `learning_curve_figure` | report/figures.py:85 | force MAE vs n_train, log-log |
| `cutoff_sweep_figure` | report/figures.py:90 | force MAE vs cutoff, log y |

### Command line (`cli.py`)

```
python -m baselines.report.cli e2-tables --results-root DIR --out DIR [--strict]
```

```
python -m baselines.report.cli e4-tables --results-root DIR --out DIR [--strict]
```

```
python -m baselines.report.cli figures --results-root DIR --out DIR [--strict]
```

`e2-tables` reads every `protocol_*.json` under the root and writes `e2_tables.md` and `e2_tables.tex`. `e4-tables` builds the E4 records from the solvation-head `metrics.json` files (model `solvation_<backbone>` becomes `<backbone>`, `seed`, `dataset` and `split_kind` from the file, plus a `gaff_column` record when the file carries `gaff_column_test`; other `metrics.json` files are skipped) and writes `e4_tables.md` and `e4_tables.tex`. `figures` writes `<kind>_<id>_<dataset>.png` and `.pdf` for each curve kind (binding curve E2a and E2b, learning curve E2c and E2f, cutoff sweep E2c, E2d and E2f) that has records. Each prints `N records; M problems` and the written paths; unreadable files are listed on stderr and fail the run only with `--strict`; a missing root exits 2.

| Function | Location | Implements |
|---|---|---|
| `build_e4_records` | report/cli.py:20 | solvation-head `metrics.json` files to E4 records, with the `gaff_column` records |
| `figure_jobs` | report/cli.py:38 | curve kind, experiment id and dataset triples that have data |
| `write_figures` | report/cli.py:48 | PNG and PDF per job |
| `build_parser` | report/cli.py:55 | `e2-tables`, `e4-tables`, `figures` with `--results-root`, `--out`, `--strict` |
| `main` | report/cli.py:65 | dispatch, counts, exit code |
