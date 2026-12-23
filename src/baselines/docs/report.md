# report

Aggregation of benchmark results into Markdown and LaTeX tables and PNG/PDF figures: `aggregate.py` for E1 metrics.json files, and `schema_reader.py`, `e2_tables.py`, `e4_tables.py`, `figures.py` for E2 and E4 from protocol JSON records. Every table lists expected models x seeds and marks gaps MISSING; all numbers come from our runs.

Assumed protocol JSON shape (to be reconciled with `experiments/protocols/schema.py`): `{schema_version, protocol, experiment_id, model, dataset, seed, split, metrics{name: float}, curves{name: {x: [...], y: [...]}}}`. Required keys: `experiment_id`, `model`, `seed`, `metrics`. E4 metric names are `mae_kcal_per_mol`, `rmse_kcal_per_mol`, `mae_meV`, `rmse_meV`; the bundled GAFF column is model `gaff_column`. Curve names are `binding_curve`, `learning_curve`, `cutoff_sweep`; the reference curve is a record with model `reference`.

| Function | Location | Implements |
|---|---|---|
| `parse_run_name` | report/aggregate.py:30 | run directory name to model, family, instance, seed |
| `collect` | report/aggregate.py:43 | metrics.json files under runs/<phase>/<run> |
| `per_instance` | report/aggregate.py:77 | mean and sample std over seeds per (model, instance) |
| `macro` | report/aggregate.py:95 | per-seed mean over a family's instances, common seeds only |
| `missing` | report/aggregate.py:118 | groups with fewer than the expected seeds |
| `markdown_table` | report/aggregate.py:129 | Markdown table of mean ± std cells |
| `latex_table` | report/aggregate.py:141 | LaTeX table of macro averages |
| `write_reports` | report/aggregate.py:158 | report.md, tables.tex, per_run.csv |
| `main` | report/aggregate.py:186 | CLI |
| `parse_record` | report/schema_reader.py:31 | protocol JSON dict to `Record`, rejects missing keys |
| `read_records` | report/schema_reader.py:42 | all protocol JSONs under a directory plus problem list |
| `record_from_metrics_json` | report/schema_reader.py:60 | nested ML or flat classical metrics.json to `Record` |
| `learning_curve_slope` | report/e2_tables.py:80 | slope of log10(error) vs log10(n_train), least squares |
| `metric_value` | report/e2_tables.py:87 | metric of a record, slope derived from the curve when absent |
| `build_table` | report/e2_tables.py:105 | mean, sample std and n per model and column; gaps listed for missing models, seeds and metrics |
| `format_cell` | report/e2_tables.py:132 | `mean ± std (n=k)`, `(n=k/N)` when short, MISSING when empty |
| `to_markdown` | report/e2_tables.py:144 | Markdown table with units in headers and the gap list |
| `to_latex` | report/e2_tables.py:159 | LaTeX tabular |
| `write_tables` | report/e2_tables.py:168 | writes `<stem>.md` and `<stem>.tex` |
| `write_e2_reports` | report/e2_tables.py:176 | one table per E2a-E2g |
| `e4_specs` | report/e4_tables.py:15 | one table spec per dataset and split kind |
| `gaff_column_record_metrics` | report/e4_tables.py:20 | strips the gaff_ prefix from `gaff_column_metrics` keys |
| `write_e4_reports` | report/e4_tables.py:25 | one table per dataset and split kind |
| `curve_series` | report/figures.py:25 | mean and sample std over seeds of a named curve per model |
| `plot_curves` | report/figures.py:41 | line plot with std bands, reference dashed, missing models in the legend, PNG and PDF |
| `binding_curve_figure` | report/figures.py:75 | binding energy vs distance with the reference |
| `learning_curve_figure` | report/figures.py:80 | force MAE vs n_train, log-log |
| `cutoff_sweep_figure` | report/figures.py:85 | force MAE vs cutoff, log y |
