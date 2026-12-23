"""Command line for the E2 and E4 tables and the figures: one result tree in, one output directory out."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from baselines.report import figures
from baselines.report.e2_tables import write_e2_reports
from baselines.report.e4_tables import GAFF_COLUMN, gaff_column_record_metrics, write_e4_reports
from baselines.report.schema_reader import Record, read_records, record_from_metrics_json

E4_ID = "E4"
SOLVATION_PREFIX = "solvation_"
FIGURES = (("binding_curve", figures.binding_curve_figure, ("E2a", "E2b")), ("learning_curve", figures.learning_curve_figure, ("E2c", "E2f")),
           ("cutoff_sweep", figures.cutoff_sweep_figure, ("E2c", "E2d", "E2f")))


def build_e4_records(results_root: str) -> tuple[list[Record], list[str]]:
    """One record per solvation-head metrics.json, plus a gaff_column record per file that carries the bundled GAFF column; other metrics.json files are skipped."""
    records, skipped = [], []
    for path in sorted(Path(results_root).rglob("metrics.json")):
        try:
            m = json.loads(path.read_text())
            if not (str(m.get("model", "")).startswith(SOLVATION_PREFIX) and "split_kind" in m):
                continue
            model = m["model"].removeprefix(SOLVATION_PREFIX)
            records.append(record_from_metrics_json(str(path), E4_ID, model, m["seed"], m["dataset"], m["split_kind"]))
            if isinstance(m.get("gaff_column_test"), dict):
                gaff = gaff_column_record_metrics(m["gaff_column_test"])
                records.append(Record(E4_ID, GAFF_COLUMN, m["seed"], m["dataset"], m["split_kind"], metrics=gaff, path=str(path)))
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as e:
            skipped.append(f"{path}: {e}")
    return records, skipped


def figure_jobs(records: list) -> list[tuple]:
    """(kind, function, experiment id, dataset) for every curve kind that has records under that id and dataset."""
    jobs = []
    for kind, fn, ids in FIGURES:
        for eid in ids:
            for dataset in sorted({r.dataset for r in records if r.experiment_id == eid and kind in r.curves}):
                jobs.append((kind, fn, eid, dataset))
    return jobs


def write_figures(records: list, out_dir: str) -> list[str]:
    paths = []
    for kind, fn, eid, dataset in figure_jobs(records):
        paths += fn(records, eid, str(Path(out_dir) / f"{kind}_{eid}_{dataset}"), dataset)
    return paths


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m baselines.report.cli", description="E2 and E4 tables and figures from a result tree.")
    p.add_argument("command", choices=("e2-tables", "e4-tables", "figures"),
                   help="e2-tables: protocol_*.json to e2_tables.md/.tex; e4-tables: solvation-head metrics.json to e4_tables.md/.tex; figures: PNG and PDF per curve kind, experiment id and dataset")
    p.add_argument("--results-root", required=True, help="directory searched recursively (e.g. $S/runs)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--strict", action="store_true", help="exit 1 when a result file was unreadable or invalid")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.results_root).is_dir():
        print(f"error: results root {args.results_root} is not a directory", file=sys.stderr)
        return 2
    if args.command == "e4-tables":
        records, problems = build_e4_records(args.results_root)
    else:
        records, problems = read_records(args.results_root)
    print(f"{len(records)} records; {len(problems)} problems")
    for line in problems:
        print(f"problem: {line}", file=sys.stderr)
    if args.command == "e2-tables":
        print(write_e2_reports(records, args.out))
    elif args.command == "e4-tables":
        print(write_e4_reports(records, args.out))
    else:
        paths = write_figures(records, args.out)
        print(f"{len(paths)} figure files" + "".join(f"\n{p}" for p in paths))
    return 1 if problems and args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
