"""CLI for the experiment registry: list ids, or print the full task list of one id (dry run)."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Optional

from baselines.experiments.registry import EXPERIMENTS, RegistryError, expand, get_experiment, load_manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Experiment registry: --list shows all ids, <id> --dry-run prints the task list.")
    p.add_argument("experiment", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true", help="with --dry-run: one JSON record per task")
    p.add_argument("--manifest", default=None, help="data manifest to validate against (default: the e2_longrange manifest)")
    return p


def list_lines(manifest: dict) -> list[str]:
    lines = []
    for exp_id, spec in EXPERIMENTS.items():
        status = "deferred" if spec.deferred else "ready"
        lines.append(f"{exp_id} | {status} | {len(expand(exp_id, manifest))} tasks | {spec.paper_item}")
    return lines


def dry_run_lines(exp_id: str, manifest: dict, as_json: bool) -> list[str]:
    tasks = expand(exp_id, manifest)
    if as_json:
        return [json.dumps({**asdict(t), "task_id": t.task_id}, sort_keys=True) for t in tasks]
    spec = get_experiment(exp_id)
    head = f"# {exp_id}: {spec.paper_item}: {len(tasks)} tasks" + (" [deferred: spec only, not scheduled]" if spec.deferred else "")
    return [head, *(t.line() for t in tasks)]


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.list:
            print("\n".join(list_lines(manifest)))
            return 0
        if not args.experiment:
            raise RegistryError("give an experiment id or --list")
        if not args.dry_run:
            get_experiment(args.experiment)
            raise RegistryError(f"only --dry-run is available here; queue the tasks with python -m baselines.slurm.campaign --phase phase5_{args.experiment.lower()} (see docs/slurm_e2_phases.md)")
        print("\n".join(dry_run_lines(args.experiment, manifest, args.json)))
    except RegistryError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
