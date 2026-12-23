"""Entry point `python -m baselines.slurm.solvation_run --head-module <module> <head args>`: runs one E4 solvation head CLI."""
from __future__ import annotations

import argparse
import importlib


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head-module", required=True, help="e.g. baselines.trainers.solvation_mace")
    own, rest = p.parse_known_args(argv)
    return importlib.import_module(own.head_module).main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
