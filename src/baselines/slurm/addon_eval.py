"""run_eval for the add-on models: same arguments and metrics.json, calculators from the add-on trainer modules."""
from __future__ import annotations

import argparse
import importlib
import json

from baselines.evaluation import run_eval

CALCULATOR_KIND = {"mace": "model_file", "painn": "run_dir"}  # how each base's calculator locates the trained weights


def build_calculator(model: str, record: dict, run_dir: str, device: str):
    base, _, kind = model.partition("_")
    if base not in CALCULATOR_KIND or kind not in ("les", "rsa", "ewald"):
        raise ValueError(f"not an add-on model: {model!r}")
    module = importlib.import_module(f"baselines.trainers.{model}")
    if CALCULATOR_KIND[base] == "model_file":
        return module.load_calculator(module.final_model_path(run_dir), device)
    return module.load_calculator(run_dir, device)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    run_eval.build_calculator = build_calculator  # evaluate_run resolves the calculator through this module attribute
    result = run_eval.evaluate_run(a.model, a.data_dir, a.run_dir, a.device, a.seed, a.out)
    print(json.dumps({k: (v if not isinstance(v, dict) else {m: v[m] for m in v if "mae" in m}) for k, v in result.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
