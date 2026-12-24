"""Command line for the E2 protocols: reads finished runs, predicts where a protocol needs predictions, writes protocol_<name>[_<tag>].json."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

from baselines.experiments.protocols import binding_curve as bc
from baselines.experiments.protocols import cutoff_sweep as cs
from baselines.experiments.protocols import dipeptide as dp
from baselines.experiments.protocols import learning_curve as lc
from baselines.experiments.protocols import sn2_generalization as sg
from baselines.experiments.protocols.schema import FILE_PREFIX, ProtocolResult, write_result

METRICS_FILE = "metrics.json"
FRACTION_FILE = "train_fraction.json"
CUTOFF_DIR = re.compile(r"_cutoff([0-9.]+)_s(\d+)$")
LONG_RANGE_FAMILIES = ("addon", "standalone")
SN2_COMPLEX_ATOMS = 6


class CliError(Exception):
    pass


def read_metrics(run_dir: str) -> dict:
    path = os.path.join(run_dir, METRICS_FILE)
    if not os.path.isfile(path):
        raise CliError(f"run {run_dir} has no {METRICS_FILE}; the run is missing or not evaluated yet")
    with open(path) as f:
        return json.load(f)


def _test_block(run_dir: str, metrics: dict) -> dict:
    if not isinstance(metrics.get("test"), dict):
        raise CliError(f"{os.path.join(run_dir, METRICS_FILE)} has no test block")
    return metrics["test"]


def load_export(data_dir: str) -> tuple[list, dict]:
    from baselines.export.extxyz import read_extxyz

    split_path = os.path.join(data_dir, "split.json")
    if not os.path.isfile(split_path):
        raise CliError(f"no export at {data_dir} (missing split.json)")
    with open(split_path) as f:
        record = json.load(f)
    return read_extxyz(os.path.join(data_dir, record["splits"]["test"]["file"])), record


def predict_run(args, run_dir: str, record: dict, frames: list) -> tuple[np.ndarray, list]:
    from baselines.evaluation.evaluate import predict
    from baselines.evaluation.run_eval import build_calculator
    from baselines.slurm.addons import backbone

    if args.calculator:
        import importlib

        module, _, func = args.calculator.partition(":")
        calculator = getattr(importlib.import_module(module), func)()
    else:
        try:
            calculator = build_calculator(backbone(args.model), record, run_dir, args.device)
        except Exception as e:  # noqa: BLE001 - any load failure means the run has no usable model
            raise CliError(f"cannot load a {args.model} model from {run_dir}: {type(e).__name__}: {e}") from e
    pred = predict(calculator, frames)
    return pred["energy"], pred["forces"]


def resolve_run(args) -> tuple[str, dict, list, dict]:
    """Fills model, seed and data_dir from the run's metrics.json unless given; returns run_dir, metrics, test frames, split.json."""
    if not os.path.isdir(args.run_dir):
        raise CliError(f"run directory {args.run_dir} does not exist")
    metrics = read_metrics(args.run_dir) if os.path.isfile(os.path.join(args.run_dir, METRICS_FILE)) else {}
    args.model = args.model or metrics.get("model")
    args.seed = metrics.get("seed") if args.seed is None else args.seed
    data_dir = args.data_dir or metrics.get("export_dir")
    if not args.model or not data_dir:
        raise CliError(f"{args.run_dir}: no {METRICS_FILE} to take the model and export directory from; pass --model and --data-dir")
    frames, record = load_export(data_dir)
    return args.run_dir, metrics, frames, record


def _dataset_ids(args, record: dict) -> list[str]:
    return args.dataset_id or [record["dataset"]]


def run_binding_curve(args) -> ProtocolResult:
    run_dir, _, frames, record = resolve_run(args)
    if args.coordinate == "sn2":
        keep = [i for i, a in enumerate(frames) if len(a) == SN2_COMPLEX_ATOMS]
        if not keep:
            raise CliError("no six-atom frame in the test file for the SN2 coordinate")
        frames = [frames[i] for i in keep]
        coordinate = bc.sn2_reaction_coordinate(np.array([a.positions for a in frames]), np.array([a.numbers for a in frames]))
    else:
        keep = list(range(len(frames)))
        missing = [i for i, a in enumerate(frames) if "distance" not in a.info]
        if missing:
            raise CliError("test frames carry no `distance` tag; the export is not a dimer export (use --coordinate sn2 for SN2)")
        coordinate = np.array([float(a.info["distance"]) for a in frames])
    energy, forces = predict_run(args, run_dir, record, frames)
    rng = tuple(args.test_range) if args.test_range else (None if args.coordinate == "sn2" else bc.BindingCurveConfig().test_range)
    cfg = bc.BindingCurveConfig(train_range=tuple(args.train_range) if args.train_range else bc.BindingCurveConfig().train_range, test_range=rng,
                                force_threshold_eV_per_A=args.force_threshold, box_A=args.box)
    return bc.binding_curve(frames, energy, forces, coordinate, args.model, args.seed, _dataset_ids(args, record), cfg)


def run_sn2_generalization(args) -> ProtocolResult:
    run_dir, _, frames, record = resolve_run(args)
    energy, forces = predict_run(args, run_dir, record, frames)
    return sg.sn2_generalization(frames, energy, forces, args.model, args.seed, _dataset_ids(args, record), record.get("dissimilar_counts"))


def run_dipeptide(args) -> ProtocolResult:
    run_dir, _, frames, record = resolve_run(args)
    if any("pair" not in a.info for a in frames):
        raise CliError("test frames carry no `pair` tag; the export is not a dipeptide export")
    energy, forces = predict_run(args, run_dir, record, frames)
    return dp.dipeptide_test(frames, energy, forces, [str(a.info["pair"]) for a in frames], args.model, args.seed, _dataset_ids(args, record), args.test_pair)


def _sweep_runs(args) -> list[tuple[str, dict]]:
    dirs = list(args.run_dir)
    if args.runs_glob:
        import glob

        dirs += sorted(glob.glob(args.runs_glob))
    if not dirs:
        raise CliError("no run directories: pass --run-dir DIR [DIR ...] and/or --runs-glob PATTERN")
    missing = [d for d in dirs if not os.path.isfile(os.path.join(d, METRICS_FILE))]
    if missing:
        raise CliError(f"{len(missing)} run(s) have no {METRICS_FILE}: {', '.join(missing)}")
    return [(d, read_metrics(d)) for d in dirs]


def _single_model(runs: list[tuple[str, dict]]) -> str:
    models = sorted({m["model"] for _, m in runs})
    if len(models) != 1:
        raise CliError(f"learning_curve needs the runs of one model, got {models}")
    return models[0]


def _n_train(run_dir: str, metrics: dict) -> int:
    path = os.path.join(run_dir, FRACTION_FILE)
    if os.path.isfile(path):
        with open(path) as f:
            return int(json.load(f)["n_train"])
    with open(os.path.join(metrics["export_dir"], "split.json")) as f:
        return int(json.load(f)["splits"]["train"]["n"])


def run_learning_curve(args) -> ProtocolResult:
    runs = _sweep_runs(args)
    entries = [{"n_train": _n_train(d, m), "seed": m.get("seed"), "metrics": _test_block(d, m)} for d, m in runs]
    ids = args.dataset_id or sorted({m["dataset"] for _, m in runs})
    try:
        return lc.learning_curve(entries, _single_model(runs), ids, args.metric)
    except (ValueError, KeyError) as e:
        raise CliError(f"learning_curve: {e}") from e


def run_cutoff_sweep(args) -> ProtocolResult:
    from baselines.experiments.registry import MODELS

    entries, runs = [], _sweep_runs(args)
    for d, m in runs:
        hit = CUTOFF_DIR.search(os.path.normpath(d))
        if not hit or m["model"] not in MODELS:
            raise CliError(f"{d}: directory name must end in _cutoff<value>_s<seed> and the model must be a registry model (got {m['model']!r})")
        entries.append({"model": m["model"], "long_range": MODELS[m["model"]].family in LONG_RANGE_FAMILIES, "cutoff_A": float(hit[1]),
                        "seed": int(hit[2]), "metrics": _test_block(d, m)})
    ids = args.dataset_id or sorted({m["dataset"] for _, m in runs})
    try:
        return cs.cutoff_sweep(entries, ids, cs.CutoffSweepConfig(tuple(args.cutoffs), args.metric))
    except (ValueError, KeyError) as e:
        raise CliError(f"cutoff_sweep: {e}") from e


RUNNERS = {"binding_curve": run_binding_curve, "sn2_generalization": run_sn2_generalization, "dipeptide": run_dipeptide,
           "learning_curve": run_learning_curve, "cutoff_sweep": run_cutoff_sweep}


def _common(p: argparse.ArgumentParser, sweep: bool) -> None:
    if sweep:
        p.add_argument("--run-dir", nargs="*", default=[], help="finished run directories (each holds metrics.json)")
        p.add_argument("--runs-glob", default=None, help="glob of further run directories, e.g. '$S/runs/*/E2k__*_random_charges_*_cutoff*_s*'")
    else:
        p.add_argument("--run-dir", required=True, help="finished run directory (trained model files; metrics.json gives model, seed and export dir)")
        p.add_argument("--data-dir", default=None, help="export directory with split.json and test.xyz (default: export_dir of the run's metrics.json)")
        p.add_argument("--model", default=None, help="model name (default: from metrics.json)")
        p.add_argument("--seed", type=int, default=None, help="seed recorded in the result (default: from metrics.json)")
        p.add_argument("--device", default="cuda")
        p.add_argument("--calculator", default=None, help="module:function returning an ASE calculator, replaces loading the model from the run")
    p.add_argument("--dataset-id", action="append", default=None, help="dataset id recorded in the result, repeatable (default: dataset of the export / runs)")
    p.add_argument("--tag", default=None, help="file name suffix: protocol_<protocol>_<tag>.json")
    p.add_argument("--out", default=None, help="output directory, or the file protocol_<protocol>[_<tag>].json (default: the run directory; required for sweeps)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m baselines.experiments.protocols.cli", description="Write the schema-valid protocol_<protocol>[_<tag>].json of a finished run or sweep.")
    sub = p.add_subparsers(dest="protocol", required=True)
    b = sub.add_parser("binding_curve", help="E2a dimers (--coordinate distance) and E2b SN2 (--coordinate sn2)")
    _common(b, False)
    b.add_argument("--coordinate", choices=("distance", "sn2"), default="distance", help="scan coordinate: the `distance` tag of the frames, or the SN2 reaction coordinate of six-atom frames")
    b.add_argument("--test-range", type=float, nargs=2, metavar=("LO", "HI"), default=None, help="default 12 15 for distance, all frames for sn2")
    b.add_argument("--train-range", type=float, nargs=2, metavar=("LO", "HI"), default=None, help="recorded only; default 5 12")
    b.add_argument("--force-threshold", type=float, default=bc.BindingCurveConfig().force_threshold_eV_per_A, help="eV/A")
    b.add_argument("--box", type=float, default=bc.BindingCurveConfig().box_A, help="recorded box edge in A")
    _common(sub.add_parser("sn2_generalization", help="E2b scores on all, six-atom and fragment test frames"), False)
    d = sub.add_parser("dipeptide", help="E2g glu-arg test pair")
    _common(d, False)
    d.add_argument("--test-pair", default=dp.TEST_PAIR)
    c = sub.add_parser("learning_curve", help="E2f/E2c: runs of one model at several --train-fraction values, run dirs hold metrics.json and train_fraction.json")
    _common(c, True)
    c.add_argument("--metric", default=lc.DEFAULT_METRIC)
    s = sub.add_parser("cutoff_sweep", help="E2k: runs whose directory names end in _cutoff<value>_s<seed>")
    _common(s, True)
    s.add_argument("--metric", default=cs.DEFAULT_METRIC)
    s.add_argument("--cutoffs", type=float, nargs="+", default=list(cs.CutoffSweepConfig().cutoffs_A))
    return p


def output_target(args, protocol: str) -> tuple[str, str | None]:
    """Directory and tag of the result file from --out, which may name the file itself."""
    if args.out and args.out.endswith(".json"):
        name = os.path.basename(args.out)
        stem = f"{FILE_PREFIX}{protocol}"
        if not (name == f"{stem}.json" or (name.startswith(f"{stem}_") and name.endswith(".json"))):
            raise CliError(f"--out file must be named {stem}[_<tag>].json, got {name}")
        tag = name[len(stem) + 1 : -len(".json")] or None
        return os.path.dirname(args.out) or ".", tag
    if args.out:
        return args.out, args.tag
    if args.protocol in ("learning_curve", "cutoff_sweep"):
        raise CliError(f"{args.protocol} combines several runs: --out is required")
    return args.run_dir, args.tag


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        directory, tag = output_target(args, args.protocol)
        result = RUNNERS[args.protocol](args)
        path = write_result(result, directory, tag)
    except (CliError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
