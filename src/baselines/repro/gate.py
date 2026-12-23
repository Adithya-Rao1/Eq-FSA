"""Reproduction gate runner: compares a run's metrics.json with a references.yaml entry and writes a PASS, DEVIATES, FAIL or REFUSED report (exit 0, 4, 1, 3; 2 for unusable input)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml

from baselines.repro.checks import gaff, reasons, report, rules, tolerances
from baselines.repro.checks.runs import GateError, Run, load_run
from baselines.repro.checks.specs import G4_SETS, G7_SPEC, GATES, SPECS, specs_for
from baselines.repro.checks.units import UnitError

REFERENCES = Path(__file__).resolve().parent / "references.yaml"


def load_references(path: str | None = None, comparability: str | None = None) -> dict:
    """{reference id: entry with its gate id under `gate` and its comparability fields}."""
    with open(path or REFERENCES) as f:
        data = yaml.safe_load(f)
    refs = {ref["id"]: {**ref, "gate": gate} for gate, block in data["gates"].items() for ref in block["references"]}
    return reasons.attach(refs, reasons.load_comparability(comparability))


def resolve_g4_dirs(run_dir: str | None, sr_run_dir: str | None) -> tuple[str | None, str | None]:
    """(LR dir, SR dir): --sr-run-dir names the SR run explicitly; otherwise --run-dir holds the `lr/` and `sr/` subfolders."""
    if run_dir is None:
        return None, sr_run_dir
    if sr_run_dir:
        return (run_dir if os.path.isfile(os.path.join(run_dir, "metrics.json")) else os.path.join(run_dir, "lr")), sr_run_dir
    if os.path.isfile(os.path.join(run_dir, "metrics.json")):
        return run_dir, None
    lr, sr = os.path.join(run_dir, "lr"), os.path.join(run_dir, "sr")
    missing = [d for d in (lr, sr) if not os.path.isfile(os.path.join(d, "metrics.json"))]
    if missing:
        raise GateError(f"G4 needs --sr-run-dir, or a --run-dir with lr/metrics.json and sr/metrics.json; missing: {missing}")
    return lr, sr


def select_ids(gate: str, run: Run | None, reference_id: str | None) -> list[str]:
    specs = specs_for(gate)
    if reference_id:
        if reference_id not in specs:
            raise GateError(f"{reference_id!r} is not a reference of {gate} with a pass rule; choose from {sorted(specs)}")
        return [reference_id]
    if run is None:
        return list(specs)
    return [rid for rid, sp in specs.items() if (not sp.models or run.model in sp.models) and sp.matches_dataset(run.dataset)]


def _ref(refs: dict, rid: str) -> dict:
    if rid not in refs:
        raise GateError(f"reference {rid} is not in the references file")
    return refs[rid]


def _g4(refs: dict, run: Run, sr: Run | None, reference_id: str | None, overrides: dict, ratio_factor: float | None) -> list[dict]:
    if sr is None:
        return [rules.base_check("G4-pair", ["G4 needs the short-range MACE run: --sr-run-dir, or a --run-dir holding lr/ and sr/"])]
    group = next((g for g in G4_SETS if reference_id and reference_id.startswith(f"G4-{g}-")), None)
    group = group or next((g for g, d in G4_SETS.items() if re.fullmatch(d, run.dataset or "")), None)
    if group is None:
        return [rules.base_check("G4-pair", [f"dataset {run.dataset!r} is not one of {list(G4_SETS.values())} (export dataset ids)"])]
    lr_id, sr_id = f"G4-{group}-lr-force", f"G4-{group}-sr-force"
    tol = tolerances.resolve(lr_id, "G4", refs[lr_id], overrides)
    return [rules.paired(_ref(refs, lr_id), _ref(refs, sr_id), SPECS[lr_id], SPECS[sr_id], run, sr, tol, ratio_factor)]


def evaluate(gate: str, run: Run | None, refs: dict, opts: dict) -> list[dict]:
    overrides, rid = opts["overrides"], opts.get("reference_id")
    if gate == "G4":
        return _g4(refs, run, opts.get("sr"), rid, overrides, opts.get("ratio_factor"))
    if gate == "G7":
        if opts.get("baseline") is None:
            return [rules.base_check("G7-baseline", ["G7 needs --baseline-metrics"])]
        return [rules.regression(run, opts["baseline"], tolerances.resolve("G7-baseline", "G7", None, overrides), G7_SPEC)]
    ids = select_ids(gate, run, rid)
    if not ids and run is not None:
        return [rules.base_check(f"{gate}-no-match", [f"run model {run.model!r} and dataset {run.dataset!r} match no {gate} reference"])]
    checks = []
    for ref_id in ids:
        ref, spec = _ref(refs, ref_id), SPECS[ref_id]
        if spec.rule == "gaff":
            if rid or opts.get("freesolv_file"):
                checks.append(gaff.gaff_check(ref, opts.get("freesolv_file"), run, tolerances.resolve(ref_id, gate, ref, overrides), opts.get("loader") or gaff.default_loader))
        elif run is None:
            continue
        elif spec.rule == "exact":
            mode = opts.get("mode", "eval")
            if opts.get("reference_metrics") is None:
                checks.append(rules.base_check(ref_id, ["G3 needs --reference-metrics (the stored evaluation of the shipped checkpoint)"], ref))
            else:
                checks.append(rules.exact(ref, spec, run, opts["reference_metrics"], tolerances.resolve(ref_id, gate, ref, overrides, "" if mode == "eval" else "retrain"), mode))
        else:
            fn = rules.band if spec.rule == "band" else rules.within
            checks.append(fn(ref, spec, run, tolerances.resolve(ref_id, gate, ref, overrides)))
    return checks


def run_gate(gate: str, run_dir: str | None, *, reference_id: str | None = None, references: str | None = None, tolerances_file: str | None = None,
             allow_dirty: bool = False, require_confirmed: bool = False, require_image_digest: bool = False, sr_run_dir: str | None = None, comparability: str | None = None,
             reference_metrics: str | None = None, baseline_metrics: str | None = None, mode: str = "eval", freesolv_file: str | None = None,
             ratio_factor: float | None = None, loader=None) -> dict:
    if gate not in GATES:
        raise GateError(f"unknown gate {gate!r}; expected one of {GATES}")
    if run_dir is None and not (gate == "G6" and freesolv_file):
        raise GateError(f"{gate} needs --run-dir")
    if gate == "G4":
        run_dir, sr_run_dir = resolve_g4_dirs(run_dir, sr_run_dir)
    kw = {"allow_dirty": allow_dirty, "require_image_digest": require_image_digest}
    run = load_run(run_dir, **kw) if run_dir else None
    others = {"sr": load_run(sr_run_dir, **kw) if sr_run_dir else None,
              "reference_metrics": load_run(reference_metrics, provenance=False) if reference_metrics else None,
              "baseline": load_run(baseline_metrics, provenance=False) if baseline_metrics else None}
    opts = {"overrides": tolerances.load_overrides(tolerances_file), "reference_id": reference_id, "mode": mode, "freesolv_file": freesolv_file,
            "ratio_factor": ratio_factor, "loader": loader, **others}
    run_refusals = [r for r in (run.refusals if run else [])] + [f"SR run: {r}" for r in (others["sr"].refusals if others["sr"] else [])]
    checks = [] if run_refusals else evaluate(gate, run, load_references(references, comparability), opts)
    if require_confirmed:
        for c in checks:
            t = c.get("tolerance") or {}
            if c["status"] in (rules.PASS, rules.FAIL, rules.DEVIATES) and t.get("kind") != "none" and not t.get("confirmed"):
                c.update(status=rules.REFUSED, refusal_kind="tolerance_unconfirmed", reasons=c["reasons"] + [f"tolerance source is {t.get('source')!r}: not confirmed by the user (--tolerances)"])
    warnings = sorted({w for r in (run, others["sr"]) if r for w in r.warnings})
    runs = {"run": run.summary() if run else None, "sr_run": others["sr"].summary() if others["sr"] else None}
    return report.build(gate, runs, checks, run_refusals, warnings)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m baselines.repro.gate", description="Compare a run's metrics.json with a verified reference and write a gate report.")
    p.add_argument("gate", nargs="?", choices=GATES)
    p.add_argument("--run-dir", help="run directory holding metrics.json; for G4 the long-range run, or a folder with lr/ and sr/ subfolders")
    p.add_argument("--reference-id")
    p.add_argument("--out", help="report path (default <run-dir>/gate_<gate>.json); a .md summary is written beside it")
    p.add_argument("--references", help="alternative references.yaml (tests)")
    p.add_argument("--tolerances", help="JSON or YAML file {reference id or gate: {kind, value, ...}}; entries count as confirmed by the user")
    p.add_argument("--allow-dirty", action="store_true", help="accept git_dirty runs (local tests only)")
    p.add_argument("--require-confirmed-tolerance", action="store_true", help="refuse when the tolerance is a default or a proposal")
    p.add_argument("--require-image-digest", action="store_true")
    p.add_argument("--sr-run-dir", help="G4: the short-range MACE run (not needed when --run-dir holds lr/ and sr/)")
    p.add_argument("--comparability", help="alternative comparability.yaml (tests)")
    p.add_argument("--ratio-factor", type=float, help="G4: also require the SR/LR ratio within this factor of the reference ratio")
    p.add_argument("--reference-metrics", help="G3: stored metrics.json of the shipped-checkpoint evaluation")
    p.add_argument("--mode", choices=("eval", "retrain"), default="eval", help="G3")
    p.add_argument("--baseline-metrics", help="G7: stored metrics.json of the pre-refactor run")
    p.add_argument("--freesolv-file", help="G6: FreeSolv database.txt")
    p.add_argument("--selftest", action="store_true", help="run every gate type on synthetic files with known verdicts")
    p.add_argument("--show-tolerances", action="store_true", help="print the default and proposed tolerances")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        from baselines.repro.checks.selftest import run_selftest

        return run_selftest()
    if args.show_tolerances:
        print(json.dumps(tolerances.DEFAULTS, indent=1))
        return 0
    if not args.gate:
        build_parser().error("a gate id is required")
    out = args.out or os.path.join(args.run_dir or ".", f"gate_{args.gate}.json")
    try:
        result = run_gate(args.gate, args.run_dir, reference_id=args.reference_id, references=args.references, tolerances_file=args.tolerances,
                          allow_dirty=args.allow_dirty, require_confirmed=args.require_confirmed_tolerance, require_image_digest=args.require_image_digest,
                          sr_run_dir=args.sr_run_dir, comparability=args.comparability, reference_metrics=args.reference_metrics, baseline_metrics=args.baseline_metrics, mode=args.mode,
                          freesolv_file=args.freesolv_file, ratio_factor=args.ratio_factor)
    except (GateError, UnitError, OSError, yaml.YAMLError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        report.write({"gate": args.gate, "verdict": "ERROR", "exit_code": 2, "blocks_production": True, "reasons": [str(e)], "warnings": [], "runs": {}, "checks": [], "tolerances_unconfirmed": []}, out)
        return report.EXIT_CODES["ERROR"]
    md = report.write(result, out)
    print(report.markdown(result))
    print(f"report: {out}\nsummary: {md}")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
