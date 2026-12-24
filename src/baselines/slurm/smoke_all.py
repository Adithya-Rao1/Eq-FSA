"""End-to-end smoke test of every registry experiment id at tiny scale: render, queue worker, train, evaluate, protocol steps, check_outputs, report."""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass

EXPORT = "phase5_e2_export"
E1_EXPORT = "phase1_export"
E1_TRAIN = {"spice": "phase2_train_spice", "ani1x": "phase2_train_ani1x"}
FRACTION = "--train-fraction 0.05"
HEADS = ("solvation_schnet", "solvation_painn", "solvation_mace", "solvation_nequip", "solvation_allegro", "solvation_equiformerv2")


@dataclass(frozen=True)
class Stage:
    phase: str
    args: tuple = ()
    cpu: bool = False
    render: tuple = ()  # campaign flags that check_outputs does not take
    check: tuple = ()


@dataclass(frozen=True)
class Case:
    exp: str
    model: str
    dataset: str
    stages: tuple
    needs: tuple = ()  # paths under $S/data (or src/... of the repo) that must exist
    epochs: int = 1


def e2(exp, model, dataset, train, protocol=None, models=None, needs=(), frac=True, epochs=1, extra=(), adapter=""):
    ds = ("--datasets", dataset)
    stages = [Stage(EXPORT, ds + ("--only", exp), True), Stage(train, ds + ("--models", *(models or (model,))), render=((f"--extra-adapter-args={FRACTION} {adapter}".strip(),) if frac else ()) + extra)]
    if protocol:
        stages.append(Stage(protocol, ds + ("--models", *(models or (model,))), True))
    return Case(exp, model, dataset, tuple(stages), needs, epochs)


def e1(model, family, instance, caps, needs, models=None, epochs=1):
    ds = ("--datasets", family)
    cap = ("--cap", caps)
    return Case("E1", model, instance, (Stage(E1_EXPORT, ds + ("--only", instance), True, cap, cap),
                                         Stage(E1_TRAIN.get(family, "phase2_train_calibration"), ds + ("--models", *(models or (model,)), "--only", instance), False, cap, cap)), needs, epochs)


def e4(model, dataset, needs):
    return Case("E4", model, dataset, (Stage("phase4_e4_heads", ("--models", model, "--datasets", dataset)),), needs, 1)


def build_cases() -> list[Case]:
    L = "longrange"
    sol = ("src/stage_1/FreeSolv/database.txt",)
    both = (*sol, "src/stage_1/solvatum/solvatum/data/solvatum.sdf")
    return [
        e1("schnet", "rmd17", "rmd17:aspirin", "rmd17=200,20,50", ("rmd17/npz_data",)),
        e1("painn_les", "rmd17", "rmd17:aspirin", "rmd17=200,20,50", ("rmd17/npz_data",)),
        e1("mace", "rmd17", "rmd17:aspirin", "rmd17=200,20,50", ("rmd17/npz_data",)),
        e1("nequip", "rmd17", "rmd17:aspirin", "rmd17=200,20,50", ("rmd17/npz_data",)),
        e1("allegro", "rmd17", "rmd17:aspirin", "rmd17=200,20,50", ("rmd17/npz_data",)),
        e1("equiformerv2", "rmd17", "rmd17:aspirin", "rmd17=200,20,50", ("rmd17/npz_data",)),
        e1("schnet", "qm9", "qm9", "qm9=300,50,50", ("qm9/uncharacterized.txt",)),
        e1("painn_ewald", "spice", "spice", "spice=300,50,50", ("spice/SPICE.hdf5",)),
        e1("schnet", "md22", "md22:Ac-Ala3-NHMe", "md22=200,20,50", ("md22",)),
        e1("schnet", "ani1x", "ani1x", "ani1x=200,20,50", ("ani1x",)),
        e2("E2a", "schnet", "dimer_CC", "phase5_e2a", needs=(f"{L}/e2a_dimers/train-id0.xyz",), frac=False),
        e2("E2a", "painn_les", "dimer_PP", "phase5_e2a", needs=(f"{L}/e2a_dimers/train-id5.xyz",), frac=False),
        e2("E2b", "painn_les", "sn2", "phase5_e2b", models=("painn_les", "schnet_nocharge"), needs=(f"{L}/e2b/sn2_reactions.npz",)),
        e2("E2c", "schnet", "random_charges", "phase5_e2c", models=("schnet", "painn_rsa", "lode", "lorem"), needs=(f"{L}/e2c_random_charge/random_charge.xyz",)),
        e2("E2c", "mace_les", "random_charges", "phase5_e2c", adapter="--batch-size 2", needs=(f"{L}/e2c_random_charge/random_charge.xyz",)),
        e2("E2d", "painn_ewald", "nacl_liquid", "phase5_e2d", models=("painn_ewald", "schnet"), needs=(f"{L}/e2d/ML_AB_NaCl_liquid",)),
        e2("E2e", "schnet", "ko_c10", "phase5_e2e", models=("schnet", "schnet_nocharge", "hdnnp4g", "lode", "lorem"), needs=(f"{L}/e2e_ko/both.xyz",)),
        e2("E2e", "painn_rsa", "ko_nacl", "phase5_e2e", needs=(f"{L}/e2e_ko/NaCl.xyz",)),
        e2("E2f", "schnet", "water_rpbe", "phase5_e2f", protocol="phase5_e2f_curve", frac=False, needs=(f"{L}/e2f_water_rpbe/H2O_RPBE-D3.xyz",)),
        e2("E2g", "schnet", "dipeptides", "phase5_e2g", needs=(f"{L}/e2g_dipeptides_crosscheck/spice-dipep-dipolar_test.xyz",)),
        e2("E2k", "schnet", "random_charges", "phase5_e2k", protocol="phase5_e2k_sweep", needs=(f"{L}/e2c_random_charge/random_charge.xyz",)),
        Case("E3", "schnet", "rmd17:aspirin", (Stage(E1_EXPORT, ("--datasets", "rmd17", "--only", "rmd17:aspirin"), True),
                                              Stage("phase5_e3", ("--only", "schnet", "rmd17:aspirin"), False, ("--allow-deferred",), ("--allow-deferred",))), ("rmd17/npz_data",)),
        *(e4(h, "freesolv", sol) for h in HEADS),
        e4("solvation_schnet", "solvtum", both),
        e4("solvation_painn", "combined", both),
        Case("E5", "-", "-", (), (), 0),
    ]


def case_id(c: Case) -> str:
    return f"{c.exp}.{c.model}.{c.dataset.replace(':', '-')}"


def commands(c: Case, ctx: argparse.Namespace) -> list[tuple[str, list[str]]]:
    root, repo = ctx.scratch_root, ctx.repo_dir
    cid, out = case_id(c), []
    common = ["--scratch-root", root, "--seeds", "0", "--spice-file", "SPICE.hdf5"]
    for st in c.stages:
        q, o = f"{root}/smoke/queue/{cid}/{st.phase}", f"{root}/smoke/campaign/{cid}/{st.phase}"
        render = ["python3", "-m", "baselines.slurm.campaign", "--phase", st.phase, *common, "--repo-dir", repo, "--out-dir", o, "--queue-dir", q,
                  "--epochs", str(c.epochs), "--workers", "1", "--worker-gpus", "1", "--worker-cpus-per-gpu", "4", "--worker-mem-per-gpu", "16G",
                  "--cpu-workers", "1", *st.args, *st.render, *st.check]
        out += [(f"render {st.phase}", render),
                (f"worker {st.phase}", ["python3", "-m", "baselines.slurm.worker", "--queue", q, "--resource", "cpu" if st.cpu else "gpu",
                                        "--idle-exit-minutes", "1", "--cpus-per-slot", "4"]),
                (f"check {st.phase}", ["python3", "-m", "baselines.slurm.check_outputs", "--phase", st.phase, *common, *st.args, *st.check])]
    return out


def missing_data(c: Case, ctx: argparse.Namespace) -> list[str]:
    return [n for n in c.needs if not os.path.exists(os.path.join(ctx.repo_dir if n.startswith("src/") else f"{ctx.scratch_root}/data", n))]


PREFERRED = ("force_mae_meV_per_A", "energy_mae_meV_per_atom", "mae_kcal_per_mol")


def key_values(run_dir: str) -> str:
    vals = []
    for path in sorted(glob.glob(f"{run_dir}/metrics.json") + glob.glob(f"{run_dir}/protocol_*.json")):
        try:
            m = json.load(open(path))
        except (OSError, ValueError):
            continue
        block = m.get("test") if isinstance(m.get("test"), dict) else m.get("metrics", m)
        nums = {k: v for k, v in block.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.startswith("n_")}
        keys = [k for k in PREFERRED if k in nums] or list(nums)[:2]
        vals += [f"{k}={nums[k]:.4g}" for k in keys[:2]]
    return " ".join(vals[:4]) or "-"


def run_values(c: Case, ctx: argparse.Namespace) -> str:
    runs = []
    for st in c.stages:
        done = f"{ctx.scratch_root}/smoke/queue/{case_id(c)}/{st.phase}/done"
        names = [f[:-5].removeprefix(f"{st.phase}__") for f in sorted(os.listdir(done))] if os.path.isdir(done) else []
        runs += [f"{ctx.scratch_root}/runs/{st.phase}/{n}" for n in names]
    shown = [(os.path.basename(r), key_values(r)) for r in runs if key_values(r) != "-"]
    first = "; ".join(f"{n.split('_s0')[0][:34]}: {v}" for n, v in shown[:2])
    return f"{len(shown)} runs with results. {first}" if shown else "-"


def run_case(c: Case, ctx: argparse.Namespace) -> tuple[str, float, str]:
    t0, log = time.time(), f"{ctx.scratch_root}/smoke/logs/{case_id(c)}.log"
    os.makedirs(os.path.dirname(log), exist_ok=True)
    gone = missing_data(c, ctx)
    if gone:
        return "BLOCKED", 0.0, "data missing: " + ", ".join(gone)
    if not c.stages:
        return "PASS", 0.0, "registry has 0 tasks for this id"
    env = {**os.environ, "PYTHONPATH": f"{ctx.repo_dir}/src", "CUDA_VISIBLE_DEVICES": "0"}
    status = "PASS"
    with open(log, "w") as lf:
        for name, argv in commands(c, ctx):
            lf.write(f"\n===== {name}: {' '.join(argv)}\n")
            lf.flush()
            code = subprocess.run(argv, cwd=f"{ctx.repo_dir}/src", env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            lf.write(f"===== exit {code}\n")
            if code:
                status = "FAIL"
                lf.write(f"step failed: {name}\n")
                break
    return status, time.time() - t0, run_values(c, ctx)


def report_commands(ctx: argparse.Namespace) -> list[list[str]]:
    out = f"{ctx.scratch_root}/smoke/report_out"
    return [["python3", "-m", "baselines.report.cli", cmd, "--results-root", f"{ctx.scratch_root}/runs", "--out", f"{out}/{cmd}"] for cmd in ("e2-tables", "e4-tables", "figures")]


def run_report(ctx: argparse.Namespace) -> dict:
    t0, status, files = time.time(), "PASS", 0
    env = {**os.environ, "PYTHONPATH": f"{ctx.repo_dir}/src"}
    for argv in report_commands(ctx):
        done = subprocess.run(argv, cwd=f"{ctx.repo_dir}/src", env=env, capture_output=True, text=True)
        status = "FAIL" if done.returncode else status
        files += len(glob.glob(f"{argv[-1]}/*"))
    return {"exp": "report", "model": "-", "dataset": "e2-tables, e4-tables, figures", "status": status, "seconds": time.time() - t0, "values": f"{files} output files"}


def render_table(rows: list[dict]) -> str:
    lines = ["| id | model | data set | status | wall s | metrics |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['exp']} | {r['model']} | {r['dataset']} | {r['status']} | {r['seconds']:.0f} | {r['values']} |" for r in rows]
    counts = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "BLOCKED")}
    return "\n".join(lines) + "\n\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tiny end-to-end run of every experiment id through the campaign tooling and the queue worker.")
    p.add_argument("--list", action="store_true", help="print the command lines per case; run nothing")
    p.add_argument("--scratch-root", default=os.path.expandvars("$HOME/scratch"))
    p.add_argument("--repo-dir", default=None, help="default: <scratch-root>/Eq-FSA")
    p.add_argument("--only", nargs="+", default=None, help="run the cases whose id (E2c, E1.schnet.rmd17-aspirin, ...) starts with one of these")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    a.scratch_root = a.scratch_root.rstrip("/")
    a.repo_dir = (a.repo_dir or f"{a.scratch_root}/Eq-FSA").rstrip("/")
    cases = [c for c in build_cases() if not a.only or any(case_id(c).startswith(o) for o in a.only)]
    if a.list:
        for c in cases:
            print(f"## {case_id(c)}" + (f"  (needs {', '.join(c.needs)})" if c.needs else ""))
            for name, argv_ in commands(c, a):
                print(f"{name}: {shlex.join(argv_)}")
        if not a.only:
            print("## report")
            for argv_ in report_commands(a):
                print(f"report: {shlex.join(argv_)}")
        return 0
    rows_dir = f"{a.scratch_root}/smoke/rows"
    os.makedirs(rows_dir, exist_ok=True)
    for c in cases:
        status, secs, values = run_case(c, a)
        row_path = f"{rows_dir}/{case_id(c)}.json"
        if status == "PASS" and os.path.exists(row_path) and json.load(open(row_path))["status"] == "PASS":
            secs = max(secs, json.load(open(row_path))["seconds"])  # a finished case is skipped on rerun; keep the time of the run that did the work
        with open(row_path, "w") as f:
            json.dump({"exp": c.exp, "model": c.model, "dataset": c.dataset, "status": status, "seconds": secs, "values": values}, f)
        print(f"[smoke] {case_id(c)} {status} {secs:.0f}s", flush=True)
    rows = [json.load(open(f"{rows_dir}/{case_id(c)}.json")) for c in build_cases() if os.path.exists(f"{rows_dir}/{case_id(c)}.json")]
    if not a.only:
        rows.append(run_report(a))
    with open(f"{a.scratch_root}/smoke/report.md", "w") as f:
        f.write(render_table(rows))
    return 1 if any(r["status"] == "FAIL" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
