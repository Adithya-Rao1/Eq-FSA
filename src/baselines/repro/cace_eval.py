"""Evaluates a shipped cace-lr-fit CACE checkpoint on the frames its own fit held out, taken from our export, and writes the stored metrics.json for gate G3."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from baselines.evaluation.evaluate import evaluate_calculator, score
from baselines.evaluation.run_eval import data_checksum, provenance, run_environment
from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY, read_extxyz

CLASS_IDS = {"CC": 0, "CA": 2, "PA": 3, "CP": 4, "PP": 5, "AA": 6}
KO_E0 = {
    "nacl": {11: -4417.07609365649, 17: -12516.880649933015},
    "carbon_chain": {1: -9.29107507032097, 6: -1036.5461224721375},
    "aumgo": {8: -18599.43617104475, 12: -8721.75974245582, 13: -9877.676428588728, 79: -688.8680063349827},
}
KO_FILES = {"nacl": ("fit-4hdnnp-NaCl", "NaCl.xyz", "ko_nacl"), "carbon_chain": ("fit-4hdnnp-carbon-chain", "both.xyz", "ko_c10"),
            "aumgo": ("fit-4hdnnp-Au2-MgO-Al", "Au-MgO-Al.xyz", "ko_aumgo")}


def _recipes() -> dict[str, dict]:
    out = {}
    for name, (folder, source, dataset) in KO_FILES.items():
        for kind in ("lr", "sr") if name == "aumgo" else ("lr",):
            ckpt = f"{folder}/{kind}/best_model.pth" if name == "aumgo" else f"{folder}/best_model.pth"
            out[name if kind == "lr" else f"{name}_{kind}"] = {
                "checkpoint": ckpt, "source": f"{folder}/{source}", "energy_key": "energy", "e0": KO_E0[name], "valid": (0.1, 1), "dataset": dataset,
                "model": "cace_les" if kind == "lr" else "cace_sr"}
    for cls, idx in CLASS_IDS.items():
        for kind in ("lr", "sr"):
            out[f"dimer_{cls}" + ("" if kind == "lr" else "_sr")] = {
                "checkpoint": f"fit-lode/fit-lode-{cls}-r5" + ("" if kind == "lr" else "-sr") + "/model.pth", "source": f"fit-lode/lode-datasets/test-id{idx}.xyz",
                "train_source": f"fit-lode/lode-datasets/train-id{idx}.xyz", "energy_key": "inter_energy", "e0": None, "valid": None, "dataset": "e2a_dimers",
                "model": "cace_les" if kind == "lr" else "cace_sr"}
    return out


RECIPES = _recipes()


def valid_indices(n: int, fraction: float, seed: int) -> list[int]:
    """The validation indices of cace.tasks.load_data.random_train_valid_split."""
    train_size = n - int(fraction * n)
    indices = list(range(n))
    np.random.default_rng(seed).shuffle(indices)
    return sorted(indices[train_size:])


class FrameIndex:
    """Finds a frame with the same elements and positions (within 1e-6 A) among stored frames, tolerant to rounding in the text files."""

    def __init__(self, frames=(), tags=()):
        self.buckets: dict = {}
        for a, tag in zip(frames, tags or [None] * len(frames)):
            self.buckets.setdefault((a.get_atomic_numbers().tobytes(), int(np.floor(a.positions[0, 0] / 0.5))), []).append((a, tag))

    def find(self, atoms):
        z, cell = atoms.get_atomic_numbers().tobytes(), int(np.floor(atoms.positions[0, 0] / 0.5))
        for c in (cell, cell - 1, cell + 1):
            for other, tag in self.buckets.get((z, c), ()):
                if np.allclose(other.positions, atoms.positions, atol=1e-6, rtol=0):
                    return other, tag
        return None


def source_forces(atoms) -> np.ndarray:
    return atoms.arrays["forces"] if "forces" in atoms.arrays else atoms.get_forces()


def source_energy(atoms, key: str) -> float:
    return float(atoms.info[key]) if key in atoms.info else float(atoms.get_potential_energy())


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(path: str) -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def held_out_frames(recipe: dict, source_xyz: str, train_xyz: str | None, export_dir: str) -> tuple[list, list, dict]:
    """(source frames, export frames with the source energy key, bookkeeping) for the frames the shipped fit did not train on."""
    from ase.io import read

    source = read(source_xyz, ":")
    if recipe["valid"] is None:
        picked = list(range(len(source)))
        train = read(train_xyz, ":") if train_xyz else []
    else:
        picked = valid_indices(len(source), *recipe["valid"])
        keep = set(picked)
        train = [a for i, a in enumerate(source) if i not in keep]
    train_index = FrameIndex(train)
    source = [source[i] for i in picked]
    if any(train_index.find(a) for a in source):
        raise ValueError("a held-out frame also occurs among the training frames of the shipped fit")
    with open(os.path.join(export_dir, "split.json")) as f:
        record = json.load(f)
    frames, tags = [], []
    for name, info in record["splits"].items():
        if info["n"]:
            part = read_extxyz(os.path.join(export_dir, info["file"]))
            frames += part
            tags += [name] * len(part)
    lookup = FrameIndex(frames, tags)
    export, counts = [], {}
    for a in source:
        hit = lookup.find(a)
        if hit is None:
            raise ValueError(f"a held-out source frame is missing from the export {export_dir}")
        b, tag = hit[0].copy(), hit[1]
        if not np.allclose(b.arrays[FORCES_KEY], source_forces(a), atol=1e-6):
            raise ValueError("export forces differ from the source forces for a matched frame")
        b.info[ENERGY_KEY] = source_energy(a, recipe["energy_key"])
        export.append(b)
        counts[tag] = counts.get(tag, 0) + 1
    info = {"n_train_source": len(train), "n_held_out": len(source), "held_out_in_export_split": counts,
            "held_out_rule": "all frames of the shipped test file" if recipe["valid"] is None else f"validation part of the shipped fit (valid_fraction={recipe['valid'][0]}, seed={recipe['valid'][1]})"}
    return source, export, info


def load_cace(cace_src: str | None):
    if cace_src:
        sys.path.insert(0, cace_src)
    try:
        import cace  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"the CACE code is not importable ({e}); use the mlip-cace environment or pass --cace-src") from None
    return cace


def reference_energies(frames: list, e0: dict | None) -> np.ndarray:
    return np.array([sum(e0.get(int(z), 0.0) for z in a.numbers) if e0 else 0.0 for a in frames], dtype=np.float64)


def cace_predictions(checkpoint: str, frames: list, e0: dict | None, device: str, batch_size: int) -> dict:
    """EvaluateTask on ASE frames, the path of the cace-lr-fit notebooks; the per-element reference energies are added here in float64 (CACE adds them in float32)."""
    from cace.tasks import EvaluateTask

    task = EvaluateTask(model_path=checkpoint, device=device, energy_key="CACE_energy", forces_key="CACE_forces", atomic_energies=None)
    out = task([a.copy() for a in frames], batch_size=batch_size)
    forces = np.split(np.asarray(out["forces"], dtype=np.float64), np.cumsum([len(a) for a in frames])[:-1])
    return {"energy": np.asarray(out["energy"], dtype=np.float64).reshape(len(frames)) + reference_energies(frames, e0), "forces": forces}


class WithReferenceEnergies(Calculator):
    """Wraps a CACE calculator that returns the model energy (reference energies removed) and adds them back in float64."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, inner, e0: dict | None):
        super().__init__()
        self.inner, self.e0 = inner, e0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.inner.calculate(atoms)
        res = self.inner.results
        self.results = {"energy": float(np.sum(np.asarray(res["energy"], dtype=np.float64))) + float(reference_energies([atoms], self.e0)[0]),
                        "forces": np.asarray(res["forces"], dtype=np.float64)}


def cace_metrics(checkpoint: str, source: list, recipe: dict, device: str) -> dict:
    """The validation metrics of cace.tasks.train (Metrics class on a DataLoader built by load_data_loader), converted to meV."""
    import torch
    from cace.tasks import load_data_loader
    from cace.tasks.load_data import SubsetAtoms
    from cace.tools import Metrics

    model = torch.load(checkpoint, map_location=device, weights_only=False).to(device)
    try:
        cutoff = model.representation.cutoff
    except AttributeError:
        cutoff = model.models[0].representation.cutoff
    collection = SubsetAtoms(train=[], valid=source, test=[], cutoff=cutoff, data_key={"energy": recipe["energy_key"], "forces": "forces"}, atomic_energies=recipe["e0"])
    loader = load_data_loader(collection=collection, data_type="valid", batch_size=1)
    e_metric = Metrics(target_name="energy", predict_name="CACE_energy", name="e", per_atom=True)
    f_metric = Metrics(target_name="forces", predict_name="CACE_forces", name="f")
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch.to_dict(), training=False)
        e_metric.update_metrics("val", pred, batch)
        f_metric.update_metrics("val", pred, batch)
    e, f = e_metric.retrieve_metrics("val", print_log=False), f_metric.retrieve_metrics("val", print_log=False)
    return {"energy_mae_meV_per_atom": 1000 * float(e["mae"]), "force_mae_meV_per_A": 1000 * float(f["mae"])}


def metrics_block(model: str, record: dict, test: dict, export_dir: str, config: dict, extra: dict, device: str = "cpu") -> dict:
    return {"model": model, "dataset": record["dataset"], "split": record["split"], "seed": None, "export_dir": export_dir, "test": test, **extra,
            "environment": run_environment(device), "provenance": provenance(data_checksum(export_dir, record), config)}


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a shipped CACE checkpoint on the held-out frames of its fit and write the G3 stored metrics.")
    p.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    p.add_argument("--lr-fit-dir", required=True, help="clone of cace-lr-fit")
    p.add_argument("--source-xyz", help="data file of the shipped fit when it is not in the clone (the Au-MgO file is shipped zipped)")
    p.add_argument("--data-dir", required=True, help="export directory of the same data set (split.json, train/val/test.xyz)")
    p.add_argument("--out", required=True, help="stored evaluation: CACE's own EvaluateTask predictions scored with the shared scorer")
    p.add_argument("--calculator-out", help="same frames through CACECalculator and the shared ASE evaluator (the run-dir side of the G3 eval check)")
    p.add_argument("--cace-src", help="CACE checkout to put on sys.path (default: the installed package)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--skip-cace-metrics", action="store_true", help="skip the cross-check with CACE's own Metrics class (one pass less)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    recipe = RECIPES[args.recipe]
    load_cace(args.cace_src)
    from cace.calculators import CACECalculator

    if args.device.startswith("cuda"):  # CUDA scatter-add order changes the 6th digit between two runs; the exact check needs bitwise repeats
        import torch

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)

    root = args.lr_fit_dir
    ckpt = os.path.join(root, recipe["checkpoint"])
    train_xyz = os.path.join(root, recipe["train_source"]) if recipe.get("train_source") else None
    source, frames, bookkeeping = held_out_frames(recipe, args.source_xyz or os.path.join(root, recipe["source"]), train_xyz, args.data_dir)
    with open(os.path.join(args.data_dir, "split.json")) as f:
        record = json.load(f)
    cace_git = git_head(args.cace_src) if args.cace_src else {"commit": None, "dirty": None}
    config = {"checkpoint": recipe["checkpoint"], "checkpoint_sha256": sha256_file(ckpt), "cace_commit": cace_git["commit"], "cace_dirty": cace_git["dirty"],
              "cace_lr_fit_commit": git_head(root)["commit"], "recipe": args.recipe, "energy_key": recipe["energy_key"], "batch_size": args.batch_size}
    extra = {"held_out": bookkeeping}
    pred = cace_predictions(ckpt, source, recipe["e0"], args.device, args.batch_size)
    stored = score(frames, pred["energy"], pred["forces"])
    cross = None if args.skip_cace_metrics else cace_metrics(ckpt, source, recipe, args.device)
    extra["cace_validation_metrics"] = cross
    write_json(args.out, metrics_block(recipe["model"], record, stored, args.data_dir, {**config, "path": "EvaluateTask"}, extra, args.device))
    print(json.dumps({"stored": {k: stored[k] for k in ("n_structures", "energy_mae_meV_per_atom", "force_mae_meV_per_A")}, "cace_metrics": cross}, indent=1))
    if args.calculator_out:
        inner = CACECalculator(model_path=ckpt, device=args.device, energy_key="CACE_energy", forces_key="CACE_forces", atomic_energies=None)
        calc = WithReferenceEnergies(inner, recipe["e0"])
        via_ase = evaluate_calculator(calc, frames)
        write_json(args.calculator_out, metrics_block(recipe["model"], record, via_ase, args.data_dir, {**config, "path": "CACECalculator"}, extra, args.device))
        print(json.dumps({"calculator": {k: via_ase[k] for k in ("energy_mae_meV_per_atom", "force_mae_meV_per_A")}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
