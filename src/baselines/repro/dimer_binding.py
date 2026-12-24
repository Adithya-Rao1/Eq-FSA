"""Scores a trained E2a dimer run on the binding-energy scale (predicted total minus energyA minus energyB against inter_energy) for the G3 retrain comparison."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from baselines.datasets.dimers import BINDING_KEYS
from baselines.evaluation.evaluate import predict, score
from baselines.evaluation.run_eval import MODELS, build_calculator, data_checksum, provenance, run_environment
from baselines.export.extxyz import ENERGY_KEY, read_extxyz

CONSISTENCY_EV = 1e-6  # the source files print totals with ~13 significant digits (~1e-9 eV)


def monomer_sum(atoms) -> float:
    return float(atoms.info[BINDING_KEYS[0]]) + float(atoms.info[BINDING_KEYS[1]])


def binding_frames(frames: list) -> list:
    """Copies whose reference energy is inter_energy; stops when total - energyA - energyB disagrees with it."""
    out = []
    for a in frames:
        gap = float(a.info[ENERGY_KEY]) - monomer_sum(a) - float(a.info["inter_energy"])
        if abs(gap) > CONSISTENCY_EV:
            raise ValueError(f"total - energyA - energyB differs from inter_energy by {gap:.3g} eV")
        b = a.copy()
        b.info[ENERGY_KEY] = float(a.info["inter_energy"])
        out.append(b)
    return out


def binding_scores(frames: list, pred_total: np.ndarray, pred_forces) -> dict:
    ref = binding_frames(frames)
    pred = np.asarray(pred_total, dtype=np.float64) - np.array([monomer_sum(a) for a in frames], dtype=np.float64)
    return score(ref, pred, pred_forces)


def evaluate_binding(model: str, data_dir: str, run_dir: str, out_path: str, device: str = "cuda") -> dict:
    with open(os.path.join(data_dir, "split.json")) as f:
        record = json.load(f)
    frames = read_extxyz(os.path.join(data_dir, record["splits"]["test"]["file"]))
    pred = predict(build_calculator(model, record, run_dir, device), frames)
    config = {"model": model, "device": device, "data_dir": data_dir, "run_dir": run_dir}
    result = {"model": model, "dataset": record["dataset"], "split": record["split"], "seed": None, "export_dir": data_dir,
              "energy_scale": "binding", "energy_target": "inter_energy = total - energyA - energyB",
              "test": binding_scores(frames, pred["energy"], pred["forces"]),
              "environment": run_environment(device), "provenance": provenance(data_checksum(data_dir, record), config)}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score a dimer run trained on total energy against inter_energy on the export's test frames.")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--data-dir", required=True, help="E2a export directory (its test frames carry energyA, energyB and inter_energy)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True, help="binding metrics.json, to pass to the G3 gate as --run-dir")
    p.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    t = evaluate_binding(a.model, a.data_dir, a.run_dir, a.out, a.device)["test"]
    print(json.dumps({k: t[k] for k in ("n_structures", "energy_mae_meV_per_atom", "energy_rmse_meV_per_atom", "force_mae_meV_per_A", "force_rmse_meV_per_A")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
