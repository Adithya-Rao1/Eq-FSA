from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

from baselines.evaluation.evaluate import evaluate_file
from baselines.provenance.host import host_label
from baselines.trainers.batch_clamp import read_batch_size

BASE_MODELS = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")
ADDON_MODELS = tuple(f"{base}_{kind}" for base in ("mace", "painn") for kind in ("les", "rsa", "ewald"))
STANDALONE_MODELS = ("hdnnp4g", "lode", "lorem")
MODELS = BASE_MODELS + ADDON_MODELS + STANDALONE_MODELS
EVAL_SPLITS = ("val", "test")
VERSIONED_PACKAGES = ("torch", "mace-torch", "nequip", "allegro", "schnetpack", "fairchem-core", "ase",
                      "metatrain", "metatomic-torch", "metatomic-ase", "metatensor-torch", "torch-pme", "featomic",
                      "openmm", "openff-toolkit", "openmmforcefields", "ambertools", "rdkit")  # recorded when installed


def build_calculator(model: str, record: dict, run_dir: str, device: str):
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if model in ADDON_MODELS:
        import importlib

        w = importlib.import_module(f"baselines.trainers.{model}")  # glue modules expose load_calculator
        return w.load_calculator(w.final_model_path(run_dir) if model.startswith("mace") else run_dir, device)
    if model in STANDALONE_MODELS:
        import importlib

        return importlib.import_module(f"baselines.trainers.{model}_wrapper").load_calculator(run_dir, device)  # lazy: each needs its own image
    if model in ("schnet", "painn"):
        from baselines.trainers import schnetpack_wrapper as w

        return w.load_calculator(run_dir, device)
    if model in ("nequip", "allegro"):
        from baselines.trainers import nequip_wrapper as w

        return w.load_calculator(w.deployed_path(run_dir), record["species"], device)
    if model == "mace":
        from baselines.trainers import mace_wrapper as w

        return w.load_calculator(w.final_model_path(run_dir), device)
    from baselines.trainers import fairchem_wrapper as w

    return w.load_calculator(run_dir, device)


def _versions() -> dict:
    from importlib import metadata

    out = {}
    for name in VERSIONED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def read_train_time(run_dir: str) -> dict | None:
    path = os.path.join(run_dir, "train_time.jsonl")
    if not os.path.isfile(path):
        return None
    secs, n, failed = 0.0, 0, 0
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            secs += float(rec.get("seconds", 0))
            n += 1
            failed += 0 if rec.get("ok", True) else 1
    return {"train_time_s": secs, "train_invocations": n, "train_invocations_failed": failed}


def run_environment(device: str) -> dict:
    info = {"host": host_label(), "device": device, "versions": _versions()}
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(torch.device(device))
    except Exception:  # noqa: BLE001 - never lose a finished evaluation over a missing label
        pass
    return info


def data_checksum(data_dir: str, record: dict) -> str:
    digest = hashlib.sha256()
    names = ["split.json"] + sorted(info["file"] for info in record["splits"].values() if info["n"])
    for name in names:
        with open(os.path.join(data_dir, name), "rb") as f:
            digest.update(name.encode() + b"\0" + hashlib.sha256(f.read()).digest())
    return digest.hexdigest()


def provenance(checksum: str, config: dict) -> dict:
    from baselines.provenance import env_manifest as em

    git = em._git_info()
    return {"git_sha": git["commit"], "git_dirty": git["dirty"], "image_digest": em._container_digest(), "data_checksum": checksum, "config": config}


def provenance_block(data_dir: str, record: dict, config: dict) -> dict:
    return provenance(data_checksum(data_dir, record), config)


def read_train_fraction(run_dir: str) -> dict | None:
    path = os.path.join(run_dir, "train_fraction.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def evaluate_run(model: str, data_dir: str, run_dir: str, device: str = "cuda", seed: int | None = None, out_path: str | None = None) -> dict:
    with open(os.path.join(data_dir, "split.json")) as f:
        record = json.load(f)
    calculator = build_calculator(model, record, run_dir, device)
    result: dict = {"model": model, "dataset": record["dataset"], "split": record["split"], "seed": seed, "export_dir": data_dir}
    t0 = time.time()
    for name in EVAL_SPLITS:
        info = record["splits"][name]
        if info["n"] == 0:  # SPICE follows MACE-OFF23's train/test-only protocol: no validation set exists
            result[name] = None
            continue
        result[name] = evaluate_file(calculator, os.path.join(data_dir, info["file"]))
    result["eval_time_s"] = round(time.time() - t0, 1)
    result["environment"] = run_environment(device)
    result.update(read_train_time(run_dir) or {})
    config = {"model": model, "seed": seed, "device": device, "data_dir": data_dir, "run_dir": run_dir}
    if (fraction := read_train_fraction(run_dir)) is not None:
        config["train_fraction"] = fraction
    if (batch := read_batch_size(run_dir)) is not None:
        config["batch_size"] = batch
    result["provenance"] = provenance_block(data_dir, record, config)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = f"{out_path}.tmp"
        with open(tmp, "w") as f:
            json.dump(result, f, indent=1)
        os.replace(tmp, out_path)  
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained baseline on the val and test files of its export directory.")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--data-dir", required=True, help="export directory (split.json, val.xyz, test.xyz)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None, help="recorded in the metrics file only")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = evaluate_run(args.model, args.data_dir, args.run_dir, args.device, args.seed, args.out)
    print(json.dumps({k: (v if not isinstance(v, dict) else {m: v[m] for m in v if "mae" in m}) for k, v in result.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
