"""Runs one E4 solvation head CLI, then adds the provenance block to its metrics.json."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os


def data_checksum(dataset: str, split_kind: str, seed: int, freesolv_path: str | None) -> str:
    from baselines.trainers.solvation_head import load_dataset

    _, split, solutes, solvents, targets = load_dataset(dataset, split_kind, seed, freesolv_path)
    payload = [solutes, solvents, targets, [list(map(int, getattr(split, k))) for k in ("train", "val", "test")]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def add_provenance(run_dir: str, config: dict, checksum: str) -> None:
    from baselines.provenance import env_manifest as em

    path = os.path.join(run_dir, "metrics.json")
    with open(path) as f:
        metrics = json.load(f)
    git = em._git_info()
    metrics["provenance"] = {"git_sha": git["commit"], "git_dirty": git["dirty"], "image_digest": em._container_digest(), "data_checksum": checksum,
                             "config": config}
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(metrics, f, indent=2)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head-module", required=True, help="e.g. baselines.trainers.solvation_mace")
    own, rest = p.parse_known_args(argv)
    q = argparse.ArgumentParser(add_help=False)
    q.add_argument("--dataset", default="freesolv")
    q.add_argument("--split-kind", default="random")
    q.add_argument("--freesolv-path", default=None)
    q.add_argument("--run-dir", required=True)
    q.add_argument("--seed", type=int, default=0)
    known, _ = q.parse_known_args(rest)
    code = importlib.import_module(own.head_module).main(rest)
    if code:
        return code
    add_provenance(known.run_dir, {"head_module": own.head_module, "argv": rest},
                   data_checksum(known.dataset, known.split_kind, known.seed, known.freesolv_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
