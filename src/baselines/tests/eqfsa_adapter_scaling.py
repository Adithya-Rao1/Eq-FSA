"""Times one energy-and-force evaluation of the stage_1 adapter on a periodic box of N atoms in a fresh process; prints one JSON line."""
from __future__ import annotations

import json
import resource
import sys
import time

import torch

from baselines.contract.batch import collate
from baselines.tests.eqfsa_adapter_stage1 import Stage1Adapter

DENSITY = 0.1  # atoms per A^3, water-like


def run(n: int) -> dict:
    model = Stage1Adapter(torch.float32, feature_dim=64, hidden_dim=64, num_layers=4, n_master_nodes=8)
    side = (n / DENSITY) ** (1 / 3)
    pos = torch.rand(n, 3, generator=torch.Generator().manual_seed(0)) * side
    z = torch.tensor([(1, 6, 8, 7)[i % 4] for i in range(n)])
    batch = collate([{"positions": pos, "atomic_numbers": z, "cell": torch.eye(3) * side, "pbc": [True] * 3}], torch.float32)
    start = time.time()
    out = model(batch)
    return {"n_atoms": n, "seconds": round(time.time() - start, 2), "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
            "finite": bool(torch.isfinite(out.forces).all() and torch.isfinite(out.energy).all()), "box_A": round(side, 2)}


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1]))))
