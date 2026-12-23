"""Entry point `python -m baselines.slurm.addon_eval` for add-on evaluations: the shared run_eval, which knows the add-on model names."""
from __future__ import annotations

from baselines.evaluation.run_eval import main

if __name__ == "__main__":
    raise SystemExit(main())
