"""Error of FreeSolv's bundled GAFF/TIP3P hydration free energies against the experimental values."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baselines.config.units import kcal_per_mol_to_ev

MEV_PER_EV = 1000.0


def gaff_column_metrics(records: Sequence, indices: Sequence[int] | None = None) -> dict:
    sel = range(len(records)) if indices is None else indices
    if len(sel) == 0:
        raise ValueError("cannot score an empty set")
    err = np.array([records[i].gaff_calc_dG - records[i].exp_dG for i in sel], dtype=np.float64)
    mae, rmse = float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))
    return {
        "n_structures": int(err.size),
        "gaff_mae_kcal_per_mol": mae,
        "gaff_rmse_kcal_per_mol": rmse,
        "gaff_mae_meV": float(kcal_per_mol_to_ev(mae) * MEV_PER_EV),
        "gaff_rmse_meV": float(kcal_per_mol_to_ev(rmse) * MEV_PER_EV),
    }
