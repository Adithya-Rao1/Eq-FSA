"""ASE calculator and model-file I/O for a trained 4G-HDNNP."""
from __future__ import annotations

import numpy as np
import torch

from baselines.contract.batch import collate

from .hdnnp4g import HDNNP4G
from .hdnnp4g_config import HDNNP4GConfig
from .hdnnp4g_data import CHARGES_KEY, frame_total_charge


def save_model(path: str, model: HDNNP4G, meta: dict | None = None) -> None:
    torch.save({"config": model.cfg.to_dict(), "state": {k: v.cpu() for k, v in model.state_dict().items()}, "meta": meta or {}}, path)


def load_model(path: str, device: str = "cpu") -> HDNNP4G:
    blob = torch.load(path, map_location=device, weights_only=True)
    model = HDNNP4G(HDNNP4GConfig.from_dict(blob["config"]))
    model.load_state_dict(blob["state"])
    return model.to(device).eval()


def make_calculator(model: HDNNP4G, charge_key: str = CHARGES_KEY):
    from ase.calculators.calculator import Calculator, all_changes

    class HDNNP4GCalculator(Calculator):
        implemented_properties = ["energy", "forces", "charges"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            dev, dt = next(model.parameters()).device, next(model.parameters()).dtype
            s = {"positions": atoms.get_positions(), "atomic_numbers": atoms.get_atomic_numbers(), "cell": np.array(atoms.cell).T,
                 "pbc": np.array(atoms.pbc), "charge": frame_total_charge(atoms, charge_key)}
            batch = collate([s], dt)
            batch = batch.replace(**{k: v.to(dev) for k, v in batch.__dict__.items()})
            pos = batch.positions.requires_grad_(True)
            parts = model.parts(batch.replace(positions=pos))
            energy = parts["e_elec"] + parts["e_short"]
            (grad,) = torch.autograd.grad(energy.sum(), pos)
            self.results = {"energy": float(energy.detach()), "forces": -grad.cpu().numpy(), "charges": parts["q"].detach().cpu().numpy()}

    return HDNNP4GCalculator()

