"""Test-local adapter from the stage_1 SPICEEnergyForceModel to the benchmark contract, plus an ASE calculator around it."""
from __future__ import annotations

import contextlib
import os
import tempfile

import torch
from torch import Tensor, nn

from baselines.contract.batch import Batch, ModelOutput, energy_and_forces

EDGE_CUTOFF = 5.0
BOX_PADDING = 12.0


def import_stage1():
    # stage_1.model writes sh1_cartesian.pt and sh2_cartesian.pt into the working directory when it first imports
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            from stage_1 import train_spice
            from stage_1.spice_dataset import _EDGE_FEAT_DIM, _UNRELIABLE_IDX
            from utils import calc_props, mappings, pw_bases, se3_utils
        finally:
            os.chdir(cwd)
    return train_spice, _EDGE_FEAT_DIM, _UNRELIABLE_IDX, calc_props, mappings, pw_bases, se3_utils


@contextlib.contextmanager
def default_dtype(dtype: torch.dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


class Stage1Adapter(nn.Module):
    """Pads a contract Batch to (B, N), builds the box and the no-SMILES fallbacks the dataset uses, returns autograd forces."""

    def __init__(self, dtype: torch.dtype = torch.float64, seed: int = 123, feature_dim: int = 8, hidden_dim: int = 16,
                 num_layers: int = 2, n_master_nodes: int = 2, edge_cutoff: float = EDGE_CUTOFF, backbone: str = "lr_restructure"):
        super().__init__()
        self.dtype = dtype
        train_spice, self.edge_dim, self.unreliable_idx, calc_props, self.mappings, self.pw_bases, se3 = import_stage1()
        self.mol_dim = calc_props._MOL_FEAT_DIM
        self.edge_cutoff = edge_cutoff
        self.frozen_box: Tensor | None = None
        from ase.data import chemical_symbols

        self.symbols = chemical_symbols
        torch.manual_seed(seed)
        with default_dtype(dtype):
            self.net = train_spice.SPICEEnergyForceModel(
                radial_net=se3.RadialNetwork, num_atom_types=23, max_degree=2, num_layers=num_layers, feature_dim=feature_dim,
                hidden_dim=hidden_dim, edge_cutoff=edge_cutoff, n_max=1, n_master_nodes=n_master_nodes, backbone=backbone,
                num_broadcast_heads=2, edge_feat_dim=self.edge_dim,
            ).to(dtype)

    def type_index(self, z: Tensor) -> Tensor:
        table = self.mappings.ATOM_TYPE_MAP
        idx = []
        for v in z.tolist():
            sym = self.symbols[v]
            if sym not in table:
                raise ValueError(f"element {sym} (Z={v}) is outside the stage_1 species list {sorted(table, key=table.get)}")
            idx.append(table[sym])
        return torch.tensor(idx, dtype=torch.long)

    def padded_inputs(self, batch: Batch) -> dict:
        b, gi, pos = batch.num_graphs, batch.graph_index, batch.positions
        counts = torch.bincount(gi, minlength=b)
        n = int(counts.max())
        order = torch.argsort(gi, stable=True)
        slot = torch.arange(len(gi)) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        rows, cols = gi[order], slot
        x = torch.zeros(b, n, 3, dtype=pos.dtype).index_put((rows, cols), pos[order])
        types = torch.zeros(b, n, dtype=torch.long).index_put((rows, cols), self.type_index(batch.atomic_numbers)[order])
        mask = torch.zeros(b, n, dtype=torch.bool).index_put((rows, cols), torch.ones(len(gi), dtype=torch.bool))
        return {"x": x, "types": types, "mask": mask, "rows": rows, "cols": cols, "order": order}

    def box(self, batch: Batch, x: Tensor, mask: Tensor) -> Tensor:
        if self.frozen_box is not None:
            return self.frozen_box
        boxes = []
        for g in range(batch.num_graphs):
            if bool(batch.pbc[g].all()):
                boxes.append(batch.cell[g])
            else:
                xg = x[g][mask[g]].detach()
                boxes.append(self.pw_bases.compute_molecular_box(xg, BOX_PADDING, BOX_PADDING, self.edge_cutoff))
        return torch.stack(boxes).to(x.dtype)

    def stage1_args(self, batch: Batch, x: Tensor, p: dict) -> tuple:
        b, n = p["types"].shape
        masses = self.mappings.atom_types_to_masses(p["types"]).to(x.dtype) * p["mask"]
        edge = torch.zeros(b, n, n, self.edge_dim, dtype=x.dtype)
        edge[..., self.unreliable_idx] = 1.0  # the dataset's fallback when no SMILES is available
        mol_props = torch.zeros(b, self.mol_dim, dtype=x.dtype)
        return (x, p["types"], masses, p["mask"], self.box(batch, x, p["mask"]), mol_props, edge)

    def energy(self, batch: Batch) -> Tensor:
        p = self.padded_inputs(batch)
        b, n = p["types"].shape
        x = torch.zeros(b, n, 3, dtype=batch.positions.dtype).index_put((p["rows"], p["cols"]), batch.positions[p["order"]])
        return self.net(*self.stage1_args(batch, x, p))

    def forward(self, batch: Batch) -> ModelOutput:
        return energy_and_forces(self.energy, batch)

    def direct_forces(self, batch: Batch) -> Tensor:
        p = self.padded_inputs(batch)
        _, forces = self.net(*self.stage1_args(batch, p["x"], p), force_mode="direct")
        out = torch.zeros_like(batch.positions)
        out[p["order"]] = forces[p["rows"], p["cols"]]
        return out


def make_calculator(adapter: Stage1Adapter):
    from ase.calculators.calculator import Calculator, all_changes

    from baselines.contract.batch import collate

    class Stage1Calculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            batch = collate([{
                "positions": atoms.get_positions(), "atomic_numbers": atoms.get_atomic_numbers(), "cell": atoms.get_cell()[:],
                "pbc": atoms.get_pbc(), "charge": float(atoms.info.get("total_charge", 0.0)),
            }], adapter.dtype)
            # collate stores cell rows as given; the contract wants lattice vectors as columns
            batch = batch.replace(cell=batch.cell.transpose(1, 2).contiguous())
            out = adapter(batch)
            self.results = {"energy": float(out.energy[0]), "forces": out.forces.detach().numpy()}

    return Stage1Calculator()
