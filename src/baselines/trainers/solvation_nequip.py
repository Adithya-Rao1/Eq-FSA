"""NequIP feature extractor for the solvation head: invariant node features of the output-hidden layer, fresh backbone (no pretrained NequIP weights exist)."""
from __future__ import annotations

import dataclasses
import sys

import torch
from torch import nn

from baselines.trainers.nequip_wrapper import NEQUIP_MODEL
from baselines.trainers.solvation_head import AtomBatch, cli_main, radius_edges

MODEL_NAME = "solvation_nequip"
ELEMENTS = (1, 6, 7, 8, 9, 15, 16, 17, 35, 53)
MAX_Z = 100
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
BACKBONE_BUILDERS = ["SimpleIrrepsConfig", "EnergyModel"]


@dataclasses.dataclass(frozen=True)
class NequipCfg:
    r_max: float = 5.0
    avg_num_neighbors: float = 10.0
    elements: tuple = ELEMENTS


def model_config(cfg: NequipCfg, base: dict, builders: list[str], **over) -> dict:
    return base | {
        "r_max": cfg.r_max, "chemical_symbols": [SYMBOLS[z] for z in cfg.elements], "model_dtype": "float32", "default_dtype": "float32",
        "avg_num_neighbors": cfg.avg_num_neighbors, "model_builders": builders,
    } | over


def build_graph_model(config: dict) -> nn.Module:
    from nequip.model import model_from_config
    from nequip.utils import Config

    return model_from_config(Config.from_dict(config), initialize=False)


class NequipExtractor(nn.Module):
    def __init__(self, model: nn.Module, cfg: NequipCfg, out_dim: int, description: str):
        super().__init__()
        self.model, self.cfg, self.out_dim, self.description = model, cfg, out_dim, description
        table = torch.full((MAX_Z,), -1, dtype=torch.long)
        table[list(cfg.elements)] = torch.arange(len(cfg.elements))
        self.register_buffer("type_of_z", table)

    def graph_inputs(self, atoms: AtomBatch) -> dict:
        types = self.type_of_z[atoms.z]
        if bool((types < 0).any()):
            raise ValueError(f"elements {sorted(set(atoms.z[types < 0].tolist()))} are outside {list(self.cfg.elements)}")
        ptr = torch.cat([atoms.batch.new_zeros(1), torch.bincount(atoms.batch, minlength=atoms.n_graphs).cumsum(0)])
        return {"pos": atoms.pos, "edge_index": radius_edges(atoms.pos, atoms.batch, self.cfg.r_max), "atom_types": types.unsqueeze(-1), "batch": atoms.batch, "ptr": ptr}

    def forward(self, atoms: AtomBatch) -> torch.Tensor:
        return self.model(self.graph_inputs(atoms))["node_features"]


def build_nequip(cfg: NequipCfg = NequipCfg(), **over) -> NequipExtractor:
    config = model_config(cfg, NEQUIP_MODEL, BACKBONE_BUILDERS, **over)
    model = build_graph_model(config)
    probe = NequipExtractor(model, cfg, 0, "")
    probe_atoms = AtomBatch(torch.tensor([6, 1]), torch.tensor([[0.0, 0, 0], [1.0, 0, 0]]), torch.zeros(2, dtype=torch.long), 1)
    out_dim = probe(probe_atoms).shape[-1]
    return NequipExtractor(model, cfg, out_dim, f"fresh NequIP (random init, no pretrained weights), r_max {cfg.r_max}")


def add_args(p) -> None:
    p.add_argument("--r-max", type=float, default=NequipCfg.r_max)
    p.add_argument("--avg-num-neighbors", type=float, default=NequipCfg.avg_num_neighbors)


def build_extractor(a) -> NequipExtractor:
    return build_nequip(NequipCfg(a.r_max, a.avg_num_neighbors))


def main(argv: list[str] | None = None) -> int:
    return cli_main(MODEL_NAME, "Fine-tune a NequIP backbone with a pooled readout head on solvation free energy.", add_args, build_extractor, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
