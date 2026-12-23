"""MACE feature extractor for the solvation head: invariant node features of every interaction layer, from MACE-OFF23 weights or a fresh backbone."""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch import nn

from baselines.trainers.solvation_head import AtomBatch, cli_main, radius_edges

MODEL_NAME = "solvation_mace"
FRESH = "fresh"
FRESH_CFG = {
    "r_max": 5.0, "num_bessel": 8, "num_polynomial_cutoff": 5, "max_ell": 3, "num_interactions": 2, "channels": 64, "hidden_l": 1,
    "correlation": 3, "avg_num_neighbors": 15.0, "mlp_width": 16, "elements": (1, 6, 7, 8, 9, 15, 16, 17, 35, 53),
}


def build_fresh_mace(**over):
    from e3nn import o3
    from mace.modules import MACE, interaction_classes

    c = FRESH_CFG | over
    hidden = o3.Irreps("+".join(f"{c['channels']}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(c["hidden_l"] + 1)))
    first = interaction_classes["RealAgnosticInteractionBlock"]
    return MACE(
        r_max=c["r_max"], num_bessel=c["num_bessel"], num_polynomial_cutoff=c["num_polynomial_cutoff"], max_ell=c["max_ell"],
        interaction_cls=interaction_classes["RealAgnosticResidualInteractionBlock"], interaction_cls_first=first, num_interactions=c["num_interactions"],
        num_elements=len(c["elements"]), hidden_irreps=hidden, MLP_irreps=o3.Irreps(f"{c['mlp_width']}x0e"), atomic_energies=np.zeros(len(c["elements"])),
        avg_num_neighbors=c["avg_num_neighbors"], atomic_numbers=list(c["elements"]), correlation=c["correlation"], gate=torch.nn.functional.silu,
    )


def load_mace(source: str) -> tuple[nn.Module, str]:
    if source == FRESH:
        return build_fresh_mace(), "fresh MACE (random init, no pretrained weights)"
    return torch.load(source, map_location="cpu", weights_only=False), f"pretrained {source}"


class MaceExtractor(nn.Module):
    def __init__(self, model: nn.Module, description: str = "MACE"):
        super().__init__()
        from e3nn import o3

        self.model, self.description = model.float(), description
        irreps = o3.Irreps(str(model.products[0].linear.irreps_out))
        self.l_max = irreps.lmax
        self.n_inv = irreps.dim // (self.l_max + 1) ** 2
        self.n_layers = int(model.num_interactions)
        self.out_dim = self.n_inv * self.n_layers
        self.r_max = float(model.r_max)

    def forward(self, atoms: AtomBatch) -> torch.Tensor:
        from mace.modules.utils import extract_invariant

        table = self.model.atomic_numbers
        onehot = (atoms.z[:, None] == table[None, :].to(atoms.z.device))
        if not bool(onehot.any(dim=1).all()):
            raise ValueError(f"elements {sorted(set(atoms.z.tolist()) - set(table.tolist()))} are not in this MACE model's element table {table.tolist()}")
        edges = radius_edges(atoms.pos, atoms.batch, self.r_max)
        n_edges, dev = edges.shape[1], atoms.pos.device
        data = {
            "positions": atoms.pos.clone(), "node_attrs": onehot.to(atoms.pos.dtype), "edge_index": edges,
            "shifts": atoms.pos.new_zeros(n_edges, 3), "unit_shifts": atoms.pos.new_zeros(n_edges, 3), "batch": atoms.batch,
            "ptr": torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.bincount(atoms.batch, minlength=atoms.n_graphs).cumsum(0)]),
            "cell": atoms.pos.new_zeros(atoms.n_graphs * 3, 3),
        }
        feats = self.model(data, compute_force=False)["node_feats"]
        return extract_invariant(feats, num_layers=self.n_layers, num_features=self.n_inv, l_max=self.l_max)


def add_args(p) -> None:
    p.add_argument("--mace-model", default=FRESH, help="path to a MACE .model file (e.g. MACE-OFF23_small.model), or 'fresh' for a randomly initialized backbone")


def build_extractor(a) -> MaceExtractor:
    return MaceExtractor(*load_mace(a.mace_model))


def main(argv: list[str] | None = None) -> int:
    return cli_main(MODEL_NAME, "Fine-tune a MACE backbone with a pooled readout head on solvation free energy.", add_args, build_extractor, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
