"""EquiformerV2 feature extractor for the solvation head: l=0 channels of the final node embedding, fresh backbone (no pretrained weights suit organic molecules)."""
from __future__ import annotations

import dataclasses
import sys

import torch
from torch import nn

from baselines.trainers.solvation_head import AtomBatch, cli_main

MODEL_NAME = "solvation_equiformer"
MAX_ELEMENTS = 100


@dataclasses.dataclass(frozen=True)
class EqV2Cfg:
    max_radius: float = 5.0
    max_neighbors: int = 50
    num_layers: int = 6
    sphere_channels: int = 64
    attn_hidden_channels: int = 32
    num_heads: int = 4
    attn_alpha_channels: int = 16
    attn_value_channels: int = 8
    ffn_hidden_channels: int = 64
    lmax: int = 3
    mmax: int = 2
    grid_resolution: int = 12
    edge_channels: int = 64
    num_distance_basis: int = 64
    avg_num_nodes: float = 15.0
    avg_degree: float = 12.0


def build_backbone(cfg: EqV2Cfg = EqV2Cfg()) -> nn.Module:
    from fairchem.core.models.equiformer_v2.equiformer_v2 import EquiformerV2Backbone

    return EquiformerV2Backbone(
        use_pbc=False, use_pbc_single=False, regress_forces=False, otf_graph=True, max_neighbors=cfg.max_neighbors, max_radius=cfg.max_radius,
        max_num_elements=MAX_ELEMENTS, num_layers=cfg.num_layers, sphere_channels=cfg.sphere_channels, attn_hidden_channels=cfg.attn_hidden_channels,
        num_heads=cfg.num_heads, attn_alpha_channels=cfg.attn_alpha_channels, attn_value_channels=cfg.attn_value_channels,
        ffn_hidden_channels=cfg.ffn_hidden_channels, norm_type="layer_norm_sh", lmax_list=[cfg.lmax], mmax_list=[cfg.mmax],
        grid_resolution=cfg.grid_resolution, edge_channels=cfg.edge_channels, num_distance_basis=cfg.num_distance_basis, distance_function="gaussian",
        attn_activation="silu", ffn_activation="silu", use_grid_mlp=True, use_sep_s2_act=True, alpha_drop=0.0, drop_path_rate=0.0, proj_drop=0.0,
        weight_init="uniform", avg_num_nodes=cfg.avg_num_nodes, avg_degree=cfg.avg_degree,
    )


class EquiformerExtractor(nn.Module):
    def __init__(self, backbone: nn.Module, description: str = "fresh EquiformerV2 (random init, no pretrained weights)"):
        super().__init__()
        self.backbone, self.description, self.out_dim = backbone, description, int(backbone.sphere_channels)

    def forward(self, atoms: AtomBatch) -> torch.Tensor:
        from torch_geometric.data import Batch

        data = Batch(
            pos=atoms.pos, atomic_numbers=atoms.z, batch=atoms.batch, natoms=torch.bincount(atoms.batch, minlength=atoms.n_graphs),
            cell=atoms.pos.new_zeros(atoms.n_graphs, 3, 3),
        )
        return self.backbone(data)["node_embedding"].embedding[:, 0, :]


def add_args(p) -> None:
    c = EqV2Cfg()
    p.add_argument("--num-layers", type=int, default=c.num_layers)
    p.add_argument("--sphere-channels", type=int, default=c.sphere_channels)
    p.add_argument("--max-radius", type=float, default=c.max_radius)


def build_extractor(a) -> EquiformerExtractor:
    return EquiformerExtractor(build_backbone(EqV2Cfg(max_radius=a.max_radius, num_layers=a.num_layers, sphere_channels=a.sphere_channels)))


def main(argv: list[str] | None = None) -> int:
    return cli_main(MODEL_NAME, "Fine-tune an EquiformerV2 backbone with a pooled readout head on solvation free energy.", add_args, build_extractor, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
