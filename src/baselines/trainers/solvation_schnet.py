"""SchNet feature extractor for the solvation head: scalar atom representation, fresh or taken from a trained SchNetPack model."""
from __future__ import annotations

import dataclasses
import sys

import torch
from torch import nn

from baselines.trainers.solvation_head import AtomBatch, cli_main, radius_edges
from baselines.trainers.spk_launch import ensure_schnetpack_importable

MODEL_NAME = "solvation_schnet"
FRESH = "fresh"


@dataclasses.dataclass(frozen=True)
class SpkConfig:
    n_atom_basis: int = 128
    n_interactions: int = 6
    n_rbf: int = 20
    cutoff: float = 5.0


def build_representation(cfg: SpkConfig = SpkConfig()) -> nn.Module:
    ensure_schnetpack_importable()
    import schnetpack as spk

    return spk.representation.SchNet(cfg.n_atom_basis, cfg.n_interactions, spk.nn.GaussianRBF(n_rbf=cfg.n_rbf, cutoff=cfg.cutoff), spk.nn.CosineCutoff(cfg.cutoff))


def load_representation(source: str, build) -> tuple[nn.Module, str]:
    if source == FRESH:
        return build(), "fresh (random init, no pretrained weights)"
    ensure_schnetpack_importable()
    return torch.load(source, map_location="cpu", weights_only=False).representation, f"representation of trained model {source}"


class SpkExtractor(nn.Module):
    # Works for any SchNetPack representation that writes `scalar_representation` from atomic numbers and pair vectors.
    def __init__(self, representation: nn.Module, cutoff: float, description: str):
        super().__init__()
        self.representation, self.cutoff, self.description = representation, cutoff, description
        self.out_dim = int(representation.embedding.embedding_dim)

    def forward(self, atoms: AtomBatch) -> torch.Tensor:
        idx_j, idx_i = radius_edges(atoms.pos, atoms.batch, self.cutoff)
        inputs = {"_atomic_numbers": atoms.z, "_idx_i": idx_i, "_idx_j": idx_j, "_Rij": atoms.pos[idx_j] - atoms.pos[idx_i]}
        return self.representation(inputs)["scalar_representation"]


def add_args(p) -> None:
    p.add_argument("--backbone-model", default=FRESH, help="path to a trained SchNetPack model whose representation is reused, or 'fresh'")
    p.add_argument("--cutoff", type=float, default=SpkConfig.cutoff)


def build_extractor(a) -> SpkExtractor:
    rep, desc = load_representation(a.backbone_model, lambda: build_representation(SpkConfig(cutoff=a.cutoff)))
    return SpkExtractor(rep, a.cutoff, desc)


def main(argv: list[str] | None = None) -> int:
    return cli_main(MODEL_NAME, "Fine-tune a SchNet backbone with a pooled readout head on solvation free energy.", add_args, build_extractor, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
