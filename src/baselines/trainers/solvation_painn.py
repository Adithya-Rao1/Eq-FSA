"""PaiNN feature extractor for the solvation head: scalar atom representation, fresh or taken from a trained SchNetPack model."""
from __future__ import annotations

import sys

from torch import nn

from baselines.trainers.solvation_head import cli_main
from baselines.trainers.solvation_schnet import FRESH, SpkConfig, SpkExtractor, load_representation
from baselines.trainers.spk_launch import ensure_schnetpack_importable

MODEL_NAME = "solvation_painn"
PAINN_INTERACTIONS = 3


def build_representation(cfg: SpkConfig = SpkConfig(n_interactions=PAINN_INTERACTIONS)) -> nn.Module:
    ensure_schnetpack_importable()
    import schnetpack as spk

    return spk.representation.PaiNN(cfg.n_atom_basis, cfg.n_interactions, spk.nn.GaussianRBF(n_rbf=cfg.n_rbf, cutoff=cfg.cutoff), spk.nn.CosineCutoff(cfg.cutoff))


def add_args(p) -> None:
    p.add_argument("--backbone-model", default=FRESH, help="path to a trained SchNetPack PaiNN model whose representation is reused, or 'fresh'")
    p.add_argument("--cutoff", type=float, default=SpkConfig.cutoff)


def build_extractor(a) -> SpkExtractor:
    rep, desc = load_representation(a.backbone_model, lambda: build_representation(SpkConfig(n_interactions=PAINN_INTERACTIONS, cutoff=a.cutoff)))
    return SpkExtractor(rep, a.cutoff, desc)


def main(argv: list[str] | None = None) -> int:
    return cli_main(MODEL_NAME, "Fine-tune a PaiNN backbone with a pooled readout head on solvation free energy.", add_args, build_extractor, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
