"""Allegro feature extractor for the solvation head: final edge latents summed onto their center atom, fresh backbone (no pretrained Allegro weights exist)."""
from __future__ import annotations

import sys

import torch

from baselines.trainers.nequip_wrapper import ALLEGRO_MODEL
from baselines.trainers.solvation_head import AtomBatch, cli_main
from baselines.trainers.solvation_nequip import NequipCfg, NequipExtractor, add_args, build_graph_model, model_config

MODEL_NAME = "solvation_allegro"
BACKBONE_BUILDERS = ["allegro.model.Allegro"]


class AllegroExtractor(NequipExtractor):
    def forward(self, atoms: AtomBatch) -> torch.Tensor:
        data = self.model(self.graph_inputs(atoms))
        edge = data["edge_features"]
        return edge.new_zeros(len(atoms.z), edge.shape[-1]).index_add_(0, data["edge_index"][0], edge)


def build_allegro(cfg: NequipCfg = NequipCfg(), **over) -> AllegroExtractor:
    model = build_graph_model(model_config(cfg, ALLEGRO_MODEL, BACKBONE_BUILDERS, **over))
    out_dim = int(over.get("latent_mlp_latent_dimensions", ALLEGRO_MODEL["latent_mlp_latent_dimensions"])[-1])
    return AllegroExtractor(model, cfg, out_dim, f"fresh Allegro (random init, no pretrained weights), r_max {cfg.r_max}")


def build_extractor(a) -> AllegroExtractor:
    return build_allegro(NequipCfg(a.r_max, a.avg_num_neighbors))


def main(argv: list[str] | None = None) -> int:
    return cli_main(MODEL_NAME, "Fine-tune an Allegro backbone with a pooled readout head on solvation free energy.", add_args, build_extractor, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
