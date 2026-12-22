"""Eq-FSA placeholder: the only file that changes when the real model's interface is wired in."""
from __future__ import annotations

from baselines.contract.registry import ModelNotWired, register

MISSING = (
    "Eq-FSA is not wired to the model contract: missing an adapter from contract.Batch "
    "(positions, atomic_numbers, graph_index, cell, pbc, charge) to the stage_1 EnergyModel inputs, "
    "and autograd forces returned as contract.ModelOutput"
)


@register("eqfsa")
def build_eqfsa(**_):
    raise ModelNotWired(MISSING)
