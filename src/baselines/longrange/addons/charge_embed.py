"""Total-charge embedding added to the initial atom features of SchNet and PaiNN (x0 = e_Z + e_Q)."""
from __future__ import annotations

import torch
from torch import Tensor, nn

CHARGE_INPUT = "total_charge"
CHARGE_MODES = ("none", "embed")


class ChargeEmbedding(nn.Module):
    # e_Q,i = Q * softmax_i(a[Z_i, s]) * v[Z_i, s] over the atoms of one graph, s = sign(Q); exactly 0 at Q = 0.
    def __init__(self, max_z: int, n_features: int):
        super().__init__()
        self.max_z = max_z
        self.logit = nn.Embedding(2 * max_z, 1)
        self.value = nn.Embedding(2 * max_z, n_features)

    def forward(self, z: Tensor, graph_index: Tensor, charge: Tensor) -> Tensor:
        n_graphs = charge.shape[0]
        charge = charge.to(self.value.weight.dtype)
        row = z + self.max_z * (charge[graph_index] < 0).long()
        logit = self.logit(row).squeeze(-1)
        peak = torch.full((n_graphs,), -torch.inf, dtype=logit.dtype, device=logit.device)
        peak = peak.scatter_reduce(0, graph_index, logit, "amax", include_self=False)
        weight = torch.exp(logit - peak[graph_index])
        total = torch.zeros(n_graphs, dtype=weight.dtype, device=weight.device).index_add(0, graph_index, weight)
        share = charge[graph_index] * weight / total[graph_index]
        return share[:, None] * self.value(row)


class ChargedEmbedding(nn.Module):
    # Drop-in for representation.embedding; set_context supplies the batch charges before the representation runs.
    def __init__(self, base: nn.Embedding):
        super().__init__()
        self.base = base
        self.charge_embed = ChargeEmbedding(base.num_embeddings, base.embedding_dim)
        self._context: tuple[Tensor, Tensor] | None = None

    def set_context(self, graph_index: Tensor, charge: Tensor) -> None:
        self._context = (graph_index, charge)

    def forward(self, z: Tensor) -> Tensor:
        if self._context is None:
            raise RuntimeError("ChargedEmbedding called without set_context")
        graph_index, charge = self._context
        return self.base(z) + self.charge_embed(z, graph_index, charge)


class ChargeConditioned(nn.Module):
    # Wraps a SchNetPack SchNet or PaiNN; reads inputs[CHARGE_INPUT] (B,) or (B,1).
    def __init__(self, representation: nn.Module):
        super().__init__()
        self.representation = representation
        representation.embedding = ChargedEmbedding(representation.embedding)

    def forward(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        if CHARGE_INPUT not in inputs:
            raise KeyError(f"inputs lack {CHARGE_INPUT!r}; the data and calculator must supply the per-frame total charge")
        from schnetpack import properties

        self.representation.embedding.set_context(inputs[properties.idx_m], inputs[CHARGE_INPUT].reshape(-1))
        return self.representation(inputs)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "representation" not in self._modules:
                raise
            return getattr(self._modules["representation"], name)


def build_charged_nnp(charge_mode: str = "embed", **kwargs) -> nn.Module:
    # model._target_ in the SchNetPack experiment config; kwargs are those of NeuralNetworkPotential.
    from schnetpack.model import NeuralNetworkPotential

    if charge_mode not in CHARGE_MODES:
        raise ValueError(f"charge_mode must be one of {CHARGE_MODES}, got {charge_mode!r}")
    if charge_mode == "embed":
        kwargs["representation"] = ChargeConditioned(kwargs["representation"])
    return NeuralNetworkPotential(**kwargs)


def make_charged_calculator(**kwargs):
    # SpkCalculator that passes atoms.info["total_charge"] (default 0) as a model input.
    from baselines.export.extxyz import frame_charge
    from schnetpack.interfaces import SpkCalculator

    class ChargedSpkCalculator(SpkCalculator):
        def calculate(self, atoms=None, *args, **kw):
            self.converter.additional_inputs = {CHARGE_INPUT: torch.tensor([frame_charge(atoms)])}
            return super().calculate(atoms, *args, **kw)

    return ChargedSpkCalculator(**kwargs)
