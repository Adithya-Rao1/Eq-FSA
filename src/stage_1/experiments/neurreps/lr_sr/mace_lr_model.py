"""MACE with a per-layer long-range branch (RSA or Eq-FSA). The branch reads each interaction layer's
input scalars and is mixed into the layer's output scalars as g*sr + (1-g)*lr, g = sigmoid(alpha_lr_sr). Done with forward hooks."""
from __future__ import annotations

import functools

import torch
import torch.nn as nn

from stage_1.experiments.neurreps.lr_sr.lr_kspace import select_kspace
from stage_1.experiments.neurreps.lr_sr.rsa_attention import RSAAttention
from stage_1.lr_restructure.aggregation import MasterNodeAggregator
from stage_1.lr_restructure.broadcast import MasterBroadcastAttention
from stage_1.lr_restructure.update import MasterNodeUpdate
from stage_1.model import masked_weighted_com, seed_equivariant_features
from utils.pw_bases import minimum_image
from utils.se3_utils import AggregateFeatures, EquivariantLinear, EquivariantRMSNorm, RadialNetwork

MACE_OFF_MODEL_SIZE = "small"
MACE_OFF_DTYPE = "float32"
CHARGE_TO_ELEMENT = {1.0: 1, -1.0: 8}  # +1e -> H (Z=1), -1e -> O (Z=8); frozen MACE-OFF needs real elements
CHARGE_TO_ELEMENT_SCRATCH = {1.0: 1, -1.0: 2}


def load_frozen_mace_off(model_size: str = MACE_OFF_MODEL_SIZE, device: str = "cpu", default_dtype: str = MACE_OFF_DTYPE):
    from mace.calculators.foundations_models import mace_off

    mace_model = mace_off(model=model_size, device=device, default_dtype=default_dtype, return_raw_model=True)
    mace_model.to(device=device, dtype=getattr(torch, default_dtype))
    for p in mace_model.parameters():
        p.requires_grad_(False)
    return mace_model


def unfreeze_readouts(mace_model) -> None:
    for p in mace_model.readouts.parameters():
        p.requires_grad_(True)


def build_z_table(mace_model):
    from mace.tools.utils import AtomicNumberTable

    return AtomicNumberTable(mace_model.atomic_numbers.tolist())


def build_scratch_z_table():
    from mace.tools.utils import AtomicNumberTable

    return AtomicNumberTable(sorted(set(CHARGE_TO_ELEMENT_SCRATCH.values())))


def configuration_to_atomic_data(
    positions: torch.Tensor, types: torch.Tensor, box: float, z_table, cutoff: float,
    charge_to_element: "dict | None" = None,
):
    import numpy as np
    from mace.data import AtomicData, Configuration

    from stage_1.experiments.neurreps.lr_sr.dataset import POSITIVE_TYPE_IDX

    charge_to_element = charge_to_element if charge_to_element is not None else CHARGE_TO_ELEMENT
    atomic_numbers = np.array(
        [charge_to_element[1.0] if int(t.item()) == POSITIVE_TYPE_IDX else charge_to_element[-1.0] for t in types],
        dtype=int,
    )
    config = Configuration(
        atomic_numbers=atomic_numbers,
        positions=positions.detach().cpu().numpy().astype(np.float64),
        properties={},
        property_weights={},
        cell=np.eye(3) * box,
        pbc=(True, True, True),
    )
    return AtomicData.from_config(config, z_table=z_table, cutoff=cutoff)


def batch_configurations(
    positions_batch: torch.Tensor, types_batch: torch.Tensor, boxes, z_table, cutoff: float, device,
    idx_batch: "torch.Tensor | None" = None, graph_cache: "dict | None" = None,
    charge_to_element: "dict | None" = None,
):
    from mace.tools.torch_geometric.batch import Batch

    data_list = []
    for b in range(positions_batch.shape[0]):
        cache_key = int(idx_batch[b].item()) if (idx_batch is not None and graph_cache is not None) else None
        if cache_key is not None and cache_key in graph_cache:
            data_list.append(graph_cache[cache_key])
        else:
            data = configuration_to_atomic_data(
                positions_batch[b], types_batch[b], float(boxes[b]), z_table, cutoff,
                charge_to_element=charge_to_element,
            )
            if cache_key is not None:
                graph_cache[cache_key] = data
            data_list.append(data)
    batch = Batch.from_data_list(data_list)
    return batch.to(device)


def compute_avg_num_neighbors(
    dataset, z_table, cutoff: float, charge_to_element: dict, num_samples: int = 50,
) -> float:
    import numpy as np

    n = min(num_samples, len(dataset))
    counts = []
    for i in range(n):
        cfg = dataset.configs[i]
        data = configuration_to_atomic_data(
            cfg["x"], cfg["types"], float(cfg["box"]), z_table, cutoff, charge_to_element=charge_to_element,
        )
        counts.append(data.edge_index.shape[1] / data.positions.shape[0])
    return float(np.mean(counts))


def build_scratch_mace(z_table, config: dict, device):
    import numpy as np
    from e3nn import o3
    from mace import modules

    num_elements = len(z_table)
    feature_dim = config["feature_dim"]
    hidden_irreps = o3.Irreps(f"{feature_dim}x0e + {feature_dim}x1o + {feature_dim}x2e")
    model = modules.ScaleShiftMACE(
        r_max=config.get("mace_r_max", 5.0),
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"],
        num_interactions=config.get("mace_num_interactions", 2),
        num_elements=num_elements,
        hidden_irreps=hidden_irreps,
        edge_irreps=None,
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=np.zeros(num_elements),
        apply_cutoff=True,
        avg_num_neighbors=config["avg_num_neighbors"],
        atomic_numbers=z_table.zs,
        use_reduced_cg=False,
        use_so3=False,
        use_edge_irreps_first=False,
        cueq_config=None,
        correlation=config.get("mace_correlation", 3),
        gate=modules.gate_dict["silu"],
        pair_repulsion=False,
        distance_transform="None",
        radial_MLP=[config["hidden_dim"]] * 3,
        radial_type="bessel",
        atomic_inter_scale=config.get("atomic_inter_scale", 1.0),
        atomic_inter_shift=config.get("atomic_inter_shift", 0.0),
        heads=None,
        embedding_specs=None,
        use_embedding_readout=False,
        use_last_readout_only=False,
        use_agnostic_product=False,
    )
    return model.to(device=device, dtype=torch.get_default_dtype())


class EqFSALRLayer(nn.Module):
    """Eq-FSA branch for one MACE layer: master-node pooling, Fourier-space update, broadcast back, reduced to per-atom scalars."""

    def __init__(
        self, feature_dim: int, hidden_dim: int, num_master_nodes: int, num_broadcast_heads: int, rbf_num_basis: int,
        rbf_min: float, rbf_cutoff: float, lr_sigma, alpha_floor: float, max_degree: int = 2, out_scale_init: float = 0.01,
    ):
        super().__init__()
        self.num_master_nodes = num_master_nodes
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale_init)))
        self.seed_radial_net = RadialNetwork(num_basis=1, hidden_dim=hidden_dim)
        self.g_a_init = nn.Parameter(torch.randn(num_master_nodes, feature_dim) * 0.1)
        self.lr_aggregator = MasterNodeAggregator(feature_dim, num_master_nodes, hidden_dim, rbf_num_basis, rbf_min, rbf_cutoff)
        self.lr_update = MasterNodeUpdate(sigma=lr_sigma, alpha_floor=alpha_floor)
        self.W_master_self = EquivariantLinear(feature_dim, feature_dim)
        self.master_ln = EquivariantRMSNorm(feature_dim, degree=0)
        self.lr_broadcast = MasterBroadcastAttention(RadialNetwork, max_degree, feature_dim, hidden_dim, num_heads=num_broadcast_heads)
        self.fusion_pool = AggregateFeatures(out_feat_dim=feature_dim, inp_feat_dim=feature_dim, hidden_dim=hidden_dim)

    def forward(self, f0: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor, V: torch.Tensor, kspace) -> torch.Tensor:
        B = f0.shape[0]
        f_in0 = f0.unsqueeze(-1)
        masses = mask.to(positions.dtype)
        x_com, _ = masked_weighted_com(positions, masses, mask, V=V)  # periodic (circular) mean, so wrapping an atom changes nothing
        x_wrapped = minimum_image(positions, V)
        seeded = seed_equivariant_features(f0, self.seed_radial_net, positions, masses, mask, V)
        f_atoms = {0: f_in0, 1: seeded[1], 2: seeded[2]}

        g_a = self.g_a_init.unsqueeze(0).expand(B, -1, -1).unsqueeze(-1).clone()
        X_a = x_com.unsqueeze(1).expand(B, self.num_master_nodes, -1).clone()
        pooled, X_a_new = self.lr_aggregator(g_a.squeeze(-1), f0, x_wrapped, X_a, mask, V)
        g_a_new = self.lr_update(pooled, X_a_new, V, kspace.kvecs, kspace.mask)
        g_a_out = self.master_ln(self.W_master_self(g_a) + g_a_new.unsqueeze(-1))
        fusion = self.lr_broadcast(f_atoms, g_a_out, X_a_new, x_wrapped, mask, V)
        return self.out_scale * self.fusion_pool(fusion[0], fusion[1], fusion[2]).squeeze(-1)


class RSALRLayer(nn.Module):
    """RSA branch for one MACE layer, no output norm as in the official code."""

    def __init__(self, feature_dim: int, r_cut: float, sigma, n_max, eps_real: float, eps_k: float, eps_mass: float):
        super().__init__()
        self.attn = RSAAttention(feature_dim, r_cut, sigma=sigma, n_max=n_max, eps_real=eps_real, eps_k=eps_k, eps_mass=eps_mass)

    def forward(self, f0: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor, V: torch.Tensor, kspace) -> torch.Tensor:
        return self.attn(f0.unsqueeze(-1), positions, mask, V, kspace=kspace).squeeze(-1)


LR_VARIANTS = ("eqfsa_lr", "rsa")


class MaceLRModel(nn.Module):
    """variant: none (frozen MACE-OFF), sr_only, rsa, eqfsa_lr (last three trained from scratch). n_max / rsa_sigma = None use the
    official auto k grid and sigma. feature_dim must equal MACE's number of 0e channels."""

    def __init__(
        self, mace_model, variant: str, feature_dim: int = 32, hidden_dim: int = 64,
        n_max=None, num_master_nodes: int = 4, rsa_sigma=None, num_broadcast_heads: int = 4,
        rbf_num_basis: int = 12, rbf_min: float = 0.3, rbf_cutoff: float = 25.0,
        lr_sigma=None, alpha_floor: float = 1e-4, eps_real: float = 1e-3, eps_k: float = 1e-4, eps_mass: float = 1e-3,
        eqfsa_out_scale_init: float = 0.01, from_scratch: bool = False, charge_to_element: "dict | None" = None,
    ):
        super().__init__()
        assert variant in ("none", "sr_only") + LR_VARIANTS
        self.mace_model = mace_model
        self.variant = variant
        self.feature_dim = feature_dim
        self.n_max, self.rsa_sigma = n_max, rsa_sigma
        self.eps = (eps_real, eps_k, eps_mass)
        self.from_scratch = from_scratch
        self.charge_to_element = charge_to_element if charge_to_element is not None else CHARGE_TO_ELEMENT
        self._graph_cache: dict = {}
        self._ctx = None
        self._scalars_in: dict = {}
        for p in self.mace_model.parameters():
            p.requires_grad_(from_scratch)
        if variant == "none":
            return
        if variant == "sr_only":
            if not from_scratch:
                unfreeze_readouts(self.mace_model)
            return
        if not from_scratch:
            raise ValueError(f"variant {variant!r} is trained end to end with MACE (as in the official RSA code); use --mace-from-scratch")

        self.r_cut = float(mace_model.r_max)
        self.alpha_lr_sr = nn.Parameter(torch.tensor(0.0))
        num_layers = len(mace_model.interactions)
        if variant == "rsa":
            layers = [RSALRLayer(feature_dim, self.r_cut, rsa_sigma, n_max, eps_real, eps_k, eps_mass) for _ in range(num_layers)]
        else:
            layers = [EqFSALRLayer(feature_dim, hidden_dim, num_master_nodes, num_broadcast_heads, rbf_num_basis, rbf_min, rbf_cutoff,
                                   lr_sigma, alpha_floor, out_scale_init=eqfsa_out_scale_init) for _ in range(num_layers)]
        self.lr_layers = nn.ModuleList(layers)
        for i, (interaction, product) in enumerate(zip(mace_model.interactions, mace_model.products)):
            interaction.register_forward_pre_hook(functools.partial(self._capture_scalars, i), with_kwargs=True)
            product.register_forward_hook(functools.partial(self._mix_lr, i), with_kwargs=True)

    def _capture_scalars(self, i, module, args, kwargs):
        if self._ctx is None:
            return None
        node_feats = kwargs["node_feats"] if "node_feats" in kwargs else args[1]
        self._scalars_in[i] = node_feats[:, : self.feature_dim]
        return None

    def _mix_lr(self, i, module, args, kwargs, output):
        if self._ctx is None:
            return None
        ctx, C = self._ctx, self.feature_dim
        s_in = self._scalars_in.pop(i)
        assert s_in.shape == (ctx["B"] * ctx["N"], C), (s_in.shape, ctx["B"], ctx["N"], C)
        lr = self.lr_layers[i](s_in.reshape(ctx["B"], ctx["N"], C), ctx["positions"], ctx["mask"], ctx["V"], ctx["kspace"])
        gate = torch.sigmoid(self.alpha_lr_sr)
        mixed = gate * output[:, :C] + (1.0 - gate) * lr.reshape(-1, C)
        return torch.cat([mixed, output[:, C:]], dim=-1)

    def forward(self, positions_batch: torch.Tensor, types_batch, charges_batch, boxes, z_table, cutoff: float,
                device, idx=None):
        # charges_batch is unused: the charge sign reaches the LR branch through the element it maps to
        mace_batch = batch_configurations(
            positions_batch.detach(), types_batch, boxes, z_table, cutoff, device,
            idx_batch=idx, graph_cache=self._graph_cache, charge_to_element=self.charge_to_element,
        )
        B, N = positions_batch.shape[0], positions_batch.shape[1]
        mace_batch.positions = positions_batch.reshape(-1, 3)
        data_dict = mace_batch.to_dict()

        if self.variant in LR_VARIANTS:
            V = torch.stack([torch.eye(3, device=device, dtype=positions_batch.dtype) * float(b) for b in boxes], dim=0)
            kspace = select_kspace(V, self.r_cut, sigma=self.rsa_sigma, n_max=self.n_max,
                                   eps_real=self.eps[0], eps_k=self.eps[1], eps_mass=self.eps[2])
            self._ctx = dict(B=B, N=N, positions=positions_batch, V=V, kspace=kspace,
                             mask=torch.ones(B, N, dtype=torch.bool, device=device))
        try:
            out = self.mace_model(data_dict, training=self.training, compute_force=False)
        finally:
            self._ctx = None
            self._scalars_in.clear()
        node_energy = out["node_energy"].reshape(B, N).to(positions_batch.dtype)

        node_e0 = self.mace_model.atomic_energies_fn(data_dict["node_attrs"]).squeeze(-1)
        node_e0 = node_e0.reshape(B, N).to(positions_batch.dtype)
        return (node_energy - node_e0).sum(dim=1)


def compute_energy_and_forces(model: MaceLRModel, positions_batch, types_batch, charges_batch, boxes, z_table, cutoff, device, idx=None):
    x = positions_batch.clone().requires_grad_(True)
    U = model(x, types_batch, charges_batch, boxes, z_table, cutoff, device, idx=idx)
    (grad_x,) = torch.autograd.grad(U.sum(), x, create_graph=model.training)
    return U, -grad_x
