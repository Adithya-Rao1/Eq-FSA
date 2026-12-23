"""LODE baseline: short-range density power spectrum plus species-resolved Coulomb potential-field coefficients, MLP head, autograd forces."""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch
from torch import Tensor, nn

from baselines.contract.batch import Batch, ModelOutput, energy_and_forces
from baselines.contract.registry import register
from baselines.longrange.standalone.lode_basis import RadialBank, RadialConfig
from baselines.longrange.standalone.lode_lr import LongRangeConfig, featomic_coefficients, isolated_coefficients, periodic_coefficients
from baselines.longrange.standalone.lode_sr import ShortRangeConfig, density_coefficients, feature_dim, power_spectrum

DEFAULT_SPECIES = (1, 6, 7, 8, 9, 11, 16, 17)
LR_BACKENDS = ("torch", "featomic")
STD_FLOOR = 1e-8  # a feature that never varies (absent species) stays centered, not blown up


@dataclass(frozen=True)
class LodeConfig:
    species: tuple[int, ...] = DEFAULT_SPECIES
    sr: ShortRangeConfig = field(default_factory=ShortRangeConfig)
    lr: LongRangeConfig = field(default_factory=LongRangeConfig)
    radial: RadialConfig = field(default_factory=RadialConfig)
    hidden: tuple[int, ...] = (64, 64)  # empty tuple is a linear head
    use_sr: bool = True
    use_lr: bool = True
    lr_backend: str = "torch"
    dtype: str = "float64"
    seed: int = 0

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "LodeConfig":
        nested = {"sr": ShortRangeConfig, "lr": LongRangeConfig, "radial": RadialConfig}
        kw = {k: (nested[k](**v) if k in nested else v) for k, v in d.items() if k in {f.name for f in fields(LodeConfig)}}
        for name in ("species", "hidden"):
            if name in kw:
                kw[name] = tuple(kw[name])
        return LodeConfig(**kw)


class LodeModel(nn.Module):
    """E = sum_i [MLP(standardized features_i, onehot Z_i) + ref_{Z_i}]; the total charge is not an input."""

    def __init__(self, cfg: LodeConfig):
        super().__init__()
        if cfg.lr_backend not in LR_BACKENDS:
            raise ValueError(f"lr_backend must be one of {LR_BACKENDS}, got {cfg.lr_backend!r}")
        if not (cfg.use_sr or cfg.use_lr):
            raise ValueError("at least one of use_sr and use_lr must be on")
        self.cfg = cfg
        dtype = getattr(torch, cfg.dtype)
        s = len(cfg.species)
        self.bank = RadialBank(cfg.radial, cfg.lr.resolved_k_cutoff(), dtype) if cfg.use_lr else None
        self.n_features = (feature_dim(cfg.sr, s) if cfg.use_sr else 0) + (s * cfg.radial.n_radial if cfg.use_lr else 0)
        layers, width = [], self.n_features + s
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            for h in cfg.hidden:
                layers += [nn.Linear(width, h), nn.SiLU()]
                width = h
            layers.append(nn.Linear(width, 1))
        self.head = nn.Sequential(*layers).to(dtype)
        self.register_buffer("lookup", torch.full((120,), -1, dtype=torch.long), persistent=False)
        self.lookup[list(cfg.species)] = torch.arange(s)
        self.register_buffer("mean", torch.zeros(self.n_features, dtype=dtype))
        self.register_buffer("std", torch.ones(self.n_features, dtype=dtype))
        self.register_buffer("ref", torch.zeros(s, dtype=dtype))

    def species_index(self, atomic_numbers: Tensor) -> Tensor:
        idx = self.lookup[atomic_numbers]
        if bool((idx < 0).any()):
            missing = sorted(set(atomic_numbers[idx < 0].tolist()))
            raise ValueError(f"elements {missing} are not in the model species {list(self.cfg.species)}")
        return idx

    def long_range(self, batch: Batch, species: Tensor) -> Tensor:
        n, s = batch.positions.shape[0], len(self.cfg.species)
        out = batch.positions.new_zeros(n, s, self.cfg.radial.n_radial)
        periodic_atoms = batch.pbc.any(dim=1)[batch.graph_index]
        for mask, periodic in ((periodic_atoms, True), (~periodic_atoms, False)):
            if not bool(mask.any()):
                continue
            rows = torch.nonzero(mask, as_tuple=True)[0]
            gids, gi = torch.unique(batch.graph_index[rows], return_inverse=True)
            pos, sp = batch.positions[rows], species[rows]
            if not periodic:
                part = isolated_coefficients(self.bank, self.cfg.lr, pos, sp, gi, s)
            elif self.cfg.lr_backend == "featomic":
                part = featomic_coefficients(self.cfg.lr, self.cfg.radial, pos, batch.atomic_numbers[rows], gi, batch.cell[gids], list(self.cfg.species))
            else:
                part = periodic_coefficients(self.bank, self.cfg.lr, pos, sp, gi, batch.cell[gids], s)
            out = out.index_copy(0, rows, part)
        return out.flatten(1)

    def features(self, batch: Batch, species: Tensor) -> Tensor:
        parts = []
        if self.cfg.use_sr:
            coeffs = density_coefficients(self.cfg.sr, batch.positions, species, batch.graph_index, batch.cell, batch.pbc, len(self.cfg.species))
            parts.append(power_spectrum(self.cfg.sr, coeffs))
        if self.cfg.use_lr:
            parts.append(self.long_range(batch, species))
        return torch.cat(parts, dim=-1)

    def atomic_energies(self, features: Tensor, species: Tensor) -> Tensor:
        onehot = torch.nn.functional.one_hot(species, len(self.cfg.species)).to(features.dtype)
        x = torch.cat([(features - self.mean) / self.std, onehot], dim=-1)
        return self.head(x).squeeze(-1) + self.ref[species]

    def energy(self, batch: Batch) -> Tensor:
        species = self.species_index(batch.atomic_numbers)
        e_atom = self.atomic_energies(self.features(batch, species), species)
        return e_atom.new_zeros(batch.num_graphs).index_add(0, batch.graph_index, e_atom)

    def forward(self, batch: Batch) -> ModelOutput:
        return energy_and_forces(self.energy, batch)

    @torch.no_grad()
    def fit_feature_statistics(self, batches: list[Batch]) -> None:
        """Mean and std of the features over all atoms of the batches, accumulated in float64."""
        total, square, count = 0.0, 0.0, 0
        for b in batches:
            x = self.features(b, self.species_index(b.atomic_numbers)).double()
            total, square, count = total + x.sum(0), square + (x * x).sum(0), count + x.shape[0]
        mean = total / count
        self.mean.copy_(mean)
        self.std.copy_(((square / count - mean**2).clamp(min=0).sqrt()).clamp(min=STD_FLOOR))

    @torch.no_grad()
    def fit_references(self, batches: list[Batch], energies: list[Tensor]) -> None:
        """Per-species reference energies: least squares of the total energy on species counts."""
        counts = []
        for b in batches:
            onehot = torch.nn.functional.one_hot(self.species_index(b.atomic_numbers), len(self.cfg.species)).double()
            counts.append(onehot.new_zeros(b.num_graphs, onehot.shape[1]).index_add(0, b.graph_index, onehot))
        sol = torch.linalg.lstsq(torch.cat(counts).cpu(), torch.cat(energies).cpu().double().unsqueeze(-1), driver="gelsd").solution
        self.ref.copy_(sol.squeeze(-1).to(self.ref.device, self.ref.dtype))


@register("lode")
def build_lode(cfg: LodeConfig | dict | None = None, **kw) -> LodeModel:
    if isinstance(cfg, dict):
        cfg = LodeConfig.from_dict(cfg)
    return LodeModel(cfg or LodeConfig(**kw))
