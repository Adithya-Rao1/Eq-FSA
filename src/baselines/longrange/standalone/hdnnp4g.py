"""4G-HDNNP (Ko et al. 2021): environment-dependent electronegativities, charge equilibration, charge-aware short-range energies."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from baselines.contract.batch import Batch, ModelOutput, energy_and_forces
from baselines.contract.registry import register
from baselines.longrange.kernels import EwaldConfig

from .hdnnp4g_config import HDNNP4GConfig
from .hdnnp4g_descriptors import num_features, symmetry_functions
from .hdnnp4g_geometry import from_padded, neighbor_tensors, pad_layout, to_padded
from .hdnnp4g_qeq import COULOMB_EV_ANGSTROM, coulomb_matrix, electrostatic_energy, solve_qeq

MAX_Z = 119


class AtomicNets(nn.Module):
    """One tanh MLP per species with a linear scalar output, applied to the atoms of that species."""

    def __init__(self, n_species: int, n_in: int, hidden: tuple[int, ...]):
        super().__init__()
        dims = (n_in, *hidden)
        self.nets = nn.ModuleList(
            nn.Sequential(*[m for i in range(len(hidden)) for m in (nn.Linear(dims[i], dims[i + 1]), nn.Tanh())], nn.Linear(dims[-1], 1))
            for _ in range(n_species)
        )

    def forward(self, x: Tensor, species: Tensor, mask: Tensor) -> Tensor:
        out = torch.zeros(x.shape[:2], dtype=x.dtype, device=x.device)
        for s, net in enumerate(self.nets):
            sel = (species == s) & mask
            if x.is_cuda:  # every net on every atom and a select: no boolean indexing, so no host sync
                out = out + torch.where(sel, net(x).squeeze(-1), torch.zeros_like(out))
            elif bool(sel.any()):
                out = out.index_put((sel,), net(x[sel]).squeeze(-1))
        return out


class HDNNP4G(nn.Module):
    def __init__(self, cfg: HDNNP4GConfig):
        super().__init__()
        self.cfg = cfg
        s, f = len(cfg.species), num_features(cfg.symmetry, len(cfg.species))
        dtype = getattr(torch, cfg.dtype)
        table = torch.full((MAX_Z,), -1, dtype=torch.long)
        table[list(cfg.species)] = torch.arange(s)
        self.register_buffer("species_table", table)
        self.register_buffer("sigma", torch.tensor([self._width(z) for z in cfg.species], dtype=dtype))
        self.register_buffer("e0", torch.zeros(s, dtype=dtype))
        self.register_buffer("sf_mean", torch.zeros(s, f, dtype=dtype))
        self.register_buffer("sf_std", torch.ones(s, f, dtype=dtype))
        self.chi_net = AtomicNets(s, f, cfg.hidden)
        self.short_net = AtomicNets(s, f + 1, cfg.hidden)
        self.hardness_raw = nn.Parameter(torch.full((s,), math.log(math.expm1(cfg.hardness_init)), dtype=dtype))
        self.to(dtype)
        gauss_reach = math.sqrt(-math.log(cfg.ewald_eps)) * 2.0 * float(self.sigma.max())
        self.ewald = EwaldConfig(r_cut=cfg.ewald_r_cut or gauss_reach, eps=cfg.ewald_eps, coulomb_constant=COULOMB_EV_ANGSTROM)

    def _width(self, z: int) -> float:
        if self.cfg.sigma and z in self.cfg.sigma:
            return self.cfg.sigma[z]
        from ase.data import covalent_radii

        return float(covalent_radii[z])

    @property
    def hardness(self) -> Tensor:
        return nn.functional.softplus(self.hardness_raw)

    def _species(self, atomic_numbers: Tensor) -> Tensor:
        idx = self.species_table[atomic_numbers]
        if bool((idx < 0).any()):
            raise ValueError(f"element outside the model species {self.cfg.species}")
        return idx

    def _layout(self, batch: Batch):
        b = batch.num_graphs
        lay = pad_layout(batch.graph_index, b)
        pos = to_padded(batch.positions, batch.graph_index, lay, b)
        species = to_padded(self._species(batch.atomic_numbers), batch.graph_index, lay, b)
        return lay, pos, species

    def raw_features(self, batch: Batch) -> Tensor:
        """Unscaled symmetry functions (N,F) in batch atom order."""
        lay, pos, species = self._layout(batch)
        nbr = neighbor_tensors(pos, lay.mask, batch.cell, batch.pbc, self.cfg.symmetry.r_cut)
        return from_padded(symmetry_functions(nbr, species, self.cfg.symmetry, len(self.cfg.species)), batch.graph_index, lay)

    def parts(self, batch: Batch) -> dict[str, Tensor]:
        """E_elec (B,), E_short (B,), charges q (N,) and electronegativities chi (N,)."""
        lay, pos, species = self._layout(batch)
        nbr = neighbor_tensors(pos, lay.mask, batch.cell, batch.pbc, self.cfg.symmetry.r_cut)
        g = symmetry_functions(nbr, species, self.cfg.symmetry, len(self.cfg.species))
        g = (g - self.sf_mean[species]) / self.sf_std[species]
        chi = self.chi_net(g, species, lay.mask)
        coulomb = coulomb_matrix(pos, lay.mask, self.sigma[species], batch.cell, batch.pbc, self.ewald)
        q = solve_qeq(coulomb, self.hardness[species], chi, lay.mask, batch.charge)
        e_atom = self.short_net(torch.cat([g, q[..., None]], dim=-1), species, lay.mask) + self.e0[species]
        e_short = (e_atom * lay.mask).sum(-1)
        gi = batch.graph_index
        return {"e_elec": electrostatic_energy(coulomb, q), "e_short": e_short, "q": from_padded(q, gi, lay), "chi": from_padded(chi, gi, lay)}

    def energy(self, batch: Batch) -> Tensor:
        p = self.parts(batch)
        return p["e_elec"] + p["e_short"]

    def forward(self, batch: Batch) -> ModelOutput:
        return energy_and_forces(self.energy, batch)

    @torch.no_grad()
    def fit_scaling(self, features: Tensor, atomic_numbers: Tensor) -> None:
        sp = self._species(atomic_numbers)
        for s in range(len(self.cfg.species)):
            x = features[sp == s]
            if len(x):
                std = x.std(0, unbiased=False)
                self.sf_mean[s] = x.mean(0)
                self.sf_std[s] = torch.where(std < 1e-8, torch.ones_like(std), std)

    @torch.no_grad()
    def fit_reference_energies(self, counts: Tensor, energies: Tensor) -> None:
        """Least-squares per-species energy offsets from composition counts (G,S) and total energies (G,)."""
        a, b = counts.detach().cpu().to(self.e0.dtype), energies.detach().cpu().to(self.e0.dtype)[:, None]
        self.e0.copy_(torch.linalg.lstsq(a, b, driver="gelsd").solution[:, 0])  # minimum-norm: gelsy is not unique for rank-deficient counts


@register("hdnnp4g")
def build_hdnnp4g(cfg: HDNNP4GConfig | dict | None = None) -> HDNNP4G:
    return HDNNP4G(HDNNP4GConfig.from_dict(cfg))
