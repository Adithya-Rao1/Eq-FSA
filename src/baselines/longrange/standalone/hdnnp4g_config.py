"""Configuration of the 4G-HDNNP: species, symmetry functions, network sizes, Gaussian widths and Ewald accuracy."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from .hdnnp4g_descriptors import SymmetryConfig

DEFAULT_SPECIES = (1, 6, 7, 8, 11, 17)


@dataclass
class HDNNP4GConfig:
    species: tuple[int, ...] = DEFAULT_SPECIES
    symmetry: SymmetryConfig = field(default_factory=SymmetryConfig)
    hidden: tuple[int, ...] = (15, 15)
    hardness_init: float = 6.0  # eV / e^2
    sigma: dict[int, float] | None = None  # Gaussian widths in A; None means covalent radii
    ewald_eps: float = 1e-8
    ewald_r_cut: float | None = None  # None: large enough for the Gaussian correction at ewald_eps
    dtype: str = "float64"

    def to_dict(self) -> dict:
        out = asdict(self)
        out["sigma"] = None if self.sigma is None else {str(k): v for k, v in self.sigma.items()}
        return out

    @classmethod
    def from_dict(cls, data: dict | "HDNNP4GConfig" | None) -> "HDNNP4GConfig":
        if isinstance(data, cls):
            return data
        data = dict(data or {})
        sym = data.pop("symmetry", None)
        if isinstance(sym, dict):
            sym = SymmetryConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in sym.items()})
        known = {f.name for f in fields(cls)}
        extra = set(data) - known
        if extra:
            raise ValueError(f"unknown HDNNP4GConfig keys: {sorted(extra)}")
        for key in ("species", "hidden"):
            if key in data:
                data[key] = tuple(int(v) for v in data[key])
        if data.get("sigma") is not None:
            data["sigma"] = {int(k): float(v) for k, v in data["sigma"].items()}
        return cls(**data, **({"symmetry": sym} if sym is not None else {}))
