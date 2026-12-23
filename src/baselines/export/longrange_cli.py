"""Command line for the E2 exporters: one registry export name per call, writes train/val/test extxyz plus split.json."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from baselines.export import longrange_export as lx

SPICE_FILE = "spice/SPICE.hdf5"
DIMER_NAME = "dimer_{cls}_fixed_train_test"
KO_NAMES = {"ko_c10": "ko_c10_random_90_10", "ko_ag3": "ko_ag3_random_90_10", "ko_nacl": "ko_nacl_random_90_10", "ko_aumgo": "ko_aumgo_random_90_10"}
CROSSCHECK_NAME = "dipeptides_crosscheck"
SN2_FILE, RANDOM_CHARGES_FILE = "longrange/e2b/sn2_reactions.npz", "longrange/e2c_random_charge/random_charge.xyz"


def _registry():
    from baselines.experiments import registry as r

    return r


def export_names() -> dict[str, tuple[str, ...]]:
    """Export name to the input files it reads, relative to the data root."""
    r = _registry()
    names = {s.name: tuple(s.manifest_paths) for s in (*r.E2A_SETS, r.E2B, r.E2C, r.E2D, *r.E2E_SETS, *r.E2F_SETS)}
    names[r.E2G.name] = (SPICE_FILE,)
    names[CROSSCHECK_NAME] = tuple(r.E2G.manifest_paths)
    return names


def _dimer(name: str, out: str, root: Path, cfg: lx.ExportConfig) -> dict:
    from baselines.datasets.dimers import DimerConfig

    cls = name.split("_")[1]
    index = {c: i for i, c in _registry().DIMER_CLASSES.items()}[cls]
    return lx.export_dimers(out, root, cfg, dimer_cfg=DimerConfig(classes={index: cls}))


def run_export(name: str, out: str, data_root: Path, cfg: lx.ExportConfig) -> dict:
    inputs = export_names()
    if name not in inputs:
        raise ValueError(f"unknown export name {name!r}; known: {', '.join(sorted(inputs))}")
    for rel in inputs[name]:
        if not (data_root / rel).exists():
            raise FileNotFoundError(f"missing input file for {name}: {data_root / rel}")
    r = _registry()
    if name.startswith("dimer_"):
        return _dimer(name, out, data_root, cfg)
    if name == r.E2B.name:
        return lx.export_sn2(str(data_root / SN2_FILE), out, cfg)
    if name == r.E2C.name:
        return lx.export_random_charges(str(data_root / RANDOM_CHARGES_FILE), out, cfg)
    if name == r.E2D.name:
        return lx.export_nacl(out, data_root, cfg)
    if name in KO_NAMES.values():
        return lx.export_ko(next(k for k, v in KO_NAMES.items() if v == name), out, data_root, cfg)
    if name == "water_random_80_10_10":
        return lx.export_water(out, data_root, cfg)
    if name == "water_rpbe_test_50":
        return lx.export_water_rpbe(out, data_root, cfg)
    if name == r.E2G.name:
        return lx.export_dipeptides_spice(out, data_root, cfg)
    return lx.export_dipeptides_xyz(out, data_root, cfg)


def default_data_root() -> Path:
    from baselines.datasets.water import data_root

    return data_root()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m baselines.export.longrange_cli",
        description="Export one E2 data set (registry export name) to train.xyz, val.xyz, test.xyz and split.json.",
        epilog="--list prints every name with its input files; the exports of the runbook are one call per name.",
    )
    p.add_argument("name", nargs="?", help="registry export name, e.g. ko_c10_random_90_10 or dimer_CC_fixed_train_test")
    p.add_argument("--list", action="store_true", help="print the export names and their input files, then exit")
    p.add_argument("--data-root", default=None, help="data root holding longrange/ and spice/ (default: $EQFSA_DATA_ROOT, else $HOME/scratch/data)")
    p.add_argument("--out", default=None, help="export directory (default: <data-root>/../exports/<name>)")
    p.add_argument("--seed", type=int, default=0, help="seed of the carved val/test split and of the Ko random split (default 0)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        for name, files in sorted(export_names().items()):
            print(f"{name}  <-  {', '.join(files)}")
        return 0
    if not args.name:
        print("error: give an export name or --list", file=sys.stderr)
        return 2
    root = Path(args.data_root) if args.data_root else default_data_root()
    out = args.out or str(root.parent / "exports" / args.name)
    try:
        record = run_export(args.name, out, root, lx.ExportConfig(seed=args.seed))
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    counts = {k: v["n"] for k, v in record["splits"].items()}
    print(f"{args.name}: {counts} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
