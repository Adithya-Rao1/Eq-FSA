"""E4 solvation tables: one per dataset and split kind, rows models plus the classical and bundled GAFF rows, columns MAE and RMSE in kcal/mol and meV."""
from __future__ import annotations

from baselines.report.e2_tables import EXPECTED_MODELS, Column, TableSpec, build_table, write_tables

GAFF_COLUMN = "gaff_column"
CLASSICAL = ("gaff2", "openff", GAFF_COLUMN)
E4_MODELS = EXPECTED_MODELS + CLASSICAL
E4_COLUMNS = (Column("mae_kcal_per_mol", "MAE", "kcal/mol"), Column("rmse_kcal_per_mol", "RMSE", "kcal/mol"),
              Column("mae_meV", "MAE", "meV", 1), Column("rmse_meV", "RMSE", "meV", 1))
E4_GROUPS = (("freesolv", "random"), ("freesolv", "scaffold"), ("solvtum", "random"), ("solvtum", "solute"), ("solvtum", "solvent"),
             ("combined", "random"), ("combined", "solute"), ("combined", "solvent"))


def e4_specs(groups: tuple = E4_GROUPS, models: tuple = E4_MODELS) -> list:
    return [TableSpec("E4", f"E4 solvation free energy, {dataset} / {split} split", E4_COLUMNS, models, dataset=dataset, split=split)
            for dataset, split in groups]


def gaff_column_record_metrics(metrics: dict) -> dict:
    """Rename the gaff_column_metrics keys (gaff_mae_kcal_per_mol, ...) to the model-agnostic E4 names."""
    return {k.removeprefix("gaff_"): v for k, v in metrics.items() if k.startswith("gaff_")}


def write_e4_reports(records: list, out_dir: str, specs: list | None = None) -> dict:
    return write_tables([build_table(records, spec) for spec in (specs or e4_specs())], out_dir, "e4_tables")
