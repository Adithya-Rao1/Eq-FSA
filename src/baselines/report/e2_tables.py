"""E2 tables: one per long-range dataset, rows models and columns metrics, mean and std over seeds with n shown and every gap marked MISSING."""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from baselines.report.aggregate import MODEL_LABEL
from baselines.report.schema_reader import Record

MISSING = "MISSING"
SEEDS = (0, 1, 2, 3, 4)
BASELINES = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")
LONG_RANGE = ("mace_les", "mace_rsa", "mace_ewald", "painn_les", "painn_rsa", "painn_ewald", "lode", "lorem", "hdnnp4g")
EXPECTED_MODELS = BASELINES + LONG_RANGE
CUTOFFS = (3.0, 4.5, 6.0, 8.0)
FORCE, ENERGY = "force_mae_meV_per_A", "energy_mae_meV_per_atom"


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    unit: str
    digits: int = 2


@dataclass(frozen=True)
class TableSpec:
    experiment_id: str
    title: str
    columns: tuple
    expected_models: tuple = EXPECTED_MODELS
    seeds: tuple = SEEDS
    dataset: str | None = None
    split: str | None = None


@dataclass(frozen=True)
class Cell:
    n: int
    expected: int
    mean: float = math.nan
    std: float = math.nan


@dataclass
class Table:
    spec: TableSpec
    rows: dict = field(default_factory=dict)
    gaps: list = field(default_factory=list)


def _common() -> tuple:
    return Column(ENERGY, "energy MAE", "meV/atom"), Column(FORCE, "force MAE", "meV/Å")


def _sweep() -> tuple:
    return tuple(Column(f"{FORCE}_cutoff_{c:g}", f"force MAE, cutoff {c:g} Å", "meV/Å") for c in CUTOFFS)


def _spec(eid: str, title: str, extra: tuple = ()) -> TableSpec:
    return TableSpec(eid, title, _common() + extra)


E2_SPECS = {
    "E2a": _spec("E2a", "E2a dimer binding curves", (Column("binding_tail_mae_meV", "binding-curve tail error (12-15 Å)", "meV"),)),
    "E2b": _spec("E2b", "E2b SN2 reactions (full dataset)", (
        Column(f"{FORCE}_six_atom", "force MAE, six-atom frames", "meV/Å"), Column(f"{FORCE}_fragment", "force MAE, fragments", "meV/Å"),
        Column(f"{ENERGY}_six_atom", "energy MAE, six-atom frames", "meV/atom"), Column(f"{ENERGY}_fragment", "energy MAE, fragments", "meV/atom"))),
    "E2c": _spec("E2c", "E2c random charges", _sweep()),
    "E2d": _spec("E2d", "E2d liquid NaCl", _sweep()),
    "E2e": _spec("E2e", "E2e Ko et al. charged systems"),
    "E2f": _spec("E2f", "E2f bulk water", (Column("learning_curve_slope", "learning-curve slope (log-log)", "", 3),) + _sweep()),
    "E2g": _spec("E2g", "E2g SPICE polar dipeptides (test pair)"),
}


def learning_curve_slope(curve: dict) -> float:
    """Least-squares slope of log10(error) against log10(n_train)."""
    xs, ys = [math.log10(x) for x in curve["x"]], [math.log10(y) for y in curve["y"]]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def metric_value(rec: Record, key: str) -> float | None:
    if key in rec.metrics:
        return rec.metrics[key]
    if key == "learning_curve_slope" and "learning_curve" in rec.curves:
        return learning_curve_slope(rec.curves["learning_curve"])
    return None


def _matches(rec: Record, spec: TableSpec) -> bool:
    return rec.experiment_id == spec.experiment_id and spec.dataset in (None, rec.dataset) and spec.split in (None, rec.split)


def _cell(values: list, expected: int) -> Cell:
    if not values:
        return Cell(0, expected)
    return Cell(len(values), expected, statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else math.nan)


def _aggregated_cell(recs: list, key: str, expected: int) -> Cell | None:
    """Seedless records (learning-curve fits, cutoff sweeps) already pooled their seeds: use the per-seed samples when kept, else the pooled value with its seed count."""
    for r in reversed(recs):
        if key in r.samples:
            return _cell(r.samples[key], expected)
        v = metric_value(r, key)
        if v is not None:
            return Cell(r.n_seeds, expected, v)
    return None


def build_table(records: list, spec: TableSpec) -> Table:
    mine = [r for r in records if _matches(r, spec)]
    models = list(spec.expected_models) + sorted({r.model for r in mine} - set(spec.expected_models))
    table, expected = Table(spec), len(spec.seeds)
    for model in models:
        by_seed, pooled = {}, [r for r in mine if r.model == model and r.seed is None]
        for r in (r for r in mine if r.model == model and r.seed is not None):
            if r.seed in by_seed:
                table.gaps.append(f"{model}: duplicate seed {r.seed}, last file used ({r.path})")
            by_seed[r.seed] = r
        if not by_seed and not pooled:
            table.gaps.append(f"{model}: MISSING model (no runs)")
        elif by_seed:
            absent = [s for s in spec.seeds if s not in by_seed]
            if absent:
                table.gaps.append(f"{model}: MISSING seeds {absent}")
        cells = []
        for col in spec.columns:
            vals = {s: metric_value(r, col.key) for s, r in by_seed.items()}
            cell = _cell([v for v in vals.values() if v is not None], expected)
            lacking = sorted(s for s, v in vals.items() if v is None)
            from_pool = not cell.n and bool(pooled)
            if from_pool:
                cell = _aggregated_cell(pooled, col.key, expected) or cell
            if by_seed and lacking and not (from_pool and cell.n):
                table.gaps.append(f"{model}: metric {col.key} MISSING for seeds {lacking}")
            elif not by_seed and pooled and not cell.n:
                table.gaps.append(f"{model}: metric {col.key} MISSING (pooled record only)")
            cells.append(cell)
        table.rows[model] = cells
    return table


def format_cell(cell: Cell, digits: int = 2) -> str:
    if cell.n == 0:
        return MISSING
    count = f"n={cell.n}" if cell.n == cell.expected else f"n={cell.n}/{cell.expected}"
    value = f"{cell.mean:.{digits}f}" if math.isnan(cell.std) else f"{cell.mean:.{digits}f} ± {cell.std:.{digits}f}"
    return f"{value} ({count})"


def _header(col: Column) -> str:
    return f"{col.label} ({col.unit})" if col.unit else col.label


def to_markdown(table: Table) -> str:
    head = ["model"] + [_header(c) for c in table.spec.columns]
    lines = [f"### {table.spec.title}", "", "Mean ± sample std over seeds; n = seeds with a value (n=k/N when fewer than the N expected).", "",
             "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for model, cells in table.rows.items():
        lines.append("| " + " | ".join([MODEL_LABEL.get(model, model)] + [format_cell(c, col.digits) for c, col in zip(cells, table.spec.columns)]) + " |")
    if table.gaps:
        lines += ["", "Gaps:"] + [f"- {g}" for g in table.gaps]
    return "\n".join(lines) + "\n"


def _tex(text: str) -> str:
    return (text.replace("_", r"\_").replace("±", r"$\pm$").replace("Å", r"\AA{}").replace(MISSING, rf"\textbf{{{MISSING}}}"))


def to_latex(table: Table) -> str:
    spec = table.spec
    lines = [r"\begin{tabular}{l" + "r" * len(spec.columns) + "}", r"\toprule",
             " & ".join(["Model"] + [_tex(_header(c)) for c in spec.columns]) + r" \\", r"\midrule"]
    for model, cells in table.rows.items():
        lines.append(" & ".join([_tex(MODEL_LABEL.get(model, model))] + [_tex(format_cell(c, col.digits)) for c, col in zip(cells, spec.columns)]) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def write_tables(tables: list, out_dir: str, stem: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.md").write_text("\n".join(to_markdown(t) for t in tables))
    (out / f"{stem}.tex").write_text("\n".join(f"% {t.spec.title}\n" + to_latex(t) for t in tables))
    return {"markdown": str(out / f"{stem}.md"), "latex": str(out / f"{stem}.tex"), "gaps": sum(len(t.gaps) for t in tables)}


def write_e2_reports(records: list, out_dir: str, specs: dict | None = None) -> dict:
    tables = [build_table(records, spec) for spec in (specs or E2_SPECS).values()]
    return write_tables(tables, out_dir, "e2_tables")
