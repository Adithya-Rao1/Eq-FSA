"""Binding-curve, learning-curve and cutoff-sweep figures from protocol records, saved as PNG and PDF."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from baselines.report.aggregate import MODEL_LABEL
from baselines.report.e2_tables import EXPECTED_MODELS

REFERENCE_MODEL = "reference"
DPI = 200
STYLE = {"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (4.5, 3.2), "pdf.fonttype": 42}


@dataclass(frozen=True)
class Series:
    x: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    n: int


def curve_series(records: list, experiment_id: str, curve: str, dataset: str | None = None) -> dict:
    """Per model, the mean and sample std over seeds of a curve; runs whose x grid differs from the first run's are dropped.

    A "<curve>_reference" curve, when present, becomes the series of the model "reference".
    """
    grouped: dict = {}
    for r in records:
        if r.experiment_id == experiment_id and (dataset is None or r.dataset == dataset):
            for name, model in ((curve, r.model), (f"{curve}_reference", REFERENCE_MODEL)):
                if name in r.curves:
                    grouped.setdefault(model, []).append((r.curves[name], r.n_seeds))
    out = {}
    for model, runs in grouped.items():
        first = runs[0][0]
        kept = [(c["y"], n) for c, n in runs if list(c["x"]) == list(first["x"])]
        arr = np.asarray([y for y, _ in kept], dtype=float)
        std = arr.std(axis=0, ddof=1) if len(kept) > 1 else np.zeros(arr.shape[1])
        out[model] = Series(np.asarray(first["x"], dtype=float), arr.mean(axis=0), std, sum(n for _, n in kept))
    return out


def plot_curves(series: dict, out_stem: str, xlabel: str, ylabel: str, title: str, expected_models: tuple = EXPECTED_MODELS,
                loglog: bool = False, logy: bool = False) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        colors = plt.get_cmap("tab10")
        for i, (model, s) in enumerate(sorted((m, s) for m, s in series.items() if m != REFERENCE_MODEL)):
            ax.plot(s.x, s.mean, marker="o", ms=3, color=colors(i % 10), label=f"{MODEL_LABEL.get(model, model)} (n={s.n})")
            ax.fill_between(s.x, s.mean - s.std, s.mean + s.std, color=colors(i % 10), alpha=0.2, lw=0)
        if REFERENCE_MODEL in series:
            ref = series[REFERENCE_MODEL]
            ax.plot(ref.x, ref.mean, color="black", ls="--", label="reference")
        absent = [MODEL_LABEL.get(m, m) for m in expected_models if m not in series]
        if absent:
            ax.plot([], [], " ", label="MISSING: " + ", ".join(absent))
        if loglog:
            ax.set_xscale("log"), ax.set_yscale("log")
        elif logy:
            ax.set_yscale("log")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        paths = []
        for ext in ("png", "pdf"):
            path = Path(f"{out_stem}.{ext}")
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=DPI)
            paths.append(str(path))
        plt.close(fig)
    return paths


def binding_curve_figure(records: list, experiment_id: str, out_stem: str, dataset: str | None = None) -> list:
    return plot_curves(curve_series(records, experiment_id, "binding_curve", dataset), out_stem, "distance (Å)", "binding energy (eV)",
                       f"{experiment_id} binding curve")


def learning_curve_figure(records: list, experiment_id: str, out_stem: str, dataset: str | None = None) -> list:
    return plot_curves(curve_series(records, experiment_id, "learning_curve", dataset), out_stem, "training structures", "force MAE (meV/Å)",
                       f"{experiment_id} learning curve", loglog=True)


def cutoff_sweep_figure(records: list, experiment_id: str, out_stem: str, dataset: str | None = None) -> list:
    return plot_curves(curve_series(records, experiment_id, "cutoff_sweep", dataset), out_stem, "cutoff (Å)", "force MAE (meV/Å)",
                       f"{experiment_id} cutoff sweep", logy=True)
