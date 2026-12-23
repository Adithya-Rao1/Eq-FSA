# MACE solvation head: invariance, overfit on 8 molecules, resume state, FreeSolv split and GAFF-column reuse through the CLI.
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

pytest.importorskip("mace")
pytest.importorskip("rdkit")

import torch

from baselines.datasets.freesolv_splits import load_freesolv_split
from baselines.evaluation.gaff_column import gaff_column_metrics
from baselines.tests.test_freesolv_splits import SMILES
from baselines.tests.test_solvation_head import (
    DEVICE, FREESOLV_FIXTURE_LINE, interrupted_resume_state, invariance_error, overfit_losses, real_fixture,
)
from baselines.trainers import solvation_mace
from baselines.trainers.solvation_head import HeadConfig, SolvationHead

PRETRAINED = os.environ.get("MACE_OFF_SMALL", "/home/ubuntu/eqfsa/pretrained/MACE-OFF23_small.model")
INVARIANCE_TOL = 1e-4


def make_head(source: str = solvation_mace.FRESH) -> SolvationHead:
    torch.manual_seed(0)
    return SolvationHead(solvation_mace.MaceExtractor(*solvation_mace.load_mace(source)), HeadConfig(hidden_dim=32))


def test_fresh_backbone_invariant_and_overfits():
    ex, head = real_fixture(), make_head()
    err = invariance_error(head, ex)
    print(f"fresh MACE invariance max abs diff {err:.2e}")
    assert err < INVARIANCE_TOL
    losses = overfit_losses(head, ex, steps=150, lr=3e-3)
    print(f"fresh MACE overfit loss {losses[0]:.4f} -> {losses[-1]:.5f}")
    assert losses[-1] < 0.1 * losses[0]


def test_resume_restores_step_and_optimizer(tmp_path):
    step, n_state, nonzero = interrupted_resume_state(make_head, real_fixture(), str(tmp_path), stop=3)
    print(f"resumed step {step}, optimizer entries {n_state}")
    assert step == 3 and n_state > 0 and nonzero


@pytest.mark.skipif(not os.path.exists(PRETRAINED), reason="MACE-OFF23 small weights not on this machine")
def test_pretrained_mace_off_invariant_and_overfits():
    ex, head = real_fixture(), make_head(PRETRAINED)
    err = invariance_error(head, ex)
    print(f"MACE-OFF23 small invariance max abs diff {err:.2e}, feature dim {head.extractor.out_dim}")
    assert err < INVARIANCE_TOL
    losses = overfit_losses(head, ex, steps=100, lr=3e-3)
    print(f"MACE-OFF23 small overfit loss {losses[0]:.4f} -> {losses[-1]:.5f}")
    assert losses[-1] < 0.1 * losses[0]


def test_cli_reuses_split_and_gaff_column(tmp_path):
    lines = ["# header"] + [FREESOLV_FIXTURE_LINE.format(id=f"m{i}", smi=s, exp=-1.0 - 0.1 * i, calc=-2.0 - 0.05 * i) for i, s in enumerate(SMILES[:30])]
    db = tmp_path / "database.txt"
    db.write_text("\n".join(lines) + "\n")
    argv = ["--dataset", "freesolv", "--split-kind", "random", "--seed", "1", "--freesolv-path", str(db), "--run-dir", str(tmp_path / "run"),
            "--device", DEVICE, "--max-steps", "3", "--ckpt-every", "3", "--batch-size", "8", "--mace-model", solvation_mace.FRESH]
    assert solvation_mace.main(argv) == 0
    out = json.loads((tmp_path / "run" / "metrics.json").read_text())
    records, split = load_freesolv_split("random", 1, str(db))
    assert out["gaff_column_test"] == gaff_column_metrics(records, list(split.test))
    assert out["test"]["n_structures"] == len(split.test) and out["steps"] == 3
    assert "fresh" in out["backbone"]
