# Shared solvation head core: invariance, overfit on 8 molecules, kill-and-resume restores step and optimizer, pooling and metrics by hand.
from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest
import torch
from torch import nn

from baselines.trainers.solvation_head import (
    CKPT_NAME, AtomBatch, Example, HeadConfig, SolvationHead, TrainConfig, Trainer, collate_atoms, pool_atoms, radius_edges, regression_metrics, scalar_loss,
)

FIXTURE_SEED = 7
N_MOL = 8
FEATS = 16
RANDOM_Z = (1, 6, 7, 8)


class DistanceExtractor(nn.Module):
    out_dim = FEATS

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, FEATS)
        self.mix = nn.Linear(FEATS, FEATS)

    def forward(self, atoms: AtomBatch) -> torch.Tensor:
        edges = radius_edges(atoms.pos, atoms.batch, 4.0)
        d = (atoms.pos[edges[0]] - atoms.pos[edges[1]]).norm(dim=-1, keepdim=True)
        msg = self.embed(atoms.z[edges[0]]) * torch.exp(-d)
        h = self.embed(atoms.z).index_add(0, edges[1], msg)
        return torch.tanh(self.mix(h))


def molecule(gen: torch.Generator, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor(RANDOM_Z)[torch.randint(len(RANDOM_Z), (n,), generator=gen)], 2.0 * torch.randn(n, 3, generator=gen)


def fixture() -> list[Example]:
    gen = torch.Generator().manual_seed(FIXTURE_SEED)
    out = []
    for i in range(N_MOL):
        (a, pa), (b, pb) = molecule(gen, 5 + i % 3), molecule(gen, 3)
        out.append(Example(a, pa, b, pb, float(torch.randn((), generator=gen)) * 3.0 - 4.0))
    return out


def make_head() -> SolvationHead:
    torch.manual_seed(0)
    head = SolvationHead(DistanceExtractor(), HeadConfig(hidden_dim=32))
    head.set_target_stats(torch.tensor([e.target for e in fixture()]))
    return head


def rotation(gen: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.linalg.det(q) > 0 else q * torch.tensor([-1.0, 1.0, 1.0])


def test_output_invariant_to_rotation_translation_permutation():
    head, ex = make_head().eval(), fixture()
    zs, ps = [e.solute_z for e in ex], [e.solute_pos for e in ex]
    sv = collate_atoms([e.solvent_z for e in ex], [e.solvent_pos for e in ex])
    gen = torch.Generator().manual_seed(1)
    base = head(collate_atoms(zs, ps), sv)
    moved = [p @ rotation(gen).T + torch.randn(3, generator=gen) * 5 for p in ps]
    perms = [torch.randperm(len(z), generator=gen) for z in zs]
    shuffled = collate_atoms([z[q] for z, q in zip(zs, perms)], [p[q] for p, q in zip(moved, perms)])
    torch.testing.assert_close(head(shuffled, sv), base, atol=1e-5, rtol=1e-5)


def test_overfit_eight_molecules_drives_loss_down():
    ex = fixture()
    cfg = TrainConfig(lr=3e-3, batch_size=8, max_steps=300, ckpt_every=1000, log_every=1000)
    losses = Trainer(make_head(), cfg, "unused", ex).fit()
    print(f"loss first {losses[0]:.4f} last {losses[-1]:.5f}")
    assert losses[-1] < 0.02 * losses[0]


WORKER = """
import os, signal, sys
sys.path.insert(0, {src!r})
sys.path.insert(0, {tests!r})
import test_solvation_head as t
from baselines.trainers.solvation_head import Trainer, TrainConfig
cfg = TrainConfig(lr=3e-3, batch_size=3, max_steps={steps}, ckpt_every={every}, log_every=1000)
tr = Trainer(t.make_head(), cfg, {run!r}, t.fixture())
tr.resume()
def kill(step, loss):
    if step == {kill_at}:
        os.kill(os.getpid(), signal.SIGKILL)
tr.fit(kill)
"""


def worker_script(run: Path, steps: int, every: int, kill_at: int) -> str:
    return textwrap.dedent(WORKER).format(src=str(_SRC_ROOT), tests=str(Path(__file__).parent), run=str(run), steps=steps, every=every, kill_at=kill_at)


def test_kill_and_resume_restores_step_optimizer_and_trajectory(tmp_path):
    steps, every, kill_at = 40, 10, 27
    proc = subprocess.run([sys.executable, "-c", worker_script(tmp_path / "killed", steps, every, kill_at)], capture_output=True, timeout=300)
    assert proc.returncode == -9, proc.stderr.decode()[-2000:]
    saved = torch.load(tmp_path / "killed" / CKPT_NAME)
    assert saved["step"] == 20
    cfg = TrainConfig(lr=3e-3, batch_size=3, max_steps=steps, ckpt_every=every, log_every=1000)
    resumed = Trainer(make_head(), cfg, str(tmp_path / "killed"), fixture())
    assert resumed.resume() and resumed.step == 20
    state = resumed.opt.state_dict()["state"]
    assert len(state) > 0 and all(v["step"].item() == 20 for v in state.values())
    assert any(v["exp_avg"].abs().sum() > 0 for v in state.values())
    resumed.fit()
    straight = Trainer(make_head(), cfg, str(tmp_path / "straight"), fixture())
    straight.fit()
    for a, b in zip(resumed.head.state_dict().values(), straight.head.state_dict().values()):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_resume_without_checkpoint_returns_false(tmp_path):
    tr = Trainer(make_head(), TrainConfig(), str(tmp_path), fixture())
    assert tr.resume() is False and tr.step == 0


def test_pool_atoms_matches_hand_values():
    feats = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0]])
    batch = torch.tensor([0, 0, 1])
    assert pool_atoms(feats, batch, 2, "sum").tolist() == [[4.0, 6.0], [10.0, 0.0]]
    assert pool_atoms(feats, batch, 2, "mean").tolist() == [[2.0, 3.0], [10.0, 0.0]]
    assert pool_atoms(feats, batch, 2, "mean_sum").tolist() == [[2.0, 3.0, 4.0, 6.0], [10.0, 0.0, 10.0, 0.0]]


def test_radius_edges_stay_inside_graph_and_cutoff():
    pos = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.5, 0, 0], [9.0, 0, 0]])
    batch = torch.tensor([0, 0, 1, 1])
    assert radius_edges(pos, batch, 2.0).tolist() == [[0, 1], [1, 0]]


def test_regression_metrics_by_hand():
    m = regression_metrics(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 4.0, 0.0, 8.0]))
    assert m["mae_kcal_per_mol"] == pytest.approx(2.5) and m["rmse_kcal_per_mol"] == pytest.approx(np.sqrt(7.5))
    assert m["mae_meV"] == pytest.approx(2.5 * 4184.0 / 96485.33212331 * 1000, rel=1e-9)


def test_huber_and_unknown_loss():
    p, y = torch.tensor([0.0, 3.0]), torch.zeros(2)
    assert scalar_loss(p, y, "huber", 1.0).item() == pytest.approx((0.0 + 2.5) / 2)
    with pytest.raises(ValueError):
        scalar_loss(p, y, "l1", 1.0)


def test_frozen_backbone_not_updated():
    head = make_head()
    before = {k: v.clone() for k, v in head.extractor.state_dict().items()}
    Trainer(head, TrainConfig(freeze_backbone=True, max_steps=5, ckpt_every=100, batch_size=4), "unused", fixture()).fit()
    assert all(torch.equal(before[k], v) for k, v in head.extractor.state_dict().items())


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIXTURE_SMILES = ["CCO", "CC(=O)O", "c1ccccc1", "CCN", "CC(C)O", "C1CCCCC1", "CCCCO", "CC#N"]
FIXTURE_SOLVENTS = ["O", "O", "CCO", "O", "CCO", "O", "O", "CCO"]
FIXTURE_TARGETS = [-5.0, -6.7, -0.9, -4.5, -4.7, 1.2, -4.7, -3.9]
FREESOLV_FIXTURE_LINE = "{id}; {smi}; name; {exp}; 0.6; {calc}; 0.2; ref; ref; "


def real_fixture() -> list[Example]:
    from baselines.trainers.solvation_head import build_examples

    return build_examples(FIXTURE_SMILES, FIXTURE_SOLVENTS, FIXTURE_TARGETS)


def invariance_error(head: SolvationHead, examples: list[Example], seed: int = 3) -> float:
    # Largest |output change| under a random rotation + translation + atom permutation of every solute.
    head.to(DEVICE).eval()
    gen = torch.Generator().manual_seed(seed)
    zs, ps = [e.solute_z for e in examples], [e.solute_pos for e in examples]
    sv = collate_atoms([e.solvent_z for e in examples], [e.solvent_pos for e in examples]).to(DEVICE)
    with torch.no_grad():
        base = head(collate_atoms(zs, ps).to(DEVICE), sv)
        perms = [torch.randperm(len(z), generator=gen) for z in zs]
        moved = [(p @ rotation(gen).T + torch.randn(3, generator=gen) * 5)[q] for p, q in zip(ps, perms)]
        return float((head(collate_atoms([z[q] for z, q in zip(zs, perms)], moved).to(DEVICE), sv) - base).abs().max())


def overfit_losses(head: SolvationHead, examples: list[Example], steps: int, lr: float) -> list[float]:
    head.set_target_stats(torch.tensor([e.target for e in examples]))
    cfg = TrainConfig(lr=lr, batch_size=len(examples), max_steps=steps, ckpt_every=10_000, log_every=10_000)
    return Trainer(head, cfg, "unused", examples, DEVICE).fit()


def interrupted_resume_state(make, examples: list[Example], run_dir: str, stop: int = 3) -> tuple[int, int, bool]:
    # Train `stop` steps (checkpoint at the end), then a fresh trainer resumes; returns (resumed step, optimizer entries, exp_avg nonzero).
    cfg = TrainConfig(lr=1e-3, batch_size=4, max_steps=stop, ckpt_every=stop, log_every=10_000)
    Trainer(make(), cfg, run_dir, examples, DEVICE).fit()
    again = Trainer(make(), cfg, run_dir, examples, DEVICE)
    assert again.resume()
    state = again.opt.state_dict()["state"]
    return again.step, len(state), any(v["exp_avg"].abs().sum() > 0 for v in state.values())
