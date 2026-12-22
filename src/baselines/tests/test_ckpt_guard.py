from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.trainers import ckpt_guard

torch = pytest.importorskip("torch")


def _save(path: Path) -> None:
    torch.save({"w": torch.arange(1000.0)}, path)


def test_complete_checkpoints_are_kept_and_truncated_or_empty_ones_set_aside(tmp_path):
    good, cut, empty, junk = (tmp_path / n for n in ("good.pt", "cut.pt", "empty.pt", "junk.pt"))
    _save(good)
    _save(cut)
    cut.write_bytes(cut.read_bytes()[: cut.stat().st_size // 2])
    empty.write_bytes(b"")
    junk.write_bytes(b"not a checkpoint")
    moved = ckpt_guard.drop_unreadable(str(tmp_path / "*.pt"), log=lambda m: None)
    assert sorted(Path(p).name for p in moved) == ["cut.pt", "empty.pt", "junk.pt"]
    assert good.exists() and torch.load(good, weights_only=True)["w"].numel() == 1000
    assert all((tmp_path / f"{n}.pt.corrupt").exists() and not (tmp_path / f"{n}.pt").exists() for n in ("cut", "empty", "junk"))
    assert ckpt_guard.drop_unreadable(str(tmp_path / "*.pt"), log=lambda m: None) == []
