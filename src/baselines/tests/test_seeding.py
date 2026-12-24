# Tests for src/baselines/provenance/seeding.py

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest
import torch

from baselines.provenance.seeding import (
    capture_rng_state,
    restore_rng_state,
    set_seed,
)

N_DRAWS = 5


def _draws() -> tuple[list[float], list[float], list[float]]:
    return (
        torch.rand(N_DRAWS).tolist(),
        np.random.rand(N_DRAWS).tolist(),
        [random.random() for _ in range(N_DRAWS)],
    )


def _snapshot_torch_flags() -> tuple[bool, bool, bool, bool]:
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )


def _restore_torch_flags(snapshot: tuple[bool, bool, bool, bool]) -> None:
    torch.use_deterministic_algorithms(snapshot[0], warn_only=snapshot[1])
    torch.backends.cudnn.deterministic = snapshot[2]
    torch.backends.cudnn.benchmark = snapshot[3]


def test_set_seed_makes_two_runs_bit_identical():
    set_seed(123, deterministic=False)
    run_a = _draws()
    set_seed(123, deterministic=False)
    run_b = _draws()
    assert run_a == run_b


def test_set_seed_different_seeds_differ_in_every_stream():
    set_seed(0, deterministic=False)
    run_a = _draws()
    set_seed(1, deterministic=False)
    run_b = _draws()
    for stream_a, stream_b in zip(run_a, run_b):
        assert stream_a != stream_b


def test_set_seed_streams_match_direct_library_seeding():
    set_seed(77, deterministic=False)
    torch_draw, numpy_draw, python_draw = _draws()
    torch.manual_seed(77)
    assert torch_draw == torch.rand(N_DRAWS).tolist()
    np.random.seed(77)
    assert numpy_draw == np.random.rand(N_DRAWS).tolist()
    random.seed(77)
    assert python_draw == [random.random() for _ in range(N_DRAWS)]


def test_set_seed_deterministic_true_sets_flags_and_cublas_default(monkeypatch):
    # setenv-then-delenv so monkeypatch records the pre-test state and undoes whatever set_seed writes.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "placeholder")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    snapshot = _snapshot_torch_flags()
    try:
        set_seed(0, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    finally:
        _restore_torch_flags(snapshot)


def test_set_seed_does_not_override_existing_cublas_config(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    snapshot = _snapshot_torch_flags()
    try:
        set_seed(0, deterministic=True)
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    finally:
        _restore_torch_flags(snapshot)


def test_set_seed_deterministic_false_leaves_flags_and_env_untouched(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "placeholder")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    before = _snapshot_torch_flags()
    set_seed(0, deterministic=False)
    assert _snapshot_torch_flags() == before
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_capture_restore_round_trip_reproduces_next_draws():
    set_seed(5, deterministic=False)
    _draws()  # advance every stream so the captured state is not just the freshly seeded one
    state = capture_rng_state()
    expected = _draws()
    _draws()  # scramble further
    restore_rng_state(state)
    assert _draws() == expected


def test_restore_rng_state_can_be_applied_repeatedly_from_one_capture():
    set_seed(5, deterministic=False)
    state = capture_rng_state()
    restore_rng_state(state)
    first = _draws()
    restore_rng_state(state)
    second = _draws()
    assert first == second


def test_capture_rng_state_is_a_snapshot_not_a_view():
    set_seed(9, deterministic=False)
    state = capture_rng_state()
    _draws()
    restore_rng_state(state)
    after_restore = _draws()
    set_seed(9, deterministic=False)
    assert after_restore == _draws()


def test_capture_rng_state_keys_cpu_streams_always_present():
    state = capture_rng_state()
    assert {"torch", "numpy", "python"} <= set(state)
    assert ("cuda" in state) == torch.cuda.is_available()


def test_restore_rng_state_without_cuda_key_is_accepted():
    set_seed(2, deterministic=False)
    state = capture_rng_state()
    state.pop("cuda", None)
    expected = _draws()
    restore_rng_state(state)
    assert _draws() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RNG round-trip needs a GPU")
def test_capture_restore_round_trip_cuda():
    set_seed(5, deterministic=False)
    state = capture_rng_state()
    expected = torch.rand(N_DRAWS, device="cuda").cpu().tolist()
    torch.rand(N_DRAWS, device="cuda")
    restore_rng_state(state)
    assert torch.rand(N_DRAWS, device="cuda").cpu().tolist() == expected
