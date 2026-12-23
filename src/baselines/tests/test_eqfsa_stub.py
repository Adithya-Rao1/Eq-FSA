"""The Eq-FSA placeholder raises ModelNotWired on every path the benchmark uses and never returns numbers."""
from __future__ import annotations

import ast
import inspect

import pytest
import torch

from baselines import contract
from baselines.contract import conformance, eqfsa_stub
from baselines.contract.registry import _FACTORIES


def test_stub_is_registered_under_eqfsa():
    assert "eqfsa" in contract.names()
    assert _FACTORIES["eqfsa"] is eqfsa_stub.build_eqfsa


@pytest.mark.parametrize("kwargs", [{}, {"dtype": torch.float32}, {"hidden_dim": 64, "checkpoint": "x.pt"}, {"device": "cuda"}])
def test_build_raises_for_any_arguments(kwargs):
    with pytest.raises(contract.ModelNotWired) as exc:
        contract.build("eqfsa", **kwargs)
    assert str(exc.value) == eqfsa_stub.MISSING


def test_not_wired_is_loud_not_an_ordinary_error():
    # NotImplementedError, so a bare `except ValueError`/`KeyError` in benchmark code cannot swallow it
    assert issubclass(contract.ModelNotWired, NotImplementedError)
    assert not issubclass(contract.ModelNotWired, (KeyError, ValueError, ImportError, AttributeError))


def test_conformance_entry_point_cannot_run_on_the_stub():
    with pytest.raises(contract.ModelNotWired, match="Eq-FSA is not wired"):
        conformance.assert_conforms(contract.build("eqfsa"))
    with pytest.raises(contract.ModelNotWired, match="Eq-FSA is not wired"):
        conformance.run_checks(contract.build("eqfsa"))


def test_registry_sweep_reports_the_stub_as_not_wired_and_never_as_passing():
    wired, not_wired = [], []
    for name in contract.names():
        try:
            model = contract.build(name)
        except contract.ModelNotWired:
            not_wired.append(name)
            continue
        conformance.assert_conforms(model)
        wired.append(name)
    assert "eqfsa" in not_wired and "eqfsa" not in wired
    assert "toy_pair" in wired


def test_stub_source_has_no_return_path():
    tree = ast.parse(inspect.getsource(eqfsa_stub))
    (factory,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_eqfsa"]
    body = [n for n in factory.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    assert len(body) == 1 and isinstance(body[0], ast.Raise)
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Return)]


def test_error_message_names_the_missing_pieces():
    for piece in ("Batch", "atomic_numbers", "graph_index", "cell", "pbc", "charge", "EnergyModel", "ModelOutput"):
        assert piece in eqfsa_stub.MISSING
