from __future__ import annotations

import pytest
import torch

from baselines import contract
from baselines.contract import conformance
from baselines.contract.eqfsa_stub import MISSING
from baselines.contract.toy import ToyPairModel


def _registered():
    out = []
    for name in contract.names():
        try:
            out.append((name, contract.build(name)))
        except contract.ModelNotWired:
            continue
    return out


def test_registry_has_toy_and_eqfsa():
    assert {"toy_pair", "eqfsa"} <= set(contract.names())


def test_every_registered_wired_model_conforms():
    models = _registered()
    assert models
    for name, model in models:
        results = conformance.assert_conforms(model)
        print(name, {r.name: f"{r.error:.1e}" for r in results})


def test_toy_conforms_in_float32():
    conformance.assert_conforms(ToyPairModel().float(), torch.float32)


def test_wrong_sign_force_fails_the_force_check():
    with pytest.raises(AssertionError, match="force_is_minus_energy_gradient"):
        conformance.assert_conforms(ToyPairModel(force_sign=1.0))


def test_non_invariant_model_fails_symmetry_checks():
    class Biased(ToyPairModel):
        def energy(self, batch):
            return super().energy(batch) + 0.01 * batch.positions[:, 0].sum()

    with pytest.raises(AssertionError, match="translation_energy"):
        conformance.assert_conforms(Biased())


def test_eqfsa_stub_raises_clear_error():
    with pytest.raises(contract.ModelNotWired, match="Eq-FSA is not wired") as exc:
        contract.build("eqfsa")
    assert str(exc.value) == MISSING


def test_duplicate_registration_and_unknown_name_are_rejected():
    with pytest.raises(ValueError, match="already registered"):
        contract.register("toy_pair")(lambda: None)
    with pytest.raises(KeyError, match="unknown model"):
        contract.build("nope")


def test_batch_validate_rejects_bad_shapes():
    b = conformance.make_test_batch()
    with pytest.raises(ValueError, match="Batch.charge"):
        b.replace(charge=b.charge[:-1]).validate()
