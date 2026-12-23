# The gate runner's own self-check: all gate types give their expected verdicts, and a broken runner is caught.
from __future__ import annotations

from baselines.repro import gate
from baselines.repro.checks import selftest


def test_selftest_passes_and_prints_every_case(capsys):
    assert gate.main(["--selftest"]) == 0
    out = capsys.readouterr().out
    assert "selftest: PASS" in out and "BAD" not in out
    for gate_id in ("G1", "G2", "G3", "G4", "G5", "G6", "G7"):
        assert any(line.startswith("ok") and f" {gate_id} " in line for line in out.splitlines())


def test_selftest_covers_every_verdict_class_for_each_gate_type():
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        seen = {(gate_id, expected.split(":")[0]) for _, gate_id, expected, _ in selftest._cases(root)}
    miss = {"G1": "DEVIATES", "G2": "DEVIATES", "G3": "FAIL", "G4": "DEVIATES", "G5": "DEVIATES", "G6": "FAIL", "G7": "FAIL"}
    assert all((g, v) in seen for g in miss for v in ("PASS", "REFUSED", miss[g]))
    assert {("G3", "DEVIATES"), ("G6", "DEVIATES")} <= seen


def test_selftest_fails_when_a_verdict_is_wrong(monkeypatch, capsys):
    real = gate.run_gate
    monkeypatch.setattr(gate, "run_gate", lambda g, *a, **k: {**real(g, *a, **k), "verdict": "PASS"})
    assert selftest.run_selftest() == 1
    assert "BAD" in capsys.readouterr().out
