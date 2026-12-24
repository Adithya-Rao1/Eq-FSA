# Evaluator support, container definitions and license entries of the standalone baselines; no image is built and nothing is trained.
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest
import yaml

from baselines.slurm import launch, standalone

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("hdnnp4g", "lode", "lorem")
PIN = re.compile(r"([A-Za-z0-9_.-]+)(?:\[\w+\])?==([\w.+]+)")


def test_run_eval_knows_the_standalone_models_and_loads_their_calculators_lazily(monkeypatch):
    pytest.importorskip("ase")
    from baselines.evaluation import run_eval

    assert set(MODELS) <= set(run_eval.MODELS) and run_eval.STANDALONE_MODELS == MODELS
    for model in MODELS:
        calls = []
        fake = types.ModuleType(f"baselines.trainers.{model}_wrapper")
        fake.load_calculator = lambda run_dir, device="cpu", model=model: calls.append((model, run_dir, device)) or f"calc-{model}"
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
        assert run_eval.build_calculator(model, {"species": ["H"]}, "/run", "cpu") == f"calc-{model}" and calls == [(model, "/run", "cpu")]
    assert run_eval.build_parser().parse_args(["--model", "lorem", "--data-dir", "d", "--run-dir", "r", "--out", "o"]).model == "lorem"


def test_run_eval_does_not_import_a_wrapper_for_other_models_or_at_import_time():
    import subprocess

    code = ("import sys; import baselines.evaluation.run_eval as r; "
            "bad = [m for m in ('hdnnp4g_wrapper', 'lode_wrapper', 'lorem_wrapper', 'metatrain', 'featomic', 'torch_pme') if any(k.endswith(m) for k in sys.modules)]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr[-500:]


def test_versions_records_the_optional_packages_that_are_installed(monkeypatch):
    pytest.importorskip("ase")
    from importlib import metadata

    from baselines.evaluation import run_eval

    installed = {"torch-pme": "0.6.0", "metatrain": "2026.5", "ase": "3.30.0"}

    def fake_version(name):
        if name in installed:
            return installed[name]
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", fake_version)
    assert run_eval._versions() == installed
    assert {"metatrain", "metatomic-torch", "metatensor-torch", "torch-pme", "featomic"} <= set(run_eval.VERSIONED_PACKAGES)


def test_every_image_has_a_definition_a_build_entry_and_a_smoke_import():
    script = (ROOT / "containers" / "build_and_verify.sh").read_text()
    images = re.search(r"^IMAGES=\((.*)\)$", script, re.M).group(1).split()
    assert images == ["mlip-legacy", "mlip-mpnn", "mlip-transformer", "mlip-classical", "mlip-lode", "mlip-lorem"]
    smoke = set(re.findall(r"^  \[(mlip-[\w-]+)\]=", script, re.M))
    assert set(images) <= smoke
    for name in images:
        assert (ROOT / "containers" / f"{name}.def").is_file()
    assert set(standalone.NEW_IMAGES) <= set(images) and {s.image for s in launch.all_specs().values()} - {"mlip-classical"} <= set(images)


@pytest.mark.parametrize("image, doc", (("mlip-lode", "lode.md"), ("mlip-lorem", "lorem.md")))
def test_definition_pins_carry_every_version_recorded_in_the_doc(image, doc):
    definition = (ROOT / "containers" / f"{image}.def").read_text()
    pins = {(n.lower().replace("_", "-"), v) for n, v in PIN.findall(definition)}
    text = (ROOT / "docs" / doc).read_text()
    line = next(l for l in text.splitlines() if "torch==" in l)  # the environment sentence
    recorded = {(n.lower().replace("_", "-"), v) for n, v in PIN.findall(line)}
    assert recorded and recorded <= pins, sorted(recorded - pins)


def test_new_definitions_follow_the_other_images():
    for name in standalone.NEW_IMAGES:
        text = (ROOT / "containers" / f"{name}.def").read_text()
        assert text.count("Bootstrap: docker") == 1 and "%post" in text and "%environment" in text and f"Family {name}" in text
        assert 'echo "UNVERIFIED-BUILD" > /opt/image_digest.txt' in text and "PYTHONPATH=/work/src" in text
        assert not re.search(r"pip install[^\n]*\b(sudo|apt)\b", text)
    lode, lorem = ((ROOT / "containers" / f"{n}.def").read_text() for n in standalone.NEW_IMAGES)
    assert "torch==2.5.0+cu124" in lode and "download.pytorch.org/whl/cu124" in lode and "From: python:3.10" in lode
    assert "torch==2.14.1" in lorem and "From: python:3.12" in lorem and 'metatrain[lorem]==2026.5' in lorem


def test_smoke_imports_exist_for_every_image_and_name_the_wrapper():
    for image, module in (("mlip-lode", "lode_wrapper"), ("mlip-lorem", "lorem_wrapper")):
        assert f"baselines.trainers.{module}" in launch.smoke_commands(image)[0]


LICENSE_ENTRIES = {
    "metatrain": "BSD-3-Clause", "torch-pme": "BSD-3-Clause", "featomic": "BSD-3-Clause", "metatomic-torch": "BSD-3-Clause",
    "metatensor-torch": "BSD-3-Clause", "LOREM paper": "CC-BY-4.0", "LOREM JAX code": "CC-BY-4.0", "n2p2": "GPL-3.0-or-later",
    "Ko et al. 2021 paper (4G-HDNNP)": "CC-BY-4.0", "RuNNer (4G-HDNNP)": "GPL-3.0",
}


def test_license_entries_of_the_standalone_baselines():
    data = yaml.safe_load((ROOT / "repro" / "references.yaml").read_text())["licenses"]
    for name, license_ in LICENSE_ENTRIES.items():
        assert data[name]["license"] == license_ and data[name]["verified"] is True, name
    assert data["RuNNer (4G-HDNNP)"]["source_url"] == "https://gitlab.com/runner-suite/runner2"
    assert data["LOREM JAX code"]["source_url"] == "https://doi.org/10.5281/zenodo.17789350" and data["LOREM paper"]["source_url"].endswith("2507.19382")
    assert {data[n]["source_url"].rsplit("/", 1)[1] for n in data if n.startswith("LODE paper")} == {"1909.04512", "2308.13208"}
    assert "MACE-OFF23 weights" in data and "Ewald message passing code" in data  # existing entries are not duplicated
    assert sum("metatrain" == n for n in data) == 1
