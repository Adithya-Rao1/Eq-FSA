# config/caps.yaml equals the constants that used to be hard-coded in slurm/campaign.py, with and without PyYAML.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.config import caps as caps_module
from baselines.slurm import campaign

OLD_CAPS = {"ani1x": (100_000, 10_000, 10_000), "md22": (None, 5_000, 20_000), "spice": (200_000, 5_000, 20_000)}


def test_yaml_equals_the_old_constants():
    assert caps_module.load_caps() == OLD_CAPS


def test_campaign_reads_the_yaml_and_keeps_the_ani1x_alias():
    assert campaign.CAPS == OLD_CAPS and campaign.ANI1X_CAPS == (100_000, 10_000, 10_000)


def test_line_parser_used_without_pyyaml_agrees_with_the_constants():
    raw = caps_module._parse_lines(Path(caps_module.CAPS_PATH).read_text())
    assert {k: caps_module._as_caps(k, v) for k, v in raw.items()} == OLD_CAPS


def test_loader_works_when_yaml_cannot_be_imported(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert caps_module.load_caps() == OLD_CAPS


def test_wrong_length_is_rejected(tmp_path):
    path = tmp_path / "caps.yaml"
    path.write_text("caps:\n  spice: [1, 2]\n")
    with pytest.raises(ValueError):
        caps_module.load_caps(str(path))


def test_cap_names_and_cli_override_still_work():
    assert campaign.cap_suffix("md22", campaign.CAPS["md22"]) == "_v5000_t20000"
    assert campaign.parse_caps(["spice=none,none,none"])["spice"] == campaign.NO_CAPS
