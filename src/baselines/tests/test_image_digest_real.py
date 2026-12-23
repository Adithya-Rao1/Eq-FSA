"""The digest sidecar is bound to the path env_manifest reads; EQFSA_REAL_SIF runs the same bind through a real apptainer."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_SRC = Path(__file__).resolve().parents[2]
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

import pytest

from baselines.provenance import env_manifest
from baselines.slurm import run_local

TEMPLATE = Path(run_local.__file__).parent / "templates" / "job.sbatch.tmpl"
CONTAINERS = Path(run_local.__file__).resolve().parents[1] / "containers"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_every_bind_site_targets_the_path_env_manifest_reads():
    target = f":{env_manifest._CONTAINER_DIGEST_FILE}:ro"
    assert target in "\n".join(run_local.DIGEST_BIND_LINES)
    assert target in TEMPLATE.read_text()


def test_every_def_file_bakes_the_placeholder_at_the_same_path():
    for path in sorted(CONTAINERS.glob("mlip-*.def")):
        assert f'echo "UNVERIFIED-BUILD" > {env_manifest._CONTAINER_DIGEST_FILE}' in path.read_text(), path.name


def test_build_script_writes_a_bare_hex_sidecar():
    text = (CONTAINERS / "build_and_verify.sh").read_text()
    assert "sha256sum \"$sif_path\" | awk '{print $1}' > \"$digest_path\"" in text


def test_missing_sidecar_binds_an_empty_file_not_the_placeholder(tmp_path):
    script = "\n".join(['IMAGE=' + str(tmp_path / "x.sif"), f"WORKDIR={tmp_path}", "BINDS=()", *run_local.DIGEST_BIND_LINES, 'echo "${BINDS[@]}"'])
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout
    assert ".no_image_digest:/opt/image_digest.txt:ro" in out


@pytest.mark.skipif(not os.environ.get("EQFSA_REAL_SIF") or not shutil.which(os.environ.get("EQFSA_APPTAINER", "apptainer")),
                    reason="set EQFSA_REAL_SIF (a built .sif with its .sha256 sidecar) and have apptainer on PATH")
def test_real_container_reports_the_sidecar_digest(tmp_path):
    sif = os.environ["EQFSA_REAL_SIF"]
    apptainer = shutil.which(os.environ.get("EQFSA_APPTAINER", "apptainer"))
    sidecar = Path(sif + ".sha256")
    assert HEX64.match(sidecar.read_text().strip())
    script = "\n".join([f"IMAGE={sif}", f"WORKDIR={tmp_path}", "BINDS=()", *run_local.DIGEST_BIND_LINES,
                        f'{apptainer} exec "${{BINDS[@]}}" "$IMAGE" '
                        "python -I -c \"print(open('/opt/image_digest.txt').read().strip())\""])
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.strip()
    assert out == sidecar.read_text().strip() != "UNVERIFIED-BUILD"
