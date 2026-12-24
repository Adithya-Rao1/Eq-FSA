"""Shared expected keys and subprocess fake of the env manifest tests."""
from __future__ import annotations

EXPECTED_KEYS = {
    "hostname", "python_version", "platform", "cpu_count", "torch_version", "torch_cuda_version",
    "cudnn_version", "cuda_available", "gpus", "nvidia_driver_version", "git", "container_image_digest",
    "slurm", "pip_freeze",
}
EXPECTED_SLURM_KEYS = {
    "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK", "SLURM_GPUS_ON_NODE", "SLURM_NTASKS",
}
FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def fake_run_factory(outputs: dict[str, str | None], calls: list[list[str]] | None = None):
    # Dispatches on the executable / git subcommand so each probe can be answered independently.
    def fake_run(cmd: list[str]) -> str | None:
        if calls is not None:
            calls.append(list(cmd))
        if cmd[0] == "git" and "rev-parse" in cmd:
            return outputs.get("rev-parse")
        if cmd[0] == "git" and "status" in cmd:
            return outputs.get("status")
        if cmd[0] == "nvidia-smi":
            return outputs.get("nvidia-smi")
        if "pip" in cmd:
            return outputs.get("pip")
        return None
    return fake_run


def clear_slurm_env(monkeypatch) -> None:
    for name in EXPECTED_SLURM_KEYS:
        monkeypatch.delenv(name, raising=False)
