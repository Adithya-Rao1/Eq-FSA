"""Launches the fairchem CLI with its checkpoint resume repaired (step, epoch, optimizer and scheduler were silently not restored)."""
from __future__ import annotations


def patch_resume(trainer_cls) -> None:
    # fairchem-core 1.2.0 task.py calls load_checkpoint without inference_only; the None default then fails its `is False` test
    orig = trainer_cls.load_checkpoint
    if getattr(orig, "_resume_patched", False):
        return

    def load_checkpoint(self, checkpoint_path, checkpoint=None, inference_only=None):
        return orig(self, checkpoint_path, checkpoint, False if inference_only is None else inference_only)

    load_checkpoint._resume_patched = True
    trainer_cls.load_checkpoint = load_checkpoint


def main() -> None:
    from fairchem.core._cli import main as cli_main
    from fairchem.core.trainers.base_trainer import BaseTrainer

    patch_resume(BaseTrainer)
    cli_main()


if __name__ == "__main__":
    main()
