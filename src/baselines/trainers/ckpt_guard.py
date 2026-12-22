from __future__ import annotations

# A truncated checkpoint (node died mid-write) would crash every restart; torch.save output is a zip, so it is detectable without torch and renamed aside.

import glob
import os
import zipfile


def is_readable(path: str) -> bool:
    try:
        if os.path.getsize(path) == 0 or not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def drop_unreadable(pattern: str, log=print) -> list[str]:
    moved = []
    for path in sorted(glob.glob(pattern)):
        if not is_readable(path):
            os.replace(path, path + ".corrupt")
            log(f"[ckpt_guard] {path} is truncated or unreadable; moved to {path}.corrupt")
            moved.append(path)
    return moved
