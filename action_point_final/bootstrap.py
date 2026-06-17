"""Runtime bootstrap for the copy-out final project."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_runtime() -> None:
    """Expose the local ``workbase`` namespace to this process and children."""
    package_dir = Path(__file__).resolve().parent
    local_root = str(package_dir)
    if local_root not in sys.path:
        sys.path.insert(0, local_root)
    pythonpath = os.environ.get("PYTHONPATH", "")
    paths = [path for path in pythonpath.split(os.pathsep) if path]
    if local_root not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([local_root, *paths])
