from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import __version__


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def record_environment(output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import transformers

        transformers_version = transformers.__version__
    except ImportError:
        transformers_version = None

    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers_version,
        "numpy": np.__version__,
        "seed_note": "Set via configs; see experiment config files.",
    }

    try:
        git_head = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        info["git_commit"] = git_head
    except (subprocess.CalledProcessError, FileNotFoundError):
        info["git_commit"] = None

    path = output_dir / "environment.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info
