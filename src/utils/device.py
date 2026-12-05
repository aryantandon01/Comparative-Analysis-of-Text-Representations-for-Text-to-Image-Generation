from __future__ import annotations

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """
    Resolve compute device with MPS preference on Apple Silicon and CPU fallback.

    Args:
        prefer: ``auto`` | ``mps`` | ``cpu``
    """
    prefer = prefer.lower()
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
