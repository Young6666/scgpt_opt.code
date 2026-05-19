from __future__ import annotations

from typing import Any

import torch


def resolve_device(preference: str) -> torch.device:
    normalized = preference.lower()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device preference: {preference}")

    if normalized == "auto":
        normalized = "cuda" if torch.cuda.is_available() else "cpu"

    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False. "
            "Check that the NVIDIA driver is loaded and the GPU is visible to PyTorch."
        )

    return torch.device(normalized)


def snapshot_torch_runtime(device: torch.device) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "resolved_device": str(device),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        device_index = device.index or 0
        props = torch.cuda.get_device_properties(device_index)
        payload.update(
            {
                "cuda_device_index": int(device_index),
                "cuda_device_name": torch.cuda.get_device_name(device_index),
                "cuda_total_memory_bytes": int(props.total_memory),
                "cuda_capability": f"{props.major}.{props.minor}",
            }
        )
    return payload
