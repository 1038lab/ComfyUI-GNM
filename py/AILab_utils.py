from __future__ import annotations

import gc
import numpy as np
import torch
import comfy.model_management as mm


def get_device():
    return mm.get_torch_device()


def tensor_to_u8(images: torch.Tensor) -> np.ndarray:
    arr = images.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[None]
    return np.clip(np.round(arr[..., :3] * 255.0), 0, 255).astype(np.uint8)


def clean_vram():
    gc.collect()
    mm.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
