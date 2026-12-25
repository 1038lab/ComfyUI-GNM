import gc
import os
import torch
import folder_paths
import comfy.model_management as mm


def get_device():
    return mm.get_torch_device()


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


def unload_model_safely(model_patcher):
    if hasattr(mm, "unload_model_and_clones"):
        try:
            mm.unload_model_and_clones(model_patcher)
        except Exception:
            pass
    if hasattr(model_patcher, "model") and hasattr(model_patcher.model, "to"):
        try:
            model_patcher.model.to("cpu")
        except Exception:
            pass
    clean_vram()


def ensure_model(model_name: str, subfolder: str, repo_id: str, hf_filename: str | None = None) -> str:
    full_path = folder_paths.get_full_path(subfolder, model_name)
    if full_path is not None and os.path.exists(full_path):
        return full_path

    model_dirs = folder_paths.get_folder_paths(subfolder)
    target_dir = model_dirs[0] if model_dirs else os.path.join(folder_paths.models_dir, subfolder)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, model_name)
    if os.path.exists(target_path):
        return target_path

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        filename=hf_filename or model_name,
        local_dir=target_dir,
    )
