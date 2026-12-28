from __future__ import annotations

import os
import threading
from pathlib import Path

HF_REPO_ID = "1038lab/GNM"

ASSET_SPECS: dict[str, tuple[str, ...]] = {
    "gnm_head": ("gnm_head_v4.npz",),
    "gnm_body": ("gnm_body_v4.npz",),
    "glr_small": ("glr_head_small/model.tflite", "glr_head_small/metadata.json"),
    "glr_large": ("glr_head_large/model.tflite", "glr_head_large/metadata.json"),
    "gmr_head": ("gmr_head/model.tflite", "gmr_head/metadata.json"),
}

_DOWNLOAD_LOCK = threading.Lock()


def get_models_dir(models_root: str | Path | None = None) -> Path:
    if models_root is not None:
        return Path(models_root)
    env_dir = os.environ.get("COMFYUI_GNM_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[3] / "models" / "gnm"


def ensure_asset(asset_key: str, models_root: str | Path | None = None, repo_id: str = HF_REPO_ID) -> Path:
    if asset_key not in ASSET_SPECS:
        raise ValueError(f"Unknown GNM asset key: {asset_key!r}")
    base = get_models_dir(models_root)
    rel_files = ASSET_SPECS[asset_key]
    with _DOWNLOAD_LOCK:
        for rel in rel_files:
            dest = base / rel
            if dest.exists() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"[ComfyUI-GNM] Downloading {rel} from {repo_id} -> {dest}", flush=True)
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                local_dir=str(base),
            )
    first = base / rel_files[0]
    return first if len(rel_files) == 1 else first.parent
