from __future__ import annotations

import os
from pathlib import Path
import re
import folder_paths

from ..gnm_core.schema import load_gnm_data, save_gnm_data

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _resolve_cache_path(cache_name: str) -> Path:
    base = Path(folder_paths.get_output_directory()).resolve() / "gnm_cache"
    base.mkdir(parents=True, exist_ok=True)
    stem = _SAFE_NAME_RE.sub("_", (cache_name or "capture").strip()).strip("._") or "capture"
    if not stem.endswith(".gnm.npz"):
        stem = f"{stem}.gnm.npz"
    target = (base / stem).resolve()
    if os.path.commonpath([str(base), str(target)]) != str(base):
        raise ValueError(f"Invalid cache_name outside gnm_cache directory: {cache_name!r}")
    return target


class AILab_GNM_DataCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cache_name": ("STRING", {"default": "gnm_capture", "tooltip": "Archive filename under ComfyUI/output/gnm_cache/ (.gnm.npz added automatically)."}),
                "mode": (["save", "load"], {"default": "save", "tooltip": "save: write upstream GNM_DATA to disk and pass through. load: read saved .gnm.npz from disk without re-running capture."}),
            },
            "optional": {
                "gnm_data": ("GNM_DATA", {"lazy": True, "tooltip": "Upstream GNM_DATA from GNM (required when mode=save; skipped when mode=load)."}),
            },
        }

    RETURN_TYPES = ("GNM_DATA",)
    RETURN_NAMES = ("GNM_DATA",)
    FUNCTION = "run"
    CATEGORY = "🧪AILab/👤GNM"

    def check_lazy_status(self, cache_name="gnm_capture", mode="save", gnm_data=None):
        if mode == "load":
            return []
        if gnm_data is None:
            return ["gnm_data"]
        return []

    def run(self, cache_name="gnm_capture", mode="save", gnm_data=None):
        target = _resolve_cache_path(cache_name)
        if mode == "load":
            if not target.exists():
                raise FileNotFoundError(f"GNM cache file not found: {target}")
            return (load_gnm_data(target),)
        if gnm_data is None:
            raise ValueError("gnm_data input is required when mode is 'save'.")
        save_gnm_data(gnm_data, target)
        return (gnm_data,)


NODE_CLASS_MAPPINGS = {
    "AILab_GNM_DataCache": AILab_GNM_DataCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_GNM_DataCache": "GNM Data Cache",
}
