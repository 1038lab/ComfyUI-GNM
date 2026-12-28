from __future__ import annotations

import comfy.model_management as mm

from .AILab_utils import clean_vram, get_device, tensor_to_u8
from ..gnm_core.pipeline import capture_head, release_cached_models
from ..gnm_core.uv_bake import bake_uv_texture


class AILab_GNM_TextureBake:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Source portrait photo or video frames to project onto GNM v4 UDIM 1001 UV space."}),
                "resolution": (["512", "1024", "2048"], {"default": "1024", "tooltip": "Output UV texture resolution in pixels."}),
                "frame_mode": (["best_frontal", "multi_view_blend", "first_frame"], {"default": "best_frontal", "tooltip": "Pick the most frontal frame, blend multiple views across video, or use frame 0."}),
                "unload_model": ("BOOLEAN", {"default": False, "tooltip": "Release GPU models and caches after baking."}),
            },
            "optional": {
                "gnm_data": ("GNM_DATA", {"tooltip": "Optional pre-fitted GNM_DATA; if omitted, the node fits the input frames automatically."}),
                "person_index": ("INT", {"default": 0, "min": 0, "max": 15, "tooltip": "Track index to bake when multiple people are present."}),
                "num_blend_views": ("INT", {"default": 5, "min": 2, "max": 16, "tooltip": "Number of views to blend when frame_mode is multi_view_blend."}),
                "mirror_fill": ("BOOLEAN", {"default": True, "tooltip": "Fill unseen side of the face using symmetric UV mirroring."}),
                "edge_dilation_px": ("INT", {"default": 8, "min": 0, "max": 32, "tooltip": "Seam dilation radius in pixels around observed UV islands."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "GNM_DATA")
    RETURN_NAMES = ("UV_TEXTURE", "COVERAGE_MASK", "GNM_DATA")
    FUNCTION = "bake"
    CATEGORY = "🧪AILab/👤GNM"

    def bake(
        self,
        images,
        resolution="1024",
        frame_mode="best_frontal",
        unload_model=False,
        gnm_data=None,
        person_index=0,
        num_blend_views=5,
        mirror_fill=True,
        edge_dilation_px=8,
    ):
        device = get_device()
        frames_u8 = tensor_to_u8(images)
        try:
            gd = gnm_data
            if gd is None:
                gd = capture_head(
                    frames_u8,
                    device=device,
                    quality="fast",
                    max_width=min(frames_u8.shape[2], 768),
                    max_people=1,
                    cache_mode="memory",
                    check_interrupted=mm.throw_exception_if_processing_interrupted,
                )
            uv_tex, cov_mask = bake_uv_texture(
                frames_u8,
                gd,
                device=device,
                resolution=int(resolution),
                frame_mode=frame_mode,
                person_index=person_index,
                num_blend_views=num_blend_views,
                mirror_fill=mirror_fill,
                edge_dilation_px=edge_dilation_px,
            )
            return (uv_tex, cov_mask, gd)
        finally:
            if unload_model:
                release_cached_models()
                clean_vram()


NODE_CLASS_MAPPINGS = {
    "AILab_GNM_TextureBake": AILab_GNM_TextureBake,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_GNM_TextureBake": "GNM Texture Bake",
}
