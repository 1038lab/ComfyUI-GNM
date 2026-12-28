from __future__ import annotations

import comfy.utils

from .AILab_utils import get_device, tensor_to_u8
from ..gnm_core.pipeline import render_gnm_data
from ..gnm_core.renderer import BACKGROUNDS, CUTOUT_FILLS, HEAD_CUTS, OUTPUT_MODES, RENDER_STYLES, RenderOptions


class AILab_GNM_Render:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_data": ("GNM_DATA", {"tooltip": "Fitted or remixed GNM_DATA from GNM or GNM Remix."}),
                "style": (list(RENDER_STYLES), {"default": "gnm_studio", "tooltip": "Surface shading, region map, normals, depth, UV texture, or 729-point landmarks."}),
                "output_mode": (list(OUTPUT_MODES), {"default": "mesh_only", "tooltip": "Isolated mesh, overlay on input images, or head cutout + mesh overlay."}),
                "background_color": (list(BACKGROUNDS), {"default": "black", "tooltip": "Background color when output_mode is mesh_only."}),
            },
            "optional": {
                "background_image": ("IMAGE", {"tooltip": "Background frames for overlay or head_cutout modes."}),
                "uv_texture": ("IMAGE", {"tooltip": "Baked 1024x1024 UV_TEXTURE image from GNM Texture Bake (used when style=textured_uv)."}),
                "cutout_mask": ("MASK", {"tooltip": "Optional extra mask (e.g. hair/hat from RMBG) added to head_cutout erasure."}),
                "persons": ("STRING", {"default": "all", "tooltip": "Track IDs to render: 'all' or comma-separated indices like '0,1'."}),
                "head_cut": (list(HEAD_CUTS), {"default": "head", "tooltip": "Mesh clipping region for head models."}),
                "supersample": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1, "tooltip": "Supersampling factor for anti-aliasing (2 is sharp and fast)."}),
                "show_eyes": ("BOOLEAN", {"default": True, "tooltip": "Include eyeballs in the render."}),
                "show_mouth_interior": ("BOOLEAN", {"default": True, "tooltip": "Include teeth, gums, and tongue in the render."}),
                "show_ears": ("BOOLEAN", {"default": True, "tooltip": "Include ears in the render."}),
                "shadows": ("BOOLEAN", {"default": True, "tooltip": "Enable key-light PCF cast shadows."}),
                "cutout_fill": (list(CUTOUT_FILLS), {"default": "gray", "tooltip": "Fill method for erased head region in head_cutout mode."}),
                "cutout_expand": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 0.5, "step": 0.01, "tooltip": "Head silhouette dilation fraction for head_cutout."}),
                "hair_extent": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Upward ellipse expansion to cover hair in head_cutout."}),
                "cutout_feather": ("INT", {"default": 12, "min": 0, "max": 64, "step": 2, "tooltip": "Edge feathering radius in pixels for head_cutout."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("IMAGE", "MASK", "DEPTH")
    FUNCTION = "render"
    CATEGORY = "🧪AILab/👤GNM"

    def render(
        self,
        gnm_data,
        style="gnm_studio",
        output_mode="mesh_only",
        background_color="black",
        background_image=None,
        uv_texture=None,
        cutout_mask=None,
        persons="all",
        head_cut="head",
        supersample=2,
        show_eyes=True,
        show_mouth_interior=True,
        show_ears=True,
        shadows=True,
        cutout_fill="gray",
        cutout_expand=0.06,
        hair_extent=0.35,
        cutout_feather=12,
    ):
        device = get_device()
        bg_u8 = tensor_to_u8(background_image) if background_image is not None else None
        uv_np = uv_texture[0].detach().cpu().numpy()[..., :3] if uv_texture is not None else None
        extra_m = cutout_mask.detach().cpu().numpy() if cutout_mask is not None else None

        opts = RenderOptions(
            style=style,
            output_mode=output_mode,
            head_cut=head_cut,
            show_eyes=show_eyes,
            show_mouth_interior=show_mouth_interior,
            show_ears=show_ears,
            shadows=shadows,
            supersample=supersample,
            background_color=background_color,
            cutout_fill=cutout_fill,
            cutout_expand=cutout_expand,
            hair_extent=hair_extent,
            cutout_feather=cutout_feather,
        )
        pbar = comfy.utils.ProgressBar(max(1, gnm_data.num_frames))
        last_done = [0]

        def on_prog(done: int, total: int):
            if done > last_done[0]:
                pbar.update(done - last_done[0])
                last_done[0] = done

        img_out, mask_out, depth_out = render_gnm_data(
            gnm_data,
            device=device,
            opts=opts,
            background_u8=bg_u8,
            uv_texture=uv_np,
            extra_mask=extra_m,
            persons=persons,
            progress=on_prog,
        )
        return (img_out, mask_out, depth_out)


NODE_CLASS_MAPPINGS = {
    "AILab_GNM_Render": AILab_GNM_Render,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_GNM_Render": "GNM Render",
}
