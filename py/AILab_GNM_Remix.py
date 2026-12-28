from __future__ import annotations

import comfy.model_management as mm

from .AILab_utils import clean_vram, get_device, tensor_to_u8
from ..gnm_core.pipeline import capture_head
from ..gnm_core.remix import IDENTITY_MODES, POSE_MODES, TRANSFER_MODES, remix_gnm_data


class AILab_GNM_Remix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_data": ("GNM_DATA", {"tooltip": "Driving GNM_DATA from GNM supplying facial expressions, pose, and eye gaze."}),
                "identity_mode": (list(IDENTITY_MODES), {"default": "original", "tooltip": "Keep original head shape, adopt target identity (from_target), or sample a clean synthetic head (clean_prior)."}),
                "expression_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05, "tooltip": "Global multiplier for all 383 facial expression dimensions."}),
                "pose_mode": (list(POSE_MODES), {"default": "relative", "tooltip": "When retargeting to a target portrait: relative delta from frame 0, absolute orientation, smooth blend, or off."}),
            },
            "optional": {
                "target_image": ("IMAGE", {"tooltip": "Optional target portrait image for identity swap or portrait motion retargeting."}),
                "expression_mode": (list(TRANSFER_MODES), {"default": "blend", "tooltip": "How driving expressions combine with target portrait expression."}),
                "gaze_mode": (list(TRANSFER_MODES), {"default": "blend", "tooltip": "How driving eye gaze combines with target portrait gaze."}),
                "blend_frames": ("INT", {"default": 8, "min": 0, "max": 60, "step": 1, "tooltip": "Number of opening frames to smoothly ease from target portrait to driving motion."}),
                "translation_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Scale of head screen-space movement when retargeting (0 keeps head locked in place)."}),
                "tongue_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05, "tooltip": "Multiplier for the 32 tongue expression dimensions."}),
                "prior_std": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.5, "step": 0.05, "tooltip": "Standard deviation when sampling a synthetic head (identity_mode=clean_prior)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "tooltip": "Random seed for synthetic identity sampling (clean_prior)."}),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "Driver reference frame index used as zero-point for relative pose/expression transfer."}),
                "motion_person": ("INT", {"default": 0, "min": 0, "max": 15, "tooltip": "Track index to read from gnm_data."}),
            },
        }

    RETURN_TYPES = ("GNM_DATA",)
    RETURN_NAMES = ("GNM_DATA",)
    FUNCTION = "remix"
    CATEGORY = "🧪AILab/👤GNM"

    def remix(
        self,
        gnm_data,
        identity_mode="original",
        expression_scale=1.0,
        pose_mode="relative",
        target_image=None,
        expression_mode="blend",
        gaze_mode="blend",
        blend_frames=8,
        translation_scale=1.0,
        tongue_scale=1.0,
        prior_std=1.0,
        seed=0,
        reference_frame=0,
        motion_person=0,
    ):
        resolved_target = None
        fitted_target = False
        try:
            if target_image is not None:
                device = get_device()
                frames_u8 = tensor_to_u8(target_image[:1])
                resolved_target = capture_head(
                    frames_u8,
                    device=device,
                    quality="fast",
                    max_width=min(frames_u8.shape[2], 768),
                    max_people=1,
                    cache_mode="memory",
                    check_interrupted=mm.throw_exception_if_processing_interrupted,
                )
                fitted_target = True
                if identity_mode == "original":
                    identity_mode = "from_target"

            out = remix_gnm_data(
                gnm_data,
                target_data=resolved_target,
                identity_mode=identity_mode,
                expression_scale=expression_scale,
                pose_mode=pose_mode,
                expression_mode=expression_mode,
                gaze_mode=gaze_mode,
                blend_frames=blend_frames,
                translation_scale=translation_scale,
                tongue_scale=tongue_scale,
                prior_std=prior_std,
                seed=seed,
                reference_frame=reference_frame,
                motion_person=motion_person,
                target_person=0,
            )
            return (out,)
        finally:
            if fitted_target:
                clean_vram()


NODE_CLASS_MAPPINGS = {
    "AILab_GNM_Remix": AILab_GNM_Remix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_GNM_Remix": "GNM Remix & Retarget",
}
