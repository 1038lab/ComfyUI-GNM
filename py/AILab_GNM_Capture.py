from __future__ import annotations

import hashlib
import numpy as np
import torch
import comfy.model_management as mm
import comfy.utils
import folder_paths

from .AILab_utils import clean_vram, get_device, tensor_to_u8
from ..gnm_core.body_fitter import ARMS_HANDS_MODES, BODY_ENGINES
from ..gnm_core.pipeline import capture_body, capture_head, release_cached_models, render_gnm_data, resize_frames_u8
from ..gnm_core.renderer import BACKGROUNDS, OUTPUT_MODES, RENDER_STYLES, RenderOptions

CAPTURE_MODES = ("face", "body+face")
CAPTURE_STYLES = (*RENDER_STYLES, "none")
DEFAULT_SAM3D_MODEL = "sam_3d_body_dinov3_bf16.safetensors"
SAM3D_HF_REPO = "Comfy-Org/sam-3d-body"
SAM3D_HF_FILE = f"detection/{DEFAULT_SAM3D_MODEL}"
_SAM3D_CACHE: dict[str, dict] = {}


def _ensure_sam3d_body_checkpoint() -> str | None:
    try:
        names = [n for n in folder_paths.get_filename_list("detection") if "sam" in n.lower() and "body" in n.lower()]
    except Exception:
        names = []
    if names:
        names.sort(key=lambda n: (0 if n.endswith(DEFAULT_SAM3D_MODEL) else 1, n.lower()))
        return names[0]

    try:
        from huggingface_hub import hf_hub_download

        print(
            f"[ComfyUI-GNM] Downloading {DEFAULT_SAM3D_MODEL} from {SAM3D_HF_REPO} -> {folder_paths.models_dir}/detection/",
            flush=True,
        )
        hf_hub_download(
            repo_id=SAM3D_HF_REPO,
            filename=SAM3D_HF_FILE,
            local_dir=str(folder_paths.models_dir),
        )
        return DEFAULT_SAM3D_MODEL
    except Exception as e:
        print(
            f"[ComfyUI-GNM] Auto-download of {DEFAULT_SAM3D_MODEL} failed ({e}). Falling back to head-aligned prior body pose.",
            flush=True,
        )
        return None


def _run_builtin_sam3d_body(
    frames_u8: np.ndarray,
    masks_np: np.ndarray | None = None,
    arms_hands: str = "auto",
    on_progress=None,
) -> dict | None:
    model_file = _ensure_sam3d_body_checkpoint()
    if model_file is None:
        return None

    T, H, W = frames_u8.shape[:3]
    run_hand_refine = arms_hands != "relaxed"
    h = hashlib.blake2b(digest_size=16)
    h.update(f"sam3d_{model_file}_{run_hand_refine}_{T}_{H}_{W}".encode())
    h.update(np.ascontiguousarray(frames_u8[:: max(1, T // 8), ::8, ::8]).tobytes())
    if masks_np is not None:
        h.update(np.ascontiguousarray(masks_np[:: max(1, T // 8), ::8, ::8]).tobytes())
    ck = h.hexdigest()
    if ck in _SAM3D_CACHE:
        return _SAM3D_CACHE[ck]

    from comfy_extras.nodes_sam3d_body import SAM3DBody_Loader
    from comfy_extras.sam3d_body.utils import compute_canonical_colors, run_batched_frames

    print(f"[ComfyUI-GNM] Auto-running built-in SAM 3D Body ({model_file}) on {T} frames @ {W}x{H}...", flush=True)
    patcher = SAM3DBody_Loader.execute(model_file).args[0]
    inner = patcher.model
    try:
        per_frame_bboxes = []
        for t in range(T):
            if masks_np is not None:
                m = masks_np[min(t, len(masks_np) - 1)] > 0.3
                if m.any():
                    ys, xs = np.nonzero(m)
                    sx = W / float(max(m.shape[1], 1))
                    sy = H / float(max(m.shape[0], 1))
                    x0, x1 = float(xs.min()) * sx, float(xs.max() + 1) * sx
                    y0, y1 = float(ys.min()) * sy, float(ys.max() + 1) * sy
                    pw, ph = (x1 - x0) * 0.25, (y1 - y0) * 0.25
                    x0, y0 = max(0.0, x0 - pw), max(0.0, y0 - ph)
                    x1, y1 = min(float(W), x1 + pw), min(float(H), y1 + ph)
                    if y1 >= 0.90 * H:
                        y1 = float(H)
                    per_frame_bboxes.append(torch.tensor([[x0, y0, x1, y1]], dtype=torch.float32))
                    continue
            per_frame_bboxes.append(torch.tensor([[0.0, 0.0, float(W), float(H)]], dtype=torch.float32))

        batch_size = 16
        mem_req = inner.memory_used_forward(min(T, batch_size), run_hand_refine)
        mm.load_models_gpu([patcher], memory_required=mem_req)
        frames_rgb = [torch.from_numpy(frames_u8[t]) for t in range(T)]
        inference_type = "full" if run_hand_refine else "body"
        frames_out = run_batched_frames(
            inner,
            frames_rgb,
            per_frame_bboxes,
            None,
            inner.image_size,
            inference_type,
            cam_int=None,
            pbar=None,
            crops_per_chunk=batch_size,
        )
        if on_progress:
            on_progress(1.0)
        pose_data = {
            "frames": frames_out,
            "faces": inner.head_pose.faces_np(),
            "image_size": (int(H), int(W)),
            "canonical_colors": compute_canonical_colors(inner),
        }
        _SAM3D_CACHE[ck] = pose_data
        while len(_SAM3D_CACHE) > 2:
            _SAM3D_CACHE.pop(next(iter(_SAM3D_CACHE)))
        return pose_data
    finally:
        try:
            mm.unload_model_and_clones(patcher)
        except Exception:
            pass
        mm.soft_empty_cache()


class AILab_GNM_Capture:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Input portrait, full-body photo, or video frame batch."}),
                "mode": (list(CAPTURE_MODES), {"default": "face", "tooltip": "Capture mode: 'face' for lightweight head/expression capture, or 'body+face' for full-body + facial capture."}),
                "quality": (["fast", "balanced", "best"], {"default": "balanced", "tooltip": "Preset balancing landmark accuracy and fitting speed."}),
                "arms_hands": (list(ARMS_HANDS_MODES), {"default": "auto", "tooltip": "Arm and hand fitting policy in body+face mode: full, auto (relax off-screen limbs), or relaxed."}),
                "style": (list(CAPTURE_STYLES), {"default": "studio_clay", "tooltip": "Visual mesh style for immediate output, or 'none' to skip rendering and output GNM_DATA only."}),
                "output_mode": (list(OUTPUT_MODES), {"default": "mesh_only", "tooltip": "Render isolated mesh, composite over input frames, or erase head/hair and overlay mesh."}),
                "unload_model": ("BOOLEAN", {"default": False, "tooltip": "Release GPU models and caches after execution."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional per-frame person mask to constrain tracking."}),
                "background_color": (list(BACKGROUNDS), {"default": "gray", "tooltip": "Background color for mesh_only mode (black, gray, light_gray, white)."}),
                "max_width": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64, "tooltip": "Maximum working width for tracking and rendering."}),
                "max_people": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1, "tooltip": "Maximum number of faces to track in face mode."}),
                "landmark_model": (["auto", "small", "large"], {"default": "auto", "tooltip": "Face landmark backbone size (auto follows quality preset)."}),
                "gmr_warmstart": (["auto", "per_frame", "keyframe", "off"], {"default": "auto", "tooltip": "GMR warm-start strategy for identity and pose."}),
                "expression_freedom": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 2.0, "step": 0.05, "tooltip": "Higher values allow stronger facial expressions with less regularization."}),
                "temporal_smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.1, "tooltip": "Temporal smoothness strength across video frames."}),
                "shot_detection": ("BOOLEAN", {"default": True, "tooltip": "Automatically split temporal smoothing across hard scene cuts."}),
                "lost_frames": (["hold", "hide"], {"default": "hold", "tooltip": "Behavior when a tracked face is temporarily occluded."}),
                "body_engine": (list(BODY_ENGINES), {"default": "mhr_merge", "tooltip": "mhr_merge (default): native SAM 3D Body mesh + seamless GNM Head merge. gnm_body: IK-fitted GNM v4 body template."}),
                "neck_cut": ("FLOAT", {"default": 1.52, "min": 1.40, "max": 1.70, "step": 0.01, "tooltip": "Height (rest-pose meters) where MHR head is trimmed for GNM Head seam in mhr_merge mode."}),
                "fit_steps": ("INT", {"default": 80, "min": 20, "max": 200, "step": 10, "tooltip": "GPU Adam iterations when body_engine is gnm_body."}),
                "expression_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05, "tooltip": "Multiplier for all 383 facial expression dimensions in body+face mode."}),
                "identity_mode": (["original", "clean_prior"], {"default": "original", "tooltip": "Keep fitted identity or sample a synthetic prior identity."}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF, "tooltip": "Random seed for synthetic identity when identity_mode is clean_prior."}),
                "cache_mode": (["memory", "disk", "off"], {"default": "memory", "tooltip": "Cache fitted GNM_DATA in memory or on disk."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "GNM_DATA")
    RETURN_NAMES = ("IMAGE", "MASK", "GNM_DATA")
    FUNCTION = "run"
    CATEGORY = "🧪AILab/👤GNM"

    def run(
        self,
        images,
        mode="face",
        quality="balanced",
        arms_hands="auto",
        style="studio_clay",
        output_mode="mesh_only",
        unload_model=False,
        mask=None,
        background_color="gray",
        max_width=768,
        max_people=1,
        landmark_model="auto",
        gmr_warmstart="auto",
        expression_freedom=1.0,
        temporal_smoothing=1.0,
        shot_detection=True,
        lost_frames="hold",
        body_engine="mhr_merge",
        neck_cut=1.52,
        fit_steps=80,
        expression_scale=1.0,
        identity_mode="original",
        prior_seed=42,
        cache_mode="memory",
    ):
        device = get_device()
        frames_u8 = tensor_to_u8(images)
        masks_np = mask.detach().cpu().numpy() if mask is not None else None
        pbar = comfy.utils.ProgressBar(100)
        last_p = [0]

        def on_prog(frac: float):
            step = int(max(0, min(100, round(frac * 100))))
            if step > last_p[0]:
                pbar.update(step - last_p[0])
                last_p[0] = step

        try:
            if mode == "body+face":
                work_frames, _ = resize_frames_u8(frames_u8, max_width)
                resolved_pose = _run_builtin_sam3d_body(
                    work_frames,
                    masks_np=masks_np,
                    arms_hands=arms_hands,
                    on_progress=lambda f: on_prog(0.25 * f),
                )
                gnm_data = capture_body(
                    work_frames,
                    device=device,
                    quality=quality,
                    arms_hands=arms_hands,
                    body_engine=body_engine,
                    neck_cut=neck_cut,
                    max_width=max_width,
                    fit_steps=fit_steps,
                    expression_scale=expression_scale,
                    identity_mode=identity_mode,
                    prior_seed=prior_seed,
                    cache_mode=cache_mode,
                    body_pose=resolved_pose,
                    masks=masks_np,
                    on_progress=lambda f: on_prog(0.25 + 0.60 * f),
                    check_interrupted=mm.throw_exception_if_processing_interrupted,
                )
                head_cut = "head_and_neck"
            else:
                gnm_data = capture_head(
                    frames_u8,
                    device=device,
                    quality=quality,
                    max_width=max_width,
                    max_people=max_people,
                    landmark_model=landmark_model,
                    gmr_warmstart=gmr_warmstart,
                    expression_freedom=expression_freedom,
                    temporal_smoothing=temporal_smoothing,
                    shot_detection=shot_detection,
                    lost_frames=lost_frames,
                    cache_mode=cache_mode,
                    masks=masks_np,
                    on_progress=lambda f: on_prog(0.80 * f),
                    check_interrupted=mm.throw_exception_if_processing_interrupted,
                )
                head_cut = "head"

            if style == "none":
                img_out = images.detach().cpu().float()
                mask_out = torch.zeros((gnm_data.num_frames, gnm_data.height, gnm_data.width), dtype=torch.float32)
            else:
                opts = RenderOptions(
                    style=style,
                    output_mode=output_mode,
                    head_cut=head_cut,
                    background_color=background_color,
                )
                img_out, mask_out, _ = render_gnm_data(
                    gnm_data,
                    device=device,
                    opts=opts,
                    background_u8=frames_u8 if output_mode != "mesh_only" else None,
                    progress=lambda done, total: on_prog(0.85 + 0.15 * done / max(1, total)),
                )
            pbar.update(max(0, 100 - last_p[0]))
            return (img_out, mask_out, gnm_data)
        finally:
            if unload_model:
                release_cached_models()
                clean_vram()


NODE_CLASS_MAPPINGS = {
    "AILab_GNM_Capture": AILab_GNM_Capture,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_GNM_Capture": "GNM",
}
