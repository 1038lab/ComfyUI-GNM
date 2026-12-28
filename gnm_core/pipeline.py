from __future__ import annotations

import dataclasses
import gc
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from .body_fitter import (
    _extract_head_anchors,
    build_body_from_head_prior,
    build_mhr_merge_data,
    extract_mhr_tracks,
    fit_body_from_mhr,
    head_into_body_camera,
    unified_mhr_head_topology,
)
from .body_model import GNMBodyTorch
from .cache import GLOBAL_CACHE, make_cache_key
from .head_model import FaceLossTorch, GNMHeadTorch, QUALITY_PRESETS, fit_face_sequence, solve_pnp_sequence
from .predictors import (
    BoundingBox,
    GMRModel,
    IterativeDetector,
    LandmarkModel,
    ROI,
    compute_landmark_weights,
    crop_intrinsics,
    default_cpu_threads,
)
from .renderer import GNMRenderer, MeshTopology, RenderOptions, render_landmarks_sequence, repeat_topology
from .schema import GNMCamera, GNMData, GNMTrack, SCHEMA_VERSION, fingerprint_frames

_PREDICTOR_CACHE: dict[tuple[str, str, str], LandmarkModel | GMRModel] = {}
_HEAD_MODEL_CACHE: dict[tuple[str, str], GNMHeadTorch] = {}
_LOSS_SUITE_CACHE: dict[tuple[str, str, bool], FaceLossTorch] = {}


def _get_landmark_model(preset: str, models_root: str | Path | None, num_threads: int, device: torch.device) -> LandmarkModel:
    key = (f"glr_{preset}", str(device), str(models_root or ""))
    model = _PREDICTOR_CACHE.get(key)
    if model is None:
        model = LandmarkModel.load(preset, models_root=models_root, num_threads=num_threads, device=device)
        _PREDICTOR_CACHE[key] = model
    return model


def _get_gmr_model(models_root: str | Path | None, num_threads: int, device: torch.device) -> GMRModel:
    key = ("gmr", str(device), str(models_root or ""))
    model = _PREDICTOR_CACHE.get(key)
    if model is None:
        model = GMRModel.load(models_root=models_root, num_threads=num_threads, device=device)
        _PREDICTOR_CACHE[key] = model
    return model


def get_head_model(device: torch.device, models_root: str | Path | None = None) -> GNMHeadTorch:
    key = (str(device), str(models_root or ""))
    head = _HEAD_MODEL_CACHE.get(key)
    if head is None:
        head = GNMHeadTorch(device=device, models_root=models_root)
        _HEAD_MODEL_CACHE[key] = head
    return head


def _get_loss_suite(head: GNMHeadTorch, include_anatomical: bool, models_root: str | Path | None = None) -> FaceLossTorch:
    key = (str(head.device_obj), str(models_root or ""), bool(include_anatomical))
    suite = _LOSS_SUITE_CACHE.get(key)
    if suite is None:
        suite = FaceLossTorch(head, include_anatomical=include_anatomical)
        _LOSS_SUITE_CACHE[key] = suite
    return suite


def release_cached_models() -> None:
    for m in list(_PREDICTOR_CACHE.values()):
        try:
            m.close()
        except Exception:
            pass
    _PREDICTOR_CACHE.clear()
    _LOSS_SUITE_CACHE.clear()
    _HEAD_MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resize_frames_u8(frames_u8: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    T, H, W = frames_u8.shape[:3]
    if max_width <= 0 or W <= max_width:
        return frames_u8, 1.0
    scale = max_width / float(W)
    nw = max(2, int(round(W * scale)) // 2 * 2)
    nh = max(2, int(round(H * scale)) // 2 * 2)
    out = np.empty((T, nh, nw, 3), dtype=np.uint8)
    for t in range(T):
        out[t] = cv2.resize(frames_u8[t], (nw, nh), interpolation=cv2.INTER_AREA)
    return out, nw / float(W)


def _detect_shot_cuts(frames_u8: np.ndarray, threshold: float = 0.45) -> tuple[int, ...]:
    T = frames_u8.shape[0]
    if T < 3:
        return (0,)
    cuts = [0]
    prev = cv2.resize(frames_u8[0], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    for t in range(1, T):
        cur = cv2.resize(frames_u8[t], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        diff = float(np.mean(np.abs(cur - prev)))
        if diff >= threshold:
            cuts.append(t)
        prev = cur
    return tuple(cuts)


def _boxes_from_masks(
    frames_u8: np.ndarray,
    masks: np.ndarray,
    lm_model: LandmarkModel,
    max_people: int,
    check_interrupted: Callable[[], None] | None = None,
) -> list[list[BoundingBox | None]]:
    T, H, W = masks.shape
    hw = (H, W)
    per_slot: list[list[BoundingBox | None]] = [[None] * T for _ in range(max_people)]
    for t in range(T):
        if check_interrupted and (t % 8 == 0):
            check_interrupted()
        m = (masks[t] > 0.3).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        comps = []
        for c in range(1, n):
            if stats[c, cv2.CC_STAT_AREA] < 100:
                continue
            x, y, w, h = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
            comps.append((c, BoundingBox(top_left=np.array([x, y], np.float32), size=np.array([w, h], np.float32), confidence=1.0)))
        comps.sort(key=lambda item: float(item[1].top_left[0]))
        frame = frames_u8[t]
        for slot, (cid, raw_box) in enumerate(comps[:max_people]):
            comp_frame = np.where((labels == cid)[..., None], frame, np.uint8(0))
            roi = lm_model.roi_from_box(raw_box)
            box = raw_box
            if not roi.is_source_empty and not roi.will_trigger_opencv_error(hw):
                preds = lm_model.predict_from_image(comp_frame, roi=roi, refinement_steps=2)
                assert preds.normalized_sigmas is not None
                fc = preds.image_coordinates[0]
                fs = preds.normalized_sigmas[0]
                in_frame = np.all(np.isfinite(fc), axis=-1) & (fc[:, 0] >= 0) & (fc[:, 0] <= W) & (fc[:, 1] >= 0) & (fc[:, 1] <= H)
                if int(np.count_nonzero(in_frame)) >= 20 and float(np.median(fs[in_frame])) <= 0.15:
                    box = BoundingBox.from_points(fc[in_frame], confidence=float(1.0 / (1.0 + np.mean(fs[in_frame]))))
            per_slot[slot][t] = box
    return [s for s in per_slot if any(b is not None for b in s)]


def _track_faces_single_or_multi(
    frames_u8: np.ndarray,
    lm_model: LandmarkModel,
    max_people: int,
    masks: np.ndarray | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> list[list[BoundingBox | None]]:
    T, H, W = frames_u8.shape[:3]
    if masks is not None:
        return _boxes_from_masks(frames_u8, masks, lm_model, max_people, check_interrupted=check_interrupted)

    detector = IterativeDetector(lm_model)
    tracks: list[list[BoundingBox | None]] = [[None] * T for _ in range(max_people)]
    active_rois: list[ROI | None] = [None] * max_people
    hw = (H, W)

    for t in range(T):
        if check_interrupted and (t % 8 == 0):
            check_interrupted()
        frame = frames_u8[t]
        masked_frame = frame.copy()
        for slot in range(max_people):
            roi = active_rois[slot]
            if roi is None:
                box = detector.detect(masked_frame)
                if box is None:
                    continue
                roi = lm_model.roi_from_box(box)
            if roi.is_source_empty or roi.will_trigger_opencv_error(hw):
                active_rois[slot] = None
                continue
            preds = lm_model.predict_from_image(frame, roi=roi, refinement_steps=1)
            assert preds.normalized_sigmas is not None
            fc = preds.image_coordinates[0]
            fs = preds.normalized_sigmas[0]
            in_frame = np.all(np.isfinite(fc), axis=-1) & (fc[:, 0] >= 0) & (fc[:, 0] <= W) & (fc[:, 1] >= 0) & (fc[:, 1] <= H)
            if int(np.count_nonzero(in_frame)) < 20 or float(np.median(fs[in_frame])) > 0.12:
                active_rois[slot] = None
                continue
            try:
                next_roi = lm_model.roi_from_points(fc, image_size=(W, H), clip_to_image=lm_model.crop_to_image)
            except ValueError:
                active_rois[slot] = None
                continue
            active_rois[slot] = next_roi
            box = BoundingBox.from_points(fc[in_frame], confidence=float(1.0 / (1.0 + np.mean(fs[in_frame]))))
            tracks[slot][t] = box
            if max_people > 1:
                x0 = max(0, int(box.top_left[0] - 0.15 * box.width))
                y0 = max(0, int(box.top_left[1] - 0.15 * box.height))
                x1 = min(W, int(box.bottom_right[0] + 0.15 * box.width))
                y1 = min(H, int(box.bottom_right[1] + 0.15 * box.height))
                masked_frame[y0:y1, x0:x1] = 0

    return [tr for tr in tracks if any(b is not None for b in tr)]


def capture_head(
    frames_u8: np.ndarray,
    *,
    device: torch.device,
    quality: str = "balanced",
    max_width: int = 768,
    max_people: int = 1,
    landmark_model: str = "auto",
    gmr_warmstart: str = "auto",
    expression_freedom: float = 1.0,
    temporal_smoothing: float = 1.0,
    shot_detection: bool = True,
    lost_frames: str = "hold",
    cache_mode: str = "memory",
    masks: np.ndarray | None = None,
    models_root: str | Path | None = None,
    on_progress: Callable[[float], None] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> GNMData:
    work_frames, _ = resize_frames_u8(frames_u8, max_width)
    T, H, W = work_frames.shape[:3]
    preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
    lm_preset = preset["landmark_preset"] if landmark_model == "auto" else landmark_model
    gmr_mode = preset["gmr_mode"] if gmr_warmstart == "auto" else gmr_warmstart

    work_masks = None
    if masks is not None:
        work_masks = np.empty((T, H, W), dtype=np.float32)
        for t in range(T):
            m = masks[min(t, len(masks) - 1)]
            work_masks[t] = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)

    source_key = fingerprint_frames(work_frames)
    cache_key = make_cache_key(
        "head",
        {
            "src": source_key,
            "q": quality,
            "mw": max_width,
            "mp": max_people,
            "lm": lm_preset,
            "gmr": gmr_mode,
            "ef": round(float(expression_freedom), 3),
            "ts": round(float(temporal_smoothing), 3),
            "sd": bool(shot_detection),
            "lf": lost_frames,
            "has_mask": work_masks is not None,
        },
    )
    cached = GLOBAL_CACHE.get(cache_key, mode=cache_mode)
    if cached is not None:
        return cached

    shots = _detect_shot_cuts(work_frames) if shot_detection else (0,)
    threads = default_cpu_threads()
    K_init = np.array([[max(W, H), 0.0, W / 2.0], [0.0, max(W, H), H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    lm_track = _get_landmark_model("small", models_root=models_root, num_threads=threads, device=device)
    slot_boxes = _track_faces_single_or_multi(
        work_frames, lm_track, max_people=max(1, int(max_people)), masks=work_masks, check_interrupted=check_interrupted
    )
    landmark_indices = lm_track.landmark_indices.copy()
    connectivity = lm_track.connectivity.copy() if lm_track.connectivity is not None else None

    if not slot_boxes:
        empty = GNMData(
            schema_version=SCHEMA_VERSION,
            variant="gnm_head_v4",
            rotation_frame="world_aligned",
            num_frames=T,
            camera=GNMCamera(intrinsics=K_init, extrinsics=np.eye(4, dtype=np.float32), image_size=(W, H)),
            tracks=(),
            shots=shots,
            landmark_indices=landmark_indices,
            connectivity=connectivity,
            source_key=source_key,
            settings={"quality": quality, "landmark_model": lm_preset, "gmr_mode": gmr_mode},
        )
        GLOBAL_CACHE.put(cache_key, empty, mode=cache_mode)
        return empty

    if on_progress:
        on_progress(0.15)

    lm_extract = lm_track if lm_preset == "small" else _get_landmark_model("large", models_root=models_root, num_threads=threads, device=device)
    per_track_lm: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for boxes in slot_boxes:
        valid = np.array([b is not None for b in boxes], dtype=bool)
        v_idx = np.flatnonzero(valid)
        rois = [lm_extract.roi_from_box(boxes[int(i)]) for i in v_idx]
        imgs = [work_frames[int(i)] for i in v_idx]
        preds = lm_extract.predict_from_rois(imgs, rois, refinement_steps=0)
        pts_full = np.zeros((T, preds.image_coordinates.shape[1], 2), dtype=np.float32)
        sig_full = np.full((T, preds.image_coordinates.shape[1], preds.image_sigmas.shape[-1]), np.inf, dtype=np.float32)
        pts_full[v_idx] = preds.image_coordinates
        sig_full[v_idx] = preds.image_sigmas
        clean_pts, norm_w, _ = compute_landmark_weights(pts_full, sig_full, W, H)
        bboxes_arr = np.zeros((T, 4), dtype=np.float32)
        for i in v_idx:
            bboxes_arr[int(i)] = boxes[int(i)].xyxy
        per_track_lm.append((valid, clean_pts, norm_w, bboxes_arr))

    if on_progress:
        on_progress(0.35)

    per_track_init: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if gmr_mode != "off":
        gmr = _get_gmr_model(models_root=models_root, num_threads=threads, device=device)
        for valid, clean_pts, norm_w, _ in per_track_lm:
            v_idx = np.flatnonzero(valid)
            if gmr_mode == "per_frame":
                sample_idx = v_idx
            else:
                sample_idx = np.unique(v_idx[np.linspace(0, len(v_idx) - 1, min(3, len(v_idx)), dtype=np.int32)])
            rois, imgs, ks = [], [], []
            for i in sample_idx:
                try:
                    rois.append(gmr.roi_from_points(clean_pts[int(i)], weights=norm_w[int(i)]))
                    imgs.append(work_frames[int(i)])
                    ks.append(K_init)
                except ValueError:
                    continue
            init_id = np.zeros(253, dtype=np.float32)
            init_expr = np.zeros((T, 383), dtype=np.float32)
            init_rot = np.zeros((T, 4, 3), dtype=np.float32)
            if rois:
                gpred = gmr.predict_from_rois(imgs, rois, camera_to_image=crop_intrinsics(np.stack(ks, 0), rois))
                init_id = np.median(gpred.identity, axis=0).astype(np.float32)
                if gmr_mode == "per_frame" and len(rois) == len(sample_idx):
                    init_expr[sample_idx] = gpred.expression
                    init_rot[sample_idx] = gpred.rotations
            per_track_init.append((init_id, init_expr, init_rot))
    else:
        for _ in per_track_lm:
            per_track_init.append((np.zeros(253, dtype=np.float32), np.zeros((T, 383), dtype=np.float32), np.zeros((T, 4, 3), dtype=np.float32)))

    if on_progress:
        on_progress(0.50)

    head = get_head_model(device=device, models_root=models_root)
    loss_suite = _get_loss_suite(head, include_anatomical=preset.get("anatomical", True), models_root=models_root)
    tracks_out: list[GNMTrack] = []
    cam_K = K_init
    n_tracks = len(per_track_lm)
    for ti, ((valid, clean_pts, norm_w, bboxes_arr), (init_id, init_expr, init_rot)) in enumerate(zip(per_track_lm, per_track_init)):
        init_rot, init_trans = solve_pnp_sequence(
            head, init_id, init_expr, init_rot, clean_pts, norm_w, landmark_indices, (W, H), K_init
        )
        fit = fit_face_sequence(
            head,
            loss_suite,
            landmarks_2d=clean_pts,
            landmarks_weights=norm_w,
            landmark_indices=landmark_indices,
            image_size=(W, H),
            init_identity=init_id,
            init_expression=init_expr,
            init_rotations=init_rot,
            init_translation=init_trans,
            cal_steps=preset["cal_steps"],
            temp_steps=preset["temp_steps"],
            expr_freedom=expression_freedom,
            smoothing=temporal_smoothing,
            on_progress=(lambda f, idx=ti: on_progress(0.50 + 0.45 * (idx + f) / n_tracks)) if on_progress else None,
            check_interrupted=check_interrupted,
        )
        if ti == 0:
            cam_K = fit["intrinsics"]
        tr_valid = np.ones(T, dtype=bool) if lost_frames != "hide" else valid
        tracks_out.append(
            GNMTrack(
                track_id=ti,
                valid=tr_valid,
                identity=fit["identity"],
                expression=fit["expression"],
                rotations=fit["rotations"],
                translation=fit["translation"],
                landmarks_2d=clean_pts,
                landmarks_weights=norm_w,
                bboxes=bboxes_arr,
            )
        )

    gnm_data = GNMData(
        schema_version=SCHEMA_VERSION,
        variant="gnm_head_v4",
        rotation_frame="world_aligned",
        num_frames=T,
        camera=GNMCamera(intrinsics=cam_K, extrinsics=np.eye(4, dtype=np.float32), image_size=(W, H)),
        tracks=tuple(tracks_out),
        shots=shots,
        landmark_indices=landmark_indices,
        connectivity=connectivity,
        source_key=source_key,
        settings={"quality": quality, "landmark_model": lm_preset, "gmr_mode": gmr_mode, "max_people": max_people},
    )
    GLOBAL_CACHE.put(cache_key, gnm_data, mode=cache_mode)
    if on_progress:
        on_progress(1.0)
    return gnm_data


def _parse_person_filter(persons: str, n_tracks: int) -> list[int]:
    s = (persons or "all").strip().lower()
    if s in ("", "all"):
        return list(range(n_tracks))
    out = []
    for part in s.split(","):
        part = part.strip()
        if part.isdigit():
            idx = int(part)
            if 0 <= idx < n_tracks and idx not in out:
                out.append(idx)
    return out or list(range(n_tracks))


def render_gnm_data(
    gnm_data: GNMData,
    *,
    device: torch.device,
    opts: RenderOptions,
    background_u8: np.ndarray | None = None,
    uv_texture: np.ndarray | None = None,
    clean_plate_u8: np.ndarray | None = None,
    extra_mask: np.ndarray | None = None,
    persons: str = "all",
    models_root: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T, H, W = gnm_data.num_frames, gnm_data.height, gnm_data.width
    bg_resized = None
    if background_u8 is not None:
        if background_u8.shape[0] == 1 and T > 1:
            background_u8 = np.repeat(background_u8, T, axis=0)
        bg_resized = np.empty((T, H, W, 3), dtype=np.uint8)
        for t in range(T):
            src = background_u8[min(t, len(background_u8) - 1)]
            bg_resized[t] = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA) if src.shape[:2] != (H, W) else src

    if opts.style == "landmarks_729":
        return render_landmarks_sequence(gnm_data, background_u8=bg_resized, output_mode=opts.output_mode)

    selected = _parse_person_filter(persons, len(gnm_data.tracks))
    if not selected:
        empty_img = (
            torch.from_numpy(bg_resized.astype(np.float32) / 255.0)
            if (opts.output_mode != "mesh_only" and bg_resized is not None)
            else torch.zeros((T, H, W, 3), dtype=torch.float32)
        )
        return empty_img, torch.zeros((T, H, W), dtype=torch.float32), torch.zeros((T, H, W, 3), dtype=torch.float32)

    if gnm_data.variant == "mhr_merge_v4":
        head = get_head_model(device=device, models_root=models_root)
        head_topo = MeshTopology.from_head(head)
        head_opts = dataclasses.replace(opts, head_cut="head_and_neck")
        head_tri_ids = head_topo.select_triangle_ids(head_opts)
        tv_h = head_topo.template
        neck_cyl = (tv_h[:, 1] >= 0.15) & ~((tv_h[:, 1] < 0.175) & (np.abs(tv_h[:, 0]) > 0.072))
        head_tri_ids = head_tri_ids[neck_cyl[head_topo.triangles[head_tri_ids]].all(axis=1)]
        verts_list = []
        vcol_list = []
        topo_first: MeshTopology | None = None
        body_vert_count = 0
        fx_ref = float(gnm_data.camera.fx)

        for idx in selected:
            tr = gnm_data.tracks[idx]
            bp = tr.body_params or {}
            bverts = np.asarray(bp["verts"], dtype=np.float32)
            bfaces = np.asarray(bp["faces"], dtype=np.int32)
            btemplate = np.asarray(bp["template"], dtype=np.float32)
            bfocal = np.asarray(bp["focal"], dtype=np.float32)
            hmask = np.asarray(bp["head_mask"], dtype=bool) if "head_mask" in bp else None
            bface_z = np.asarray(bp["face_z"], dtype=np.float32) if "face_z" in bp else None
            head_fx = float(np.asarray(bp.get("head_fx", [fx_ref])).reshape(-1)[0])
            hvalid = np.asarray(bp.get("head_valid", tr.valid), dtype=bool)
            hextr = np.asarray(bp.get("extrinsics", np.eye(4)), dtype=np.float32)

            hverts = head.evaluate_cam_vertices(
                tr.identity, tr.expression, tr.rotations, tr.translation, hextr
            ).numpy()
            hface_z = None
            if bface_z is not None:
                anc = _extract_head_anchors(hverts, head)
                hface_z = (anc["nose"][:, 2] + anc["left_eye"][:, 2] + anc["right_eye"][:, 2]) / 3.0
            hverts = head_into_body_camera(
                hverts,
                head_fx,
                bverts,
                bfocal,
                hmask,
                head_face_z=hface_z,
                body_face_z=bface_z,
            )

            scale_z = (fx_ref / np.maximum(bfocal, 1.0))[:, None]
            bverts_s = bverts.copy()
            bverts_s[..., 2] *= scale_z
            hverts[..., 2] *= scale_z
            if not tr.valid.all():
                bverts_s[~tr.valid] = -10.0
            if not hvalid.all():
                hverts[~hvalid] = -10.0

            utopo = unified_mhr_head_topology(bfaces, btemplate, head_topo, head_tri_ids)
            if topo_first is None:
                topo_first = utopo
                body_vert_count = len(btemplate)
            verts_list.append(torch.from_numpy(np.concatenate([bverts_s, hverts], axis=1)))
            vcol_list.append(utopo.vertex_colors(opts.style, person_idx=idx))

        assert topo_first is not None
        topo = repeat_topology(topo_first, len(selected)) if len(selected) > 1 else topo_first
        verts_all = torch.cat(verts_list, dim=1) if len(verts_list) > 1 else verts_list[0]
        vcols = np.concatenate(vcol_list, axis=0) if (len(vcol_list) > 1 or opts.style == "per_person") else None
        if uv_texture is not None and opts.style == "textured_uv":
            skin_rgb = np.median(uv_texture.reshape(-1, 3), axis=0).astype(np.float32)
            if vcols is None:
                vcols = topo.vertex_colors(opts.style)
            stride = len(topo_first.template)
            for k in range(len(selected)):
                vcols[k * stride : k * stride + body_vert_count] = skin_rgb
        merge_opts = dataclasses.replace(opts, head_cut="head_and_neck", two_sided=True)
        renderer = GNMRenderer(topo, merge_opts, device=device, uv_texture=uv_texture, vertex_colors=vcols)
        return renderer.render(
            verts_all,
            fx=fx_ref,
            width=W,
            height=H,
            principal=gnm_data.camera.principal,
            background_u8=bg_resized,
            clean_plate_u8=clean_plate_u8,
            extra_mask=extra_mask,
            progress=progress,
        )

    if gnm_data.variant == "gnm_body_v4":
        body = GNMBodyTorch(device=device, models_root=models_root)
        try:
            base_topo = body.mesh_topology()
            verts_list = []
            vcol_list = []
            for idx in selected:
                tr = gnm_data.tracks[idx]
                v = body.skin_vertices(
                    tr.identity,
                    tr.expression,
                    tr.rotations,
                    tr.translation,
                    bone_aligned=(gnm_data.rotation_frame == "bone_aligned"),
                )
                if not tr.valid.all():
                    v[torch.from_numpy(~tr.valid)] = -10.0
                verts_list.append(v)
                vcol_list.append(base_topo.vertex_colors(opts.style, person_idx=idx))

            topo = repeat_topology(base_topo, len(selected)) if len(selected) > 1 else base_topo
            verts_all = torch.cat(verts_list, dim=1) if len(verts_list) > 1 else verts_list[0]
            vcols = np.concatenate(vcol_list, axis=0) if (len(vcol_list) > 1 or opts.style == "per_person") else None
            body_opts = dataclasses.replace(opts, head_cut="head_and_neck")
            renderer = GNMRenderer(topo, body_opts, device=device, uv_texture=uv_texture, vertex_colors=vcols)
            return renderer.render(
                verts_all,
                fx=gnm_data.camera.fx,
                width=W,
                height=H,
                principal=gnm_data.camera.principal,
                background_u8=bg_resized,
                clean_plate_u8=clean_plate_u8,
                extra_mask=extra_mask,
                progress=progress,
            )
        finally:
            del body

    head = get_head_model(device=device, models_root=models_root)
    base_topo = MeshTopology.from_head(head)
    verts_list = []
    vcol_list = []
    for idx in selected:
        tr = gnm_data.tracks[idx]
        v = head.evaluate_cam_vertices(tr.identity, tr.expression, tr.rotations, tr.translation, gnm_data.camera.extrinsics)
        if not tr.valid.all():
            hide = torch.from_numpy(~tr.valid)
            v[hide] = -10.0
        verts_list.append(v)
        vcol_list.append(base_topo.vertex_colors(opts.style, person_idx=idx))

    topo = repeat_topology(base_topo, len(selected)) if len(selected) > 1 else base_topo
    verts_all = torch.cat(verts_list, dim=1) if len(verts_list) > 1 else verts_list[0]
    vcols = np.concatenate(vcol_list, axis=0) if (len(vcol_list) > 1 or opts.style == "per_person") else None

    renderer = GNMRenderer(topo, opts, device=device, uv_texture=uv_texture, vertex_colors=vcols)
    return renderer.render(
        verts_all,
        fx=gnm_data.camera.fx,
        width=W,
        height=H,
        principal=gnm_data.camera.principal,
        background_u8=bg_resized,
        clean_plate_u8=clean_plate_u8,
        extra_mask=extra_mask,
        progress=progress,
    )


def capture_body(
    frames_u8: np.ndarray,
    *,
    device: torch.device,
    quality: str = "balanced",
    arms_hands: str = "full",
    body_engine: str = "mhr_merge",
    neck_cut: float = 1.52,
    max_width: int = 768,
    fit_steps: int = 80,
    expression_scale: float = 1.0,
    identity_mode: str = "original",
    prior_std: float = 0.80,
    prior_seed: int = 42,
    cache_mode: str = "memory",
    body_pose: dict | None = None,
    head_data: GNMData | None = None,
    masks: np.ndarray | None = None,
    models_root: str | Path | None = None,
    on_progress: Callable[[float], None] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> GNMData:
    work_frames, _ = resize_frames_u8(frames_u8, max_width)
    T, H, W = work_frames.shape[:3]
    source_key = fingerprint_frames(work_frames)
    cache_key = make_cache_key(
        "body",
        {
            "src": source_key,
            "q": quality,
            "ah": arms_hands,
            "be": body_engine,
            "nc": round(float(neck_cut), 3),
            "mw": max_width,
            "fs": int(fit_steps),
            "es": round(float(expression_scale), 3),
            "im": identity_mode,
            "ps": int(prior_seed),
            "has_pose": body_pose is not None,
            "has_head": head_data is not None,
        },
    )
    cached = GLOBAL_CACHE.get(cache_key, mode=cache_mode)
    if cached is not None:
        return cached

    if head_data is None:
        head_data = capture_head(
            work_frames,
            device=device,
            quality=quality,
            max_width=max_width,
            max_people=1,
            cache_mode=cache_mode,
            masks=masks,
            models_root=models_root,
            on_progress=(lambda f: on_progress(0.55 * f)) if on_progress else None,
            check_interrupted=check_interrupted,
        )

    if body_pose is not None and body_pose.get("frames") and body_engine == "mhr_merge":
        result = build_mhr_merge_data(
            body_pose,
            head_data,
            W,
            H,
            neck_cut=neck_cut,
            identity_mode=identity_mode,
            prior_std=prior_std,
            prior_seed=prior_seed,
            expression_scale=expression_scale,
        )
        GLOBAL_CACHE.put(cache_key, result, mode=cache_mode)
        if on_progress:
            on_progress(1.0)
        return result

    body_model = GNMBodyTorch(device=device, models_root=models_root)
    try:
        if body_pose is None or not body_pose.get("frames"):
            result = build_body_from_head_prior(
                body_model,
                head_data,
                arms_hands=arms_hands,
                identity_mode=identity_mode,
                prior_std=prior_std,
                prior_seed=prior_seed,
                expression_scale=expression_scale,
            )
        else:
            mhr_tracks = extract_mhr_tracks(
                body_pose,
                T,
                W,
                H,
                head_tracks=head_data.tracks,
                head_image_size=head_data.camera.image_size,
            )
            tracks_out: list[GNMTrack] = []
            fx_out = head_data.camera.fx
            for ti, mtr in enumerate(mhr_tracks):
                htr = head_data.tracks[ti] if ti < len(head_data.tracks) else None
                tr, fx_m = fit_body_from_mhr(
                    body_model,
                    mtr,
                    W,
                    H,
                    head_track=htr,
                    head_camera=head_data.camera,
                    fit_steps=fit_steps,
                    arms_hands=arms_hands,
                    identity_mode=identity_mode,
                    prior_std=prior_std,
                    prior_seed=prior_seed + ti,
                    expression_scale=expression_scale,
                    on_progress=(lambda f, idx=ti, n=len(mhr_tracks): on_progress(0.55 + 0.45 * (idx + f) / n)) if on_progress else None,
                    check_interrupted=check_interrupted,
                )
                if ti == 0:
                    fx_out = fx_m
                tracks_out.append(tr)
            K_body = np.array([[fx_out, 0.0, W / 2.0], [0.0, fx_out, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            result = GNMData(
                schema_version=SCHEMA_VERSION,
                variant="gnm_body_v4",
                rotation_frame="bone_aligned",
                num_frames=T,
                camera=GNMCamera(intrinsics=K_body, extrinsics=np.eye(4, dtype=np.float32), image_size=(W, H)),
                tracks=tuple(tracks_out),
                shots=head_data.shots,
                landmark_indices=head_data.landmark_indices,
                connectivity=head_data.connectivity,
                source_key=source_key,
                settings={
                    "quality": quality,
                    "arms_hands": arms_hands,
                    "body_source": "mhr_pose_data",
                    "fit_steps": int(fit_steps),
                },
            )
    finally:
        del body_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    GLOBAL_CACHE.put(cache_key, result, mode=cache_mode)
    if on_progress:
        on_progress(1.0)
    return result
