from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from .body_model import GNMBodyTorch, axis_angle_to_rotmat, rotmat_to_axis_angle
from .head_model import GNMHeadTorch
from .renderer import MeshTopology
from .schema import GNMCamera, GNMData, GNMTrack, SCHEMA_VERSION

ARMS_HANDS_MODES = ("full", "auto", "relaxed")
BODY_ENGINES = ("mhr_merge", "gnm_body")

_BODY_JOINT_PAIRS = (
    (69, "neck", 1.8),
    (5, "left_arm", 2.0),
    (6, "right_arm", 2.0),
    (7, "left_elbow", 2.0),
    (8, "right_elbow", 2.0),
    (62, "left_hand", 2.2),
    (41, "right_hand", 2.2),
    (9, "left_leg", 2.0),
    (10, "right_leg", 2.0),
    (11, "left_knee", 1.8),
    (12, "right_knee", 1.8),
    (13, "left_foot", 1.8),
    (14, "right_foot", 1.8),
)

_HAND_MHR_R = (
    (24, "right_hand_thumb_1"), (23, "right_hand_thumb_2"), (22, "right_hand_thumb_3"), (21, "right_hand_thumb_4"),
    (28, "right_hand_index_1"), (27, "right_hand_index_2"), (26, "right_hand_index_3"), (25, "right_hand_index_4"),
    (32, "right_hand_middle_1"), (31, "right_hand_middle_2"), (30, "right_hand_middle_3"), (29, "right_hand_middle_4"),
    (36, "right_hand_ring_1"), (35, "right_hand_ring_2"), (34, "right_hand_ring_3"), (33, "right_hand_ring_4"),
    (40, "right_hand_pinky_1"), (39, "right_hand_pinky_2"), (38, "right_hand_pinky_3"), (37, "right_hand_pinky_4"),
)
_HAND_MHR_L = (
    (45, "left_hand_thumb_1"), (44, "left_hand_thumb_2"), (43, "left_hand_thumb_3"), (42, "left_hand_thumb_4"),
    (49, "left_hand_index_1"), (48, "left_hand_index_2"), (47, "left_hand_index_3"), (46, "left_hand_index_4"),
    (53, "left_hand_middle_1"), (52, "left_hand_middle_2"), (51, "left_hand_middle_3"), (50, "left_hand_middle_4"),
    (57, "left_hand_ring_1"), (56, "left_hand_ring_2"), (55, "left_hand_ring_3"), (54, "left_hand_ring_4"),
    (61, "left_hand_pinky_1"), (60, "left_hand_pinky_2"), (59, "left_hand_pinky_3"), (58, "left_hand_pinky_4"),
)


def _kabsch_rotmat(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    sc = src - src.mean(0, keepdims=True)
    dc = dst - dst.mean(0, keepdims=True)
    U, _, Vt = np.linalg.svd(sc.T @ dc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def _soft_range(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return F.relu(x - hi).square() + F.relu(lo - x).square()


def _apply_clean_prior_identity(
    id_np: np.ndarray,
    identity_regions: dict[str, np.ndarray],
    prior_std: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    for rname, ridx in identity_regions.items():
        if rname != "skel":
            id_np[ridx] = rng.normal(0.0, float(prior_std), size=len(ridx)).astype(np.float32)
    return id_np


def _compute_arm_hand_visibility(
    kp2d_np: np.ndarray,
    W: int,
    H: int,
    arms_hands: str = "full",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(kp2d_np)
    if arms_hands == "full":
        ones = np.ones(T, dtype=np.float32)
        return ones, ones.copy(), ones.copy(), ones.copy()
    if arms_hands == "relaxed":
        zeros = np.zeros(T, dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy(), zeros.copy()

    def _side(elbow_i: int, wrist_i: int, mcp_i: list[int]) -> tuple[np.ndarray, np.ndarray]:
        palm = [wrist_i, *mcp_i]
        xc = np.median(kp2d_np[:, palm, 0], axis=1)
        yc = np.median(kp2d_np[:, palm, 1], axis=1)
        ex, ey = kp2d_np[:, elbow_i, 0], kp2d_np[:, elbow_i, 1]
        xv = np.clip(np.minimum(xc, W - xc) / max(0.04 * W, 1.0), 0.0, 1.0)
        ytv = np.clip(yc / max(0.03 * H, 1.0), 0.0, 1.0)
        ev = (
            np.clip((H - ey) / max(0.08 * H, 1.0), 0.0, 1.0)
            * np.clip((np.minimum(ex, W - ex) + 0.04 * W) / max(0.08 * W, 1.0), 0.0, 1.0)
        )
        ybv = ev * np.clip((1.02 * H - yc) / max(0.06 * H, 1.0), 0.0, 1.0) + (1.0 - ev) * np.clip((0.91 * H - yc) / max(0.09 * H, 1.0), 0.0, 1.0)
        hv = (xv * ytv * ybv).astype(np.float32)
        if T >= 3:
            pad = np.pad(hv, 1, mode="edge")
            hv = ((pad[:-2] + pad[1:-1] + pad[2:]) / 3.0).astype(np.float32)
        return hv, ev.astype(np.float32)

    rh, re = _side(8, 41, [24, 28, 32, 36, 40])
    lh, le = _side(7, 62, [45, 49, 53, 57, 61])
    return rh, lh, re, le


def head_into_body_camera(
    head_verts: np.ndarray,
    fx_head: float,
    body_verts: np.ndarray,
    fx_body: np.ndarray,
    body_head_mask: np.ndarray | None,
    smooth: int = 5,
    head_face_z: np.ndarray | None = None,
    body_face_z: np.ndarray | None = None,
) -> np.ndarray:
    out = head_verts.astype(np.float32).copy()
    z_scale = fx_body / float(max(fx_head, 1.0))
    out[..., 2] *= z_scale[:, None]
    if head_face_z is not None and body_face_z is not None:
        zb = body_face_z.astype(np.float32)
        zg = np.maximum(head_face_z.astype(np.float32) * z_scale, 1e-4)
    elif body_head_mask is not None and body_head_mask.any():
        zb = body_verts[:, body_head_mask, 2].mean(axis=1)
        zg = np.maximum(out[..., 2].mean(axis=1), 1e-4)
    else:
        return out
    s = zb / zg
    if smooth > 0 and len(s) > 2:
        pad = np.pad(s, smooth, mode="edge")
        s = np.array([np.median(pad[t : t + 2 * smooth + 1]) for t in range(len(s))], dtype=np.float32)
    return out * s[:, None, None]


def _extract_head_anchors(head_verts: np.ndarray, head_model: GNMHeadTorch) -> dict[str, np.ndarray]:
    tv = head_model.template_np

    def pick(gname: str, axis: int, use_max: bool) -> int:
        idx = np.nonzero(head_model.vertex_group_mask(gname))[0]
        return int(idx[np.argmax(tv[idx, axis]) if use_max else np.argmin(tv[idx, axis])])

    return {
        "nose": head_verts[:, pick("nose_region", 2, True)],
        "chin": head_verts[:, pick("chin_region", 1, False)],
        "left_ear": head_verts[:, pick("ears", 0, True)],
        "right_ear": head_verts[:, pick("ears", 0, False)],
        "left_eye": head_verts[:, head_model.vertex_group_mask("left_eye")].mean(axis=1),
        "right_eye": head_verts[:, head_model.vertex_group_mask("right_eye")].mean(axis=1),
    }


def extract_mhr_tracks(
    pose_data: dict[str, Any],
    T: int,
    W: int,
    H: int,
    head_tracks: tuple[GNMTrack, ...] = (),
    head_image_size: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    frames = pose_data.get("frames", [])
    img_sz = pose_data.get("image_size", (H, W))
    Hm, Wm = int(img_sz[0]), int(img_sz[1])
    k_scale = W / float(max(Wm, 1))
    h_sx = W / float(max(head_image_size[0], 1)) if head_image_size is not None else 1.0
    h_sy = H / float(max(head_image_size[1], 1)) if head_image_size is not None else 1.0
    canon = pose_data.get("canonical_colors") or {}
    hmask = np.asarray(canon["head_mask"], dtype=bool) if canon.get("head_mask") is not None else None
    faces = pose_data.get("faces")
    n_verts = int(np.asarray(faces).max()) + 1 if faces is not None else 0
    n_slots = max(1, len(head_tracks))

    tracks: list[dict[str, Any]] = []
    for _ in range(n_slots):
        tracks.append({
            "kp3d": np.zeros((T, 70, 3), dtype=np.float32),
            "kp2d": np.zeros((T, 70, 2), dtype=np.float32),
            "focal": np.full(T, float(max(W, H)), dtype=np.float32),
            "valid": np.zeros(T, dtype=bool),
            "body_verts": np.zeros((T, n_verts, 3), dtype=np.float32) if n_verts > 0 else None,
            "head_mask": hmask,
        })

    for t in range(min(T, len(frames))):
        dets = frames[t] or []
        if not dets:
            continue
        used: set[int] = set()
        for slot in range(n_slots):
            best_di = -1
            if slot < len(head_tracks) and head_tracks[slot].bboxes is not None and head_tracks[slot].valid[t]:
                bb = head_tracks[slot].bboxes[t]
                hc = np.array([0.5 * (bb[0] + bb[2]) * h_sx, 0.5 * (bb[1] + bb[3]) * h_sy], dtype=np.float32)
                best_d = 1e9
                for di, det in enumerate(dets):
                    if di in used or "pred_keypoints_2d" not in det:
                        continue
                    kp2 = np.asarray(det["pred_keypoints_2d"], dtype=np.float32) * k_scale
                    d = float(np.linalg.norm(kp2[0] - hc))
                    if d < best_d:
                        best_d = d
                        best_di = di
            else:
                for di in range(len(dets)):
                    if di not in used and "pred_keypoints_3d" in dets[di]:
                        best_di = di
                        break
            if best_di < 0:
                continue
            used.add(best_di)
            det = dets[best_di]
            cam_t = np.asarray(det.get("pred_cam_t", np.zeros(3)), dtype=np.float32).reshape(3)
            kp3 = np.asarray(det["pred_keypoints_3d"], dtype=np.float32)
            kp2 = np.asarray(det.get("pred_keypoints_2d", np.zeros((70, 2))), dtype=np.float32) * k_scale
            fl = float(np.asarray(det.get("focal_length", max(Wm, Hm))).reshape(-1)[0]) * k_scale
            tracks[slot]["kp3d"][t] = (kp3 + cam_t[None, :])[:70]
            tracks[slot]["kp2d"][t] = kp2[:70]
            tracks[slot]["focal"][t] = fl
            tracks[slot]["valid"][t] = True
            if tracks[slot]["body_verts"] is not None and "pred_vertices" in det:
                bv = np.asarray(det["pred_vertices"], dtype=np.float32).reshape(-1, 3) + cam_t[None, :]
                tracks[slot]["body_verts"][t] = bv[:n_verts]

    for tr in tracks:
        v = tr["valid"]
        if v.any() and not v.all():
            idx = np.flatnonzero(v)
            for t in np.flatnonzero(~v):
                j = idx[int(np.argmin(np.abs(idx - t)))]
                tr["kp3d"][t] = tr["kp3d"][j]
                tr["kp2d"][t] = tr["kp2d"][j]
                tr["focal"][t] = tr["focal"][j]
                if tr["body_verts"] is not None:
                    tr["body_verts"][t] = tr["body_verts"][j]
    return tracks


def fit_body_from_mhr(
    body_model: GNMBodyTorch,
    mhr_track: dict[str, Any],
    W: int,
    H: int,
    *,
    head_track: GNMTrack | None = None,
    head_camera: GNMCamera | None = None,
    fit_steps: int = 80,
    arms_hands: str = "full",
    identity_mode: str = "original",
    prior_std: float = 0.80,
    prior_seed: int = 42,
    expression_scale: float = 1.0,
    on_progress: Callable[[float], None] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> tuple[GNMTrack, float]:
    dev = body_model.device
    kp3d_np = mhr_track["kp3d"].astype(np.float32)
    kp2d_np = mhr_track["kp2d"].astype(np.float32)
    focal_np = mhr_track["focal"].astype(np.float32)
    valid_np = mhr_track["valid"].astype(bool)
    body_verts_np = mhr_track.get("body_verts")
    hmask = mhr_track.get("head_mask")
    T = len(kp3d_np)

    r_hvis_np, l_hvis_np, r_evis_np, l_evis_np = _compute_arm_hand_visibility(kp2d_np, W, H, arms_hands=arms_hands)

    expr_np = np.zeros((T, body_model.expression_dim), dtype=np.float32)
    head_present = np.zeros(T, dtype=bool)
    eye_l_world = np.zeros((T, 3), dtype=np.float32)
    eye_r_world = np.zeros((T, 3), dtype=np.float32)
    head_anchors_np: dict[str, np.ndarray] | None = None

    if head_track is not None:
        Th = min(T, head_track.num_frames)
        eu = min(head_track.expression.shape[1], body_model.expression_dim)
        expr_np[:Th, :eu] = head_track.expression[:Th, :eu] * float(expression_scale)
        head_present[:Th] = head_track.valid[:Th].astype(bool)
        if head_track.rotations.shape[1] >= 4:
            eye_l_world[:Th] = head_track.rotations[:Th, 2]
            eye_r_world[:Th] = head_track.rotations[:Th, 3]
        if body_verts_np is not None and hmask is not None and head_camera is not None and valid_np.any() and head_present[:Th].any():
            head_model = GNMHeadTorch(device=dev)
            try:
                head_verts_cam = head_model.evaluate_cam_vertices(
                    head_track.identity,
                    head_track.expression[:Th],
                    head_track.rotations[:Th],
                    head_track.translation[:Th],
                    head_camera.extrinsics,
                ).numpy()
                fx_head_scaled = head_camera.fx * (W / float(max(head_camera.image_size[0], 1)))
                aligned_head = head_into_body_camera(head_verts_cam, fx_head_scaled, body_verts_np[:Th], focal_np[:Th], hmask)
                head_anchors_np = _extract_head_anchors(aligned_head, head_model)
                non_zero = np.ptp(head_verts_cam, axis=1).max(axis=1) > 1e-6
                head_present[:Th] &= non_zero
            finally:
                del head_model

    jidx = body_model.joint_index
    mhr_idx_list, gnm_j_list, w_list = [], [], []
    for mi, gname, w in _BODY_JOINT_PAIRS:
        mhr_idx_list.append(mi)
        gnm_j_list.append(jidx[gname])
        w_list.append(w)
    for mi, gname in _HAND_MHR_R + _HAND_MHR_L:
        mhr_idx_list.append(mi)
        gnm_j_list.append(jidx[gname])
        w_list.append(0.35)

    r_hand_set = {41, *(mi for mi, _ in _HAND_MHR_R)}
    l_hand_set = {62, *(mi for mi, _ in _HAND_MHR_L)}
    r_hand_pos = [p for p, mi in enumerate(mhr_idx_list) if mi in r_hand_set]
    l_hand_pos = [p for p, mi in enumerate(mhr_idx_list) if mi in l_hand_set]
    r_elbow_pos = mhr_idx_list.index(8)
    l_elbow_pos = mhr_idx_list.index(7)

    four_fingers = ("index", "middle", "ring", "pinky")
    all_fingers = ("thumb", *four_fingers)
    finger_mcp_idx = [jidx[f"{s}_hand_{f}_1"] for s in ("right", "left") for f in four_fingers]
    finger_pip_idx = [jidx[f"{s}_hand_{f}_2"] for s in ("right", "left") for f in four_fingers]
    finger_dip_idx = [jidx[f"{s}_hand_{f}_3"] for s in ("right", "left") for f in four_fingers]
    thumb_1_idx = [jidx["right_hand_thumb_1"], jidx["left_hand_thumb_1"]]
    thumb_2_idx = [jidx["right_hand_thumb_2"], jidx["left_hand_thumb_2"]]
    thumb_3_idx = [jidx["right_hand_thumb_3"], jidx["left_hand_thumb_3"]]
    leaf_tip_idx = [jidx[f"{s}_hand_{f}_4"] for s in ("right", "left") for f in all_fingers]
    r_finger_ctrl_idx = [jidx[f"right_hand_{f}_{k}"] for f in all_fingers for k in (1, 2, 3)]
    l_finger_ctrl_idx = [jidx[f"left_hand_{f}_{k}"] for f in all_fingers for k in (1, 2, 3)]
    elbows_idx = [jidx["right_elbow"], jidx["left_elbow"]]
    wrists_idx = [jidx["right_hand"], jidx["left_hand"]]

    def _hand_geo(pairs: tuple[tuple[int, str], ...], wrist_mhr: int, wrist_gnm: str):
        by_name = {gn: mi for mi, gn in pairs}
        side = "right" if wrist_gnm.startswith("right") else "left"
        gm = [jidx[f"{side}_hand_{f}_1"] for f in all_fingers]
        mm = [by_name[f"{side}_hand_{f}_1"] for f in all_fingers]
        gsp, gsc, msp, msc = [], [], [], []
        for f in all_fingers:
            for k in (1, 2, 3):
                pn, cn = f"{side}_hand_{f}_{k}", f"{side}_hand_{f}_{k + 1}"
                gsp.append(jidx[pn])
                gsc.append(jidx[cn])
                msp.append(by_name[pn])
                msc.append(by_name[cn])
        return jidx[wrist_gnm], wrist_mhr, gm, mm, gsp, gsc, msp, msc

    r_geo = _hand_geo(_HAND_MHR_R, 41, "right_hand")
    l_geo = _hand_geo(_HAND_MHR_L, 62, "left_hand")

    hips_i = jidx["hips"]
    r_arm_j, l_arm_j = jidx["right_arm"], jidx["left_arm"]
    r_elbow_j, l_elbow_j = jidx["right_elbow"], jidx["left_elbow"]
    r_hand_j, l_hand_j = jidx["right_hand"], jidx["left_hand"]
    eye_l_j, eye_r_j = jidx["left_eye"], jidx["right_eye"]
    l_toe_j, r_toe_j = jidx["left_toe_base"], jidx["right_toe_base"]

    with torch.inference_mode(False), torch.enable_grad():
        mhr_idx_t = torch.tensor(mhr_idx_list, dtype=torch.long, device=dev)
        gnm_j_t = torch.tensor(gnm_j_list, dtype=torch.long, device=dev)
        pair_w = torch.tensor(w_list, dtype=torch.float32, device=dev)
        r_hvis_t = torch.from_numpy(r_hvis_np).to(dev)
        l_hvis_t = torch.from_numpy(l_hvis_np).to(dev)
        r_evis_t = torch.from_numpy(r_evis_np).to(dev)
        l_evis_t = torch.from_numpy(l_evis_np).to(dev)

        finger_mcp_t = torch.tensor(finger_mcp_idx, dtype=torch.long, device=dev)
        finger_pip_t = torch.tensor(finger_pip_idx, dtype=torch.long, device=dev)
        finger_dip_t = torch.tensor(finger_dip_idx, dtype=torch.long, device=dev)
        thumb_1_t = torch.tensor(thumb_1_idx, dtype=torch.long, device=dev)
        thumb_2_t = torch.tensor(thumb_2_idx, dtype=torch.long, device=dev)
        thumb_3_t = torch.tensor(thumb_3_idx, dtype=torch.long, device=dev)
        no_twist_t = torch.tensor(finger_mcp_idx + finger_pip_idx + finger_dip_idx + thumb_2_idx + thumb_3_idx, dtype=torch.long, device=dev)
        hinge_no_x_t = torch.tensor(finger_pip_idx + finger_dip_idx, dtype=torch.long, device=dev)
        r_finger_ctrl_t = torch.tensor(r_finger_ctrl_idx, dtype=torch.long, device=dev)
        l_finger_ctrl_t = torch.tensor(l_finger_ctrl_idx, dtype=torch.long, device=dev)
        elbows_t = torch.tensor(elbows_idx, dtype=torch.long, device=dev)
        wrists_t = torch.tensor(wrists_idx, dtype=torch.long, device=dev)

        l_toe_target = torch.from_numpy(0.5 * (kp3d_np[:, 15] + kp3d_np[:, 16])).to(dev)
        r_toe_target = torch.from_numpy(0.5 * (kp3d_np[:, 18] + kp3d_np[:, 19])).to(dev)

        j_tmpl_np = body_model.template_joints.detach().cpu().numpy()
        src_torso = j_tmpl_np[[hips_i, jidx["neck"], l_arm_j, r_arm_j, jidx["left_leg"], jidx["right_leg"]]]
        init_R_world = np.zeros((T, body_model.num_joints, 3), dtype=np.float32)
        init_trans = np.zeros((T, 3), dtype=np.float32)
        for t in range(T):
            hips_t = 0.5 * (kp3d_np[t, 9] + kp3d_np[t, 10])
            dst_torso = np.stack([hips_t, kp3d_np[t, 69], kp3d_np[t, 5], kp3d_np[t, 6], kp3d_np[t, 9], kp3d_np[t, 10]], axis=0)
            R0 = _kabsch_rotmat(src_torso, dst_torso)
            init_R_world[t, hips_i] = rotmat_to_axis_angle(torch.from_numpy(R0.astype(np.float32))).numpy()
            init_trans[t] = hips_t - j_tmpl_np[hips_i]

        init_R_world[:, eye_l_j] = eye_l_world
        init_R_world[:, eye_r_j] = eye_r_world
        init_R_bone = body_model.world_to_bone_rotations(torch.from_numpy(init_R_world).to(dev)).clone()
        init_R_bone[:, r_arm_j, 0] = 0.68 * (1.0 - r_hvis_t)
        init_R_bone[:, l_arm_j, 0] = 0.68 * (1.0 - l_hvis_t)
        init_R_bone[:, leaf_tip_idx, :] = 0.0

        z_skel = torch.zeros(body_model.skeletal_pca_mapping.shape[0], dtype=torch.float32, device=dev, requires_grad=True)
        rot_opt = init_R_bone.detach().clone().requires_grad_(True)
        trans_opt = torch.tensor(init_trans, dtype=torch.float32, device=dev, requires_grad=True)

        eye_mask = torch.zeros((1, body_model.num_joints, 1), dtype=torch.float32, device=dev)
        eye_mask[0, eye_l_j, 0] = 1.0
        eye_mask[0, eye_r_j, 0] = 1.0
        eye_mask[0, leaf_tip_idx, 0] = 1.0
        eye_rot_fixed = init_R_bone.detach().clone()
        relaxed_arm_target = torch.tensor([0.68, 0.0, 0.0], dtype=torch.float32, device=dev)

        kp3d_t = torch.from_numpy(kp3d_np).to(dev)
        kp2d_t = torch.from_numpy(kp2d_np).to(dev)
        focal_t = torch.from_numpy(focal_np).to(dev)
        valid_t = torch.from_numpy(valid_np.astype(np.float32)).to(dev)
        kp3d_sel = kp3d_t.index_select(1, mhr_idx_t)
        kp2d_sel = kp2d_t.index_select(1, mhr_idx_t)
        wh_norm = float(max(W, H))

        pair_w_t = pair_w[None, :] * valid_t[:, None]
        pair_w_t[:, r_hand_pos] *= r_hvis_t[:, None]
        pair_w_t[:, l_hand_pos] *= l_hvis_t[:, None]
        r_es = torch.zeros_like(r_evis_t) if arms_hands == "relaxed" else torch.maximum(r_evis_t, r_hvis_t).clamp_min(0.15 if arms_hands == "full" else 0.25)
        l_es = torch.zeros_like(l_evis_t) if arms_hands == "relaxed" else torch.maximum(l_evis_t, l_hvis_t).clamp_min(0.15 if arms_hands == "full" else 0.25)
        pair_w_t[:, r_elbow_pos] *= r_es
        pair_w_t[:, l_elbow_pos] *= l_es
        pair_w_sum = pair_w_t.sum().clamp_min(1.0)

        in_frame = (
            (kp2d_sel[..., 0] >= -0.05 * W) & (kp2d_sel[..., 0] <= 1.05 * W)
            & (kp2d_sel[..., 1] >= -0.05 * H) & (kp2d_sel[..., 1] <= 1.05 * H)
        ).float()
        w2d = pair_w_t * in_frame
        w2d_sum = w2d.sum().clamp_min(1.0)

        def _prep_hand(geo, hvis_t):
            gw, mw, gm, mm, gsp, gsc, msp, msc = geo
            gm_t = torch.tensor(gm, dtype=torch.long, device=dev)
            mm_t = torch.tensor(mm, dtype=torch.long, device=dev)
            gsp_t = torch.tensor(gsp, dtype=torch.long, device=dev)
            gsc_t = torch.tensor(gsc, dtype=torch.long, device=dev)
            msp_t = torch.tensor(msp, dtype=torch.long, device=dev)
            msc_t = torch.tensor(msc, dtype=torch.long, device=dev)
            tgt_palm = kp3d_t.index_select(1, mm_t) - kp3d_t[:, mw : mw + 1]
            tgt_dir = F.normalize(kp3d_t.index_select(1, msc_t) - kp3d_t.index_select(1, msp_t), dim=-1, eps=1e-6)
            hw = hvis_t * valid_t
            return gw, gm_t, gsp_t, gsc_t, tgt_palm, tgt_dir, hw, hw.sum().clamp_min(1.0), bool((hw > 0).any().item())

        r_hand_tgt = _prep_hand(r_geo, r_hvis_t)
        l_hand_tgt = _prep_hand(l_geo, l_hvis_t)

        cont_1 = None
        cont_1_sum = None
        cont_2 = None
        cont_2_sum = None
        if T > 1:
            hips_all = 0.5 * (kp3d_np[:, 9] + kp3d_np[:, 10])
            jump = np.linalg.norm(hips_all[1:] - hips_all[:-1], axis=-1)
            c1_np = ((jump < 0.35) & valid_np[1:] & valid_np[:-1]).astype(np.float32)
            if c1_np.sum() > 0:
                cont_1 = torch.from_numpy(c1_np).to(dev)
                cont_1_sum = cont_1.sum()
                if T > 2:
                    c2_np = c1_np[1:] * c1_np[:-1]
                    if c2_np.sum() > 0:
                        cont_2 = torch.from_numpy(c2_np).to(dev)
                        cont_2_sum = cont_2.sum()

        relax_specs = [
            (1.0 - hvis_t, arm_j, elbow_j, hand_j, fctrl_t)
            for hvis_t, arm_j, elbow_j, hand_j, fctrl_t in (
                (r_hvis_t, r_arm_j, r_elbow_j, r_hand_j, r_finger_ctrl_t),
                (l_hvis_t, l_arm_j, l_elbow_j, l_hand_j, l_finger_ctrl_t),
            )
            if bool(((1.0 - hvis_t) > 0).any().item())
        ]

        anchor_vert_idx_t = None
        anchor_targets_t = None
        eye_targets_t = None
        head_valid_t = None
        head_valid_sum = None
        expr_t = None
        if head_anchors_np is not None and head_present[: len(head_anchors_np["nose"])].any():
            Th = len(head_anchors_np["nose"])
            names = ("nose", "chin", "left_ear", "right_ear")
            anchor_vert_idx_t = torch.tensor([body_model.anchor_verts[n] for n in names], dtype=torch.long, device=dev)
            anchor_targets_t = torch.from_numpy(np.stack([head_anchors_np[n] for n in names], axis=1).astype(np.float32)).to(dev)
            eye_targets_t = torch.from_numpy(np.stack([head_anchors_np["left_eye"], head_anchors_np["right_eye"]], axis=1).astype(np.float32)).to(dev)
            head_valid_t = torch.from_numpy((head_present[:Th] & valid_np[:Th]).astype(np.float32)).to(dev)
            head_valid_sum = head_valid_t.sum().clamp_min(1.0)
            expr_t = torch.from_numpy(expr_np[:Th]).to(dev)

        skip_reg = {hips_i, eye_l_j, eye_r_j, r_arm_j, l_arm_j, *leaf_tip_idx}
        non_root_idx = [i for i in range(body_model.num_joints) if i not in skip_reg]
        non_root_t = torch.tensor(non_root_idx, dtype=torch.long, device=dev)
        hand_set = {jidx[n] for _, n in _HAND_MHR_R + _HAND_MHR_L}
        pose_w_t = torch.tensor([0.002 if i in hand_set else 0.008 for i in non_root_idx], dtype=torch.float32, device=dev)[None, :, None]

        steps = max(20, int(fit_steps))
        stage2_start = int(0.40 * steps)
        opt = torch.optim.Adam([
            {"params": [rot_opt], "lr": 0.06},
            {"params": [trans_opt], "lr": 0.03},
            {"params": [z_skel], "lr": 0.02},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.005)
        cx, cy = W * 0.5, H * 0.5
        valid_sum = valid_t.sum().clamp_min(1.0)

        for step in range(steps):
            if check_interrupted and (step % 10 == 0):
                check_interrupted()
            opt.zero_grad(set_to_none=True)
            rot_eff = rot_opt * (1.0 - eye_mask) + eye_rot_fixed * eye_mask
            id_fit = torch.zeros(body_model.identity_dim, dtype=torch.float32, device=dev)
            id_fit = id_fit.scatter(0, body_model.skel_idx_t, z_skel @ body_model.skeletal_pca_mapping)

            R_w, t_w, j_bind, r_world = body_model.forward_kinematics(id_fit.unsqueeze(0), rot_eff, trans_opt, bone_aligned=True)
            pred_j = t_w.index_select(1, gnm_j_t)

            loss_3d = (F.smooth_l1_loss(pred_j, kp3d_sel, beta=0.03, reduction="none").mean(dim=-1) * pair_w_t).sum() / pair_w_sum
            loss_toes = (
                (
                    F.smooth_l1_loss(t_w[:, l_toe_j], l_toe_target, beta=0.03, reduction="none").mean(dim=-1)
                    + F.smooth_l1_loss(t_w[:, r_toe_j], r_toe_target, beta=0.03, reduction="none").mean(dim=-1)
                ) * valid_t
            ).sum() / valid_sum

            z_safe = pred_j[..., 2].clamp_min(0.2)
            pred_2d = torch.stack([cx + focal_t[:, None] * pred_j[..., 0] / z_safe, cy + focal_t[:, None] * pred_j[..., 1] / z_safe], dim=-1)
            loss_2d = (F.smooth_l1_loss(pred_2d / wh_norm, kp2d_sel / wh_norm, beta=0.02, reduction="none").mean(dim=-1) * w2d).sum() / w2d_sum

            hand_stage_w = 0.45 if step < stage2_start else 1.35
            loss_palm = torch.zeros((), device=dev)
            loss_fdir = torch.zeros((), device=dev)
            for gw, gm_t, gsp_t, gsc_t, tgt_palm, tgt_dir, hw, hw_sum, has_any in (r_hand_tgt, l_hand_tgt):
                if not has_any:
                    continue
                pred_palm = t_w.index_select(1, gm_t) - t_w[:, gw : gw + 1]
                lp = F.smooth_l1_loss(pred_palm, tgt_palm, beta=0.01, reduction="none").mean(dim=(1, 2))
                loss_palm = loss_palm + (lp * hw).sum() / hw_sum
                pred_dir = F.normalize(t_w.index_select(1, gsc_t) - t_w.index_select(1, gsp_t), dim=-1, eps=1e-6)
                ld = (1.0 - (pred_dir * tgt_dir).sum(dim=-1)).mean(dim=-1)
                loss_fdir = loss_fdir + (ld * hw).sum() / hw_sum

            loss_relax = torch.zeros((), device=dev)
            for rw, arm_j, elbow_j, hand_j, fctrl_t in relax_specs:
                l_arm = ((rot_eff[:, arm_j] - relaxed_arm_target).square().mean(dim=-1) * rw).mean()
                l_eh = (0.5 * (rot_eff[:, elbow_j].square().mean(dim=-1) + rot_eff[:, hand_j].square().mean(dim=-1)) * rw).mean()
                l_fg = (rot_eff.index_select(1, fctrl_t).square().mean(dim=(1, 2)) * rw).mean()
                loss_relax = loss_relax + 1.20 * l_arm + 0.80 * l_eh + 0.30 * l_fg

            r_mcp = rot_eff.index_select(1, finger_mcp_t)
            r_pip = rot_eff.index_select(1, finger_pip_t)
            r_dip = rot_eff.index_select(1, finger_dip_t)
            r_th1 = rot_eff.index_select(1, thumb_1_t)
            r_th2 = rot_eff.index_select(1, thumb_2_t)
            r_th3 = rot_eff.index_select(1, thumb_3_t)
            r_wr = rot_eff.index_select(1, wrists_t)
            loss_anat = (
                6.0 * rot_eff.index_select(1, no_twist_t)[..., 2].square().mean()
                + 5.0 * rot_eff.index_select(1, hinge_no_x_t)[..., 0].square().mean()
                + 4.0 * _soft_range(r_mcp[..., 0], -0.35, 0.35).mean()
                + 4.0 * _soft_range(r_mcp[..., 1], -0.25, 1.55).mean()
                + 4.0 * _soft_range(r_pip[..., 1], -0.05, 1.85).mean()
                + 4.0 * _soft_range(r_dip[..., 1], -0.05, 1.45).mean()
                + 3.0 * (_soft_range(r_th1[..., 0], -0.85, 0.95) + _soft_range(r_th1[..., 1], -0.65, 1.15) + _soft_range(r_th1[..., 2], -0.35, 0.35)).mean()
                + 3.0 * (_soft_range(r_th2[..., 0], -0.45, 0.45) + _soft_range(r_th2[..., 1], -0.25, 1.35)).mean()
                + 3.0 * (_soft_range(r_th3[..., 0], -0.20, 0.20) + _soft_range(r_th3[..., 1], -0.20, 1.45)).mean()
                + 0.8 * rot_eff.index_select(1, elbows_t)[..., 2].square().mean()
                + 2.0 * (_soft_range(r_wr[..., 0], -1.35, 1.35) + _soft_range(r_wr[..., 1], -1.35, 1.35) + _soft_range(r_wr[..., 2], -1.90, 1.90)).mean()
            )

            loss_head = torch.zeros((), device=dev)
            if anchor_vert_idx_t is not None and eye_targets_t is not None and head_valid_t is not None:
                Th = len(head_valid_t)
                pred_eyes = torch.stack([t_w[:Th, eye_l_j], t_w[:Th, eye_r_j]], dim=1)
                le = F.smooth_l1_loss(pred_eyes, eye_targets_t, beta=0.015, reduction="none").mean(dim=(1, 2))
                pred_anc = body_model.skin_subset_from_fk(
                    anchor_vert_idx_t, R_w[:Th], t_w[:Th], r_world[:Th], j_bind[:Th],
                    identity=id_fit.unsqueeze(0), expression=expr_t,
                )
                la = F.smooth_l1_loss(pred_anc, anchor_targets_t, beta=0.015, reduction="none").mean(dim=(1, 2))
                loss_head = ((le + la) * head_valid_t).sum() / head_valid_sum

            loss_skel = 0.008 * (z_skel * z_skel).mean()
            loss_pose = (
                (rot_eff.index_select(1, non_root_t).square() * pose_w_t).mean()
                + 0.008 * (r_hvis_t[:, None] * rot_eff[:, r_arm_j].square()).mean()
                + 0.008 * (l_hvis_t[:, None] * rot_eff[:, l_arm_j].square()).mean()
            )
            loss_temp = torch.zeros((), device=dev)
            if cont_1 is not None:
                vel_r = ((rot_eff[1:] - rot_eff[:-1]).square().mean(dim=(1, 2)) * cont_1).sum() / cont_1_sum
                vel_t = ((trans_opt[1:] - trans_opt[:-1]).square().mean(dim=1) * cont_1).sum() / cont_1_sum
                loss_temp = 0.15 * vel_r + 0.50 * vel_t
                if cont_2 is not None:
                    acc_r = ((rot_eff[2:] - 2 * rot_eff[1:-1] + rot_eff[:-2]).square().mean(dim=(1, 2)) * cont_2).sum() / cont_2_sum
                    loss_temp = loss_temp + 0.08 * acc_r

            loss = (
                4.0 * loss_3d
                + 1.5 * loss_toes
                + 8.0 * loss_2d
                + 5.0 * loss_head
                + hand_stage_w * (2.5 * loss_palm + 0.35 * loss_fdir)
                + loss_relax
                + loss_anat
                + loss_skel
                + loss_pose
                + loss_temp
            )
            loss.backward()
            opt.step()
            sched.step()
            if on_progress and (step % 8 == 0 or step == steps - 1):
                on_progress((step + 1) / steps)

        with torch.no_grad():
            id_final = torch.zeros(body_model.identity_dim, dtype=torch.float32, device=dev)
            id_final[body_model.skel_idx_t] = z_skel.detach() @ body_model.skeletal_pca_mapping
            id_np = id_final.detach().cpu().numpy().astype(np.float32)
            if identity_mode == "clean_prior":
                _apply_clean_prior_identity(id_np, body_model.identity_regions, prior_std, prior_seed)
            rot_final = (rot_opt * (1.0 - eye_mask) + eye_rot_fixed * eye_mask).detach().cpu().numpy().astype(np.float32)
            trans_final = trans_opt.detach().cpu().numpy().astype(np.float32)

    fx_med = float(np.median(focal_np[valid_np])) if valid_np.any() else float(max(W, H))
    track = GNMTrack(
        track_id=head_track.track_id if head_track is not None else 0,
        valid=valid_np,
        identity=id_np,
        expression=expr_np,
        rotations=rot_final,
        translation=trans_final,
        landmarks_2d=head_track.landmarks_2d if head_track is not None else None,
        landmarks_weights=head_track.landmarks_weights if head_track is not None else None,
        bboxes=head_track.bboxes if head_track is not None else None,
    )
    return track, fx_med


def build_body_from_head_prior(
    body_model: GNMBodyTorch,
    head_data: GNMData,
    *,
    arms_hands: str = "relaxed",
    identity_mode: str = "original",
    prior_std: float = 0.80,
    prior_seed: int = 42,
    expression_scale: float = 1.0,
) -> GNMData:
    dev = body_model.device
    head_model = GNMHeadTorch(device=dev)
    jidx = body_model.joint_index
    hips_i = jidx["hips"]
    head_j = jidx["head"]
    neck_j = jidx["neck"]
    r_arm_j, l_arm_j = jidx["right_arm"], jidx["left_arm"]

    body_nose_idx = body_model.anchor_verts["nose"]
    nose_mask_h = head_model.vertex_group_mask("nose_region")
    nose_idx_h = int(np.nonzero(nose_mask_h)[0][np.argmax(head_model.template_np[nose_mask_h, 2])])

    flip_aa = np.array([np.pi, 0.0, 0.0], dtype=np.float32)
    R_hips_t = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32))

    tracks_out: list[GNMTrack] = []
    try:
        for tr in head_data.tracks:
            T = tr.num_frames
            id_np = np.zeros(body_model.identity_dim, dtype=np.float32)
            if identity_mode == "clean_prior":
                _apply_clean_prior_identity(id_np, body_model.identity_regions, prior_std, int(prior_seed) + tr.track_id)

            expr_np = np.zeros((T, body_model.expression_dim), dtype=np.float32)
            eu = min(tr.expression.shape[1], body_model.expression_dim)
            expr_np[:, :eu] = tr.expression[:, :eu] * float(expression_scale)

            R_head_cv = axis_angle_to_rotmat(torch.from_numpy(tr.rotations[:, 0]))
            head_rel_rot = rotmat_to_axis_angle(torch.matmul(R_hips_t.unsqueeze(0), R_head_cv)).numpy()

            r_world = np.zeros((T, body_model.num_joints, 3), dtype=np.float32)
            r_world[:, hips_i] = flip_aa[None, :]
            r_world[:, neck_j] = head_rel_rot * 0.35
            r_world[:, head_j] = head_rel_rot * 0.65
            if tr.rotations.shape[1] >= 4:
                r_world[:, jidx["left_eye"]] = tr.rotations[:, 2]
                r_world[:, jidx["right_eye"]] = tr.rotations[:, 3]

            r_bone = body_model.world_to_bone_rotations(torch.from_numpy(r_world).to(dev)).cpu().numpy().astype(np.float32)
            if arms_hands in ("relaxed", "auto"):
                r_bone[:, r_arm_j, 0] = 0.68
                r_bone[:, l_arm_j, 0] = 0.68

            head_verts = head_model.evaluate_cam_vertices(
                tr.identity, tr.expression, tr.rotations, tr.translation, head_data.camera.extrinsics
            ).numpy()
            nose_cam = head_verts[:, nose_idx_h]

            with torch.no_grad():
                r_b_t = torch.from_numpy(r_bone).to(dev)
                zero_tr = torch.zeros((T, 3), dtype=torch.float32, device=dev)
                R_w, t_w, j_bind, rw = body_model.forward_kinematics(None, r_b_t, zero_tr, bone_aligned=True)
                nose_t = torch.tensor([body_nose_idx], dtype=torch.long, device=dev)
                body_nose_0 = body_model.skin_subset_from_fk(nose_t, R_w, t_w, rw, j_bind)[:, 0].cpu().numpy()
            trans_np = (nose_cam - body_nose_0).astype(np.float32)

            tracks_out.append(
                GNMTrack(
                    track_id=tr.track_id,
                    valid=tr.valid.copy(),
                    identity=id_np,
                    expression=expr_np,
                    rotations=r_bone,
                    translation=trans_np,
                    landmarks_2d=tr.landmarks_2d,
                    landmarks_weights=tr.landmarks_weights,
                    bboxes=tr.bboxes,
                )
            )
    finally:
        del head_model

    return GNMData(
        schema_version=SCHEMA_VERSION,
        variant="gnm_body_v4",
        rotation_frame="bone_aligned",
        num_frames=head_data.num_frames,
        camera=GNMCamera(
            intrinsics=head_data.camera.intrinsics.copy(),
            extrinsics=np.eye(4, dtype=np.float32),
            image_size=head_data.camera.image_size,
        ),
        tracks=tuple(tracks_out),
        shots=head_data.shots,
        landmark_indices=head_data.landmark_indices,
        connectivity=head_data.connectivity,
        source_key=head_data.source_key,
        settings={**head_data.settings, "body_source": "prior_driven", "arms_hands": arms_hands},
    )


def mhr_body_topology(
    pose_data: dict[str, Any],
    drop_head: bool = True,
    neck_cut: float = 1.52,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    faces = np.asarray(pose_data["faces"], dtype=np.int64)
    canon = pose_data.get("canonical_colors") or {}
    pos = np.asarray(canon["positions"], dtype=np.float32) if canon.get("positions") is not None else None
    hmask = np.asarray(canon["head_mask"], dtype=bool) if canon.get("head_mask") is not None else None
    n = int(faces.max()) + 1
    has_pos = pos is not None and len(pos) == n
    if drop_head and hmask is not None:
        cut_mask = hmask & (pos[:, 1] > float(neck_cut)) if has_pos else hmask
        faces = faces[~cut_mask[faces].any(axis=1)]
    template = pos if has_pos else np.zeros((n, 3), dtype=np.float32)
    return faces.astype(np.int32), template, hmask


def unified_mhr_head_topology(
    body_faces: np.ndarray,
    body_template: np.ndarray,
    head_topo: MeshTopology,
    head_tri_ids: np.ndarray,
) -> MeshTopology:
    vm = len(body_template)
    tris = np.concatenate([body_faces.astype(np.int64), head_topo.triangles[head_tri_ids] + vm], axis=0)
    template = np.concatenate([body_template.astype(np.float32), head_topo.template], axis=0)
    groups = {n: np.concatenate([np.zeros(vm, dtype=bool), g]) for n, g in head_topo.groups.items()}
    uvs = udims = None
    if head_topo.triangle_uvs is not None and head_topo.triangle_udims is not None:
        nb = len(body_faces)
        uvs = np.concatenate([np.zeros((nb, 3, 2), dtype=np.float32), head_topo.triangle_uvs[head_tri_ids]], axis=0)
        udims = np.concatenate([np.zeros(nb, dtype=np.int32), head_topo.triangle_udims[head_tri_ids]], axis=0)
    return MeshTopology(triangles=tris, template=template, groups=groups, triangle_uvs=uvs, triangle_udims=udims)


def build_mhr_merge_data(
    pose_data: dict[str, Any],
    head_data: GNMData,
    W: int,
    H: int,
    *,
    neck_cut: float = 1.52,
    identity_mode: str = "original",
    prior_std: float = 0.80,
    prior_seed: int = 42,
    expression_scale: float = 1.0,
) -> GNMData:
    T = head_data.num_frames
    mhr_tracks = extract_mhr_tracks(
        pose_data,
        T,
        W,
        H,
        head_tracks=head_data.tracks,
        head_image_size=head_data.camera.image_size,
    )
    body_faces, body_template, hmask = mhr_body_topology(pose_data, drop_head=True, neck_cut=neck_cut)
    head_fx_scaled = float(head_data.camera.fx) * (W / float(max(head_data.camera.image_size[0], 1)))

    tracks_out: list[GNMTrack] = []
    fx_ref = float(max(W, H))
    for ti, mtr in enumerate(mhr_tracks):
        bverts = mtr.get("body_verts")
        if bverts is None:
            continue
        focal = mtr["focal"].astype(np.float32)
        bvalid = mtr["valid"].astype(bool)
        if ti == 0 and bvalid.any():
            fx_ref = float(np.median(focal[bvalid]))

        htr = head_data.tracks[ti] if ti < len(head_data.tracks) else None
        if htr is not None:
            id_np = htr.identity.astype(np.float32).copy()
            if identity_mode == "clean_prior":
                rng = np.random.default_rng(int(prior_seed) + ti)
                id_np = rng.normal(0.0, float(prior_std), size=id_np.shape).astype(np.float32)
            expr_np = htr.expression.astype(np.float32) * float(expression_scale)
            rot_np = htr.rotations.astype(np.float32).copy()
            trans_np = htr.translation.astype(np.float32).copy()
            hvalid = htr.valid.astype(bool).copy()
            lm2d = htr.landmarks_2d
            lmw = htr.landmarks_weights
            bboxes = htr.bboxes
            tid = htr.track_id
        else:
            id_np = np.zeros(253, dtype=np.float32)
            expr_np = np.zeros((T, 383), dtype=np.float32)
            rot_np = np.zeros((T, 4, 3), dtype=np.float32)
            trans_np = np.zeros((T, 3), dtype=np.float32)
            hvalid = np.zeros(T, dtype=bool)
            lm2d = lmw = bboxes = None
            tid = ti

        body_params: dict[str, np.ndarray] = {
            "verts": bverts.astype(np.float16),
            "faces": body_faces,
            "template": body_template,
            "focal": focal,
            "face_z": mtr["kp3d"][:, :3, 2].mean(axis=1).astype(np.float32),
            "head_fx": np.array([head_fx_scaled], dtype=np.float32),
            "head_valid": hvalid,
            "extrinsics": head_data.camera.extrinsics.astype(np.float32),
        }
        if hmask is not None:
            body_params["head_mask"] = hmask.astype(bool)

        tracks_out.append(
            GNMTrack(
                track_id=tid,
                valid=bvalid,
                identity=id_np,
                expression=expr_np,
                rotations=rot_np,
                translation=trans_np,
                landmarks_2d=lm2d,
                landmarks_weights=lmw,
                bboxes=bboxes,
                body_params=body_params,
            )
        )

    K_body = np.array([[fx_ref, 0.0, W / 2.0], [0.0, fx_ref, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return GNMData(
        schema_version=SCHEMA_VERSION,
        variant="mhr_merge_v4",
        rotation_frame="world_aligned",
        num_frames=T,
        camera=GNMCamera(intrinsics=K_body, extrinsics=np.eye(4, dtype=np.float32), image_size=(W, H)),
        tracks=tuple(tracks_out),
        shots=head_data.shots,
        landmark_indices=head_data.landmark_indices,
        connectivity=head_data.connectivity,
        source_key=head_data.source_key,
        settings={
            **head_data.settings,
            "body_source": "mhr_merge",
            "body_engine": "mhr_merge",
            "neck_cut": float(neck_cut),
        },
    )
