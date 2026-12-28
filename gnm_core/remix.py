from __future__ import annotations

import numpy as np
from scipy.spatial import transform as scipy_transform

from .schema import GNMCamera, GNMData, GNMTrack, SCHEMA_VERSION

IDENTITY_MODES = ("original", "from_target", "clean_prior")
POSE_MODES = ("relative", "absolute", "blend", "off")
TRANSFER_MODES = ("blend", "absolute", "relative", "reference")
_HEAD_PIVOT_OFFSET = np.array([0.0, 0.12052, 0.07354], dtype=np.float32)


def _rotvec_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra = scipy_transform.Rotation.from_rotvec(a.reshape(-1, 3))
    rb = scipy_transform.Rotation.from_rotvec(b.reshape(-1, 3))
    return (ra * rb).as_rotvec().reshape(a.shape).astype(np.float32)


def _rotvec_inv(a: np.ndarray) -> np.ndarray:
    return (-np.asarray(a, dtype=np.float32)).copy()


def _rotvec_slerp_blend(a: np.ndarray, b: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    ra = scipy_transform.Rotation.from_rotvec(a)
    rb = scipy_transform.Rotation.from_rotvec(b)
    rel = (ra.inv() * rb).as_rotvec()
    w = np.clip(alpha, 0.0, 1.0).astype(np.float32)[:, None]
    return (ra * scipy_transform.Rotation.from_rotvec(rel * w)).as_rotvec().astype(np.float32)


def _blend_curve(T: int, blend_frames: int) -> np.ndarray:
    if blend_frames <= 0 or T <= 1:
        return np.ones(T, dtype=np.float32)
    n = min(T, int(blend_frames))
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32)))
    out = np.ones(T, dtype=np.float32)
    out[:n] = ramp
    return out


def _transfer_linear(drv: np.ndarray, ref_0: np.ndarray, mode: str, ref_f: int, blend_frames: int) -> np.ndarray:
    T = drv.shape[0]
    eff = "absolute" if (T <= 1 and mode in ("relative", "blend")) else mode
    if eff == "reference":
        return np.repeat(ref_0[None], T, axis=0)
    if eff == "absolute":
        return drv.copy()
    if eff == "relative":
        return ref_0[None] + (drv - drv[ref_f : ref_f + 1])
    alpha = _blend_curve(T, blend_frames)[:, None]
    return ref_0[None] * (1.0 - alpha) + drv * alpha


def remix_gnm_data(
    motion_data: GNMData,
    *,
    target_data: GNMData | None = None,
    identity_mode: str = "original",
    expression_scale: float = 1.0,
    pose_mode: str = "relative",
    expression_mode: str = "blend",
    gaze_mode: str = "blend",
    blend_frames: int = 8,
    translation_scale: float = 1.0,
    tongue_scale: float = 1.0,
    prior_std: float = 1.0,
    seed: int = 0,
    reference_frame: int = 0,
    motion_person: int = 0,
    target_person: int = 0,
) -> GNMData:
    if not motion_data.tracks:
        return motion_data

    T = motion_data.num_frames
    m_idx = max(0, min(int(motion_person), len(motion_data.tracks) - 1))
    m_tr = motion_data.tracks[m_idx]
    ref_f = max(0, min(int(reference_frame), T - 1))

    t_tr: GNMTrack | None = None
    if target_data is not None and target_data.tracks:
        t_idx = max(0, min(int(target_person), len(target_data.tracks) - 1))
        t_tr = target_data.tracks[t_idx]

    if identity_mode == "clean_prior":
        rng = np.random.default_rng(int(seed))
        new_id = rng.normal(0.0, float(prior_std), size=m_tr.identity.shape).astype(np.float32)
    elif identity_mode == "from_target" and t_tr is not None:
        if t_tr.identity.shape != m_tr.identity.shape:
            raise ValueError(
                f"Cannot transfer identity across incompatible variants ({t_tr.identity.shape} vs {m_tr.identity.shape})."
            )
        new_id = t_tr.identity.astype(np.float32).copy()
    else:
        new_id = m_tr.identity.astype(np.float32).copy()

    drv_expr = m_tr.expression.astype(np.float32)
    new_expr = (
        _transfer_linear(drv_expr, t_tr.expression[0].astype(np.float32), expression_mode, ref_f, blend_frames)
        if t_tr is not None
        else drv_expr.copy()
    )

    if float(expression_scale) != 1.0:
        new_expr = new_expr * np.float32(expression_scale)
    if float(tongue_scale) != 1.0 and new_expr.shape[-1] >= 383:
        new_expr[:, 350:382] = new_expr[:, 350:382] * np.float32(tongue_scale)

    new_rots = m_tr.rotations.astype(np.float32).copy()
    new_trans = m_tr.translation.astype(np.float32).copy()
    out_cam = motion_data.camera

    if t_tr is not None:
        assert target_data is not None
        out_cam = GNMCamera(
            intrinsics=target_data.camera.intrinsics.copy(),
            extrinsics=target_data.camera.extrinsics.copy(),
            image_size=target_data.camera.image_size,
        )
        t_rot0 = t_tr.rotations[0].astype(np.float32)
        t_trans0 = t_tr.translation[0].astype(np.float32)

        eff_pose_mode = "absolute" if (T <= 1 and pose_mode in ("relative", "blend")) else pose_mode
        for j in range(min(2, new_rots.shape[1])):
            drv_j = m_tr.rotations[:, j, :].astype(np.float32)
            ref_j = np.repeat(t_rot0[j : j + 1], T, axis=0)
            if eff_pose_mode == "off":
                new_rots[:, j, :] = ref_j
            elif eff_pose_mode == "absolute":
                new_rots[:, j, :] = drv_j
            elif eff_pose_mode == "blend":
                new_rots[:, j, :] = _rotvec_slerp_blend(ref_j, drv_j, _blend_curve(T, blend_frames))
            else:
                delta = _rotvec_mul(drv_j, _rotvec_inv(np.repeat(drv_j[ref_f : ref_f + 1], T, axis=0)))
                new_rots[:, j, :] = _rotvec_mul(delta, ref_j)

        for j in range(2, min(4, new_rots.shape[1])):
            new_rots[:, j, :] = _transfer_linear(
                m_tr.rotations[:, j, :].astype(np.float32), t_rot0[j], gaze_mode, ref_f, blend_frames
            )

        R_old = scipy_transform.Rotation.from_rotvec(t_rot0[0]).as_matrix().astype(np.float32)
        R_new = scipy_transform.Rotation.from_rotvec(new_rots[:, 0, :]).as_matrix().astype(np.float32)
        pivot_comp = (R_old @ _HEAD_PIVOT_OFFSET)[None] - np.einsum("tij,j->ti", R_new, _HEAD_PIVOT_OFFSET)
        drv_dt = m_tr.translation.astype(np.float32) - m_tr.translation[ref_f : ref_f + 1].astype(np.float32)
        z_ratio = float(t_trans0[2]) / max(1e-4, float(m_tr.translation[ref_f, 2]))
        new_trans = t_trans0[None] + pivot_comp + drv_dt * np.float32(translation_scale * z_ratio)

    keep_lm = t_tr is None
    new_track = GNMTrack(
        track_id=0,
        valid=m_tr.valid.copy(),
        identity=new_id,
        expression=new_expr,
        rotations=new_rots,
        translation=new_trans,
        landmarks_2d=m_tr.landmarks_2d.copy() if (keep_lm and m_tr.landmarks_2d is not None) else None,
        landmarks_weights=m_tr.landmarks_weights.copy() if (keep_lm and m_tr.landmarks_weights is not None) else None,
        bboxes=m_tr.bboxes.copy() if m_tr.bboxes is not None else None,
        body_params=m_tr.body_params,
    )

    return GNMData(
        schema_version=SCHEMA_VERSION,
        variant=motion_data.variant,
        rotation_frame=motion_data.rotation_frame,
        num_frames=T,
        camera=out_cam,
        tracks=(new_track,),
        shots=motion_data.shots,
        landmark_indices=motion_data.landmark_indices,
        connectivity=motion_data.connectivity,
        source_key=f"remix_{motion_data.source_key}",
        settings={
            **motion_data.settings,
            "identity_mode": identity_mode,
            "pose_mode": pose_mode,
            "expression_scale": float(expression_scale),
        },
    )
