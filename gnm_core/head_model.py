from __future__ import annotations

import concurrent.futures as futures
import math
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy import spatial
from scipy.spatial import transform as scipy_transform
import torch
import torch.nn as nn

from .models import ensure_asset

_DATA_DIR = Path(__file__).resolve().parent / "data"

_LIP_EDGE_LOOPS = np.array(
    [
        [10701, 10699, 10697, 10694, 10695, 11884, 11912, 11856],
        [10700, 10698, 10696, 10693, 10692, 11885, 11913, 11857],
        [10714, 10793, 10794, 10738, 10737, 11887, 11915, 11859],
        [10715, 10792, 10795, 10740, 10741, 11888, 11916, 11860],
        [10716, 10790, 10796, 10744, 10743, 11890, 11918, 11862],
        [10717, 10791, 10797, 10746, 10747, 11892, 11920, 11864],
        [10720, 10799, 10798, 10750, 10749, 11894, 11922, 11866],
        [10719, 10800, 10802, 10767, 10768, 11906, 11934, 11878],
        [10718, 10801, 10803, 10765, 10764, 11904, 11932, 11876],
        [10733, 10806, 10805, 10762, 10761, 11902, 11930, 11874],
        [10732, 10807, 10804, 10758, 10759, 11900, 11928, 11872],
        [10731, 10779, 10777, 10752, 10753, 11897, 11924, 11868],
        [10734, 10778, 10776, 10755, 10754, 11896, 11925, 11869],
        [10711, 10710, 10709, 10708, 10707, 11880, 11908, 11852],
        [12276, 12272, 12285, 12282, 12275, 12277, 12278, 12348],
        [4583, 4582, 4581, 4580, 4579, 5752, 5780, 5724],
        [4606, 4650, 4648, 4627, 4626, 5768, 5797, 5741],
        [4603, 4651, 4649, 4624, 4625, 5769, 5796, 5740],
        [4604, 4679, 4676, 4630, 4631, 5772, 5800, 5744],
        [4605, 4678, 4677, 4634, 4633, 5774, 5802, 5746],
        [4590, 4673, 4675, 4637, 4636, 5776, 5804, 5748],
        [4591, 4672, 4674, 4639, 4640, 5778, 5806, 5750],
        [4592, 4671, 4670, 4622, 4621, 5766, 5794, 5738],
        [4589, 4663, 4669, 4618, 4619, 5764, 5792, 5736],
        [4588, 4662, 4668, 4616, 4615, 5762, 5790, 5734],
        [4587, 4664, 4667, 4612, 4613, 5760, 5788, 5732],
        [4586, 4665, 4666, 4610, 4609, 5759, 5787, 5731],
        [4572, 4570, 4568, 4565, 4564, 5757, 5785, 5729],
        [4573, 4571, 4569, 4566, 4567, 5756, 5784, 5728],
        [5155, 5156, 5157, 5158, 4608, 5754, 5783, 5727],
        [4602, 4699, 4693, 4653, 4607, 5755, 5782, 5726],
        [4597, 4696, 4694, 4652, 4611, 5758, 5786, 5730],
        [4596, 4695, 4698, 4654, 4614, 5761, 5789, 5733],
        [4601, 4697, 4680, 4655, 4617, 5763, 5791, 5735],
        [4600, 4682, 4681, 4656, 4620, 5765, 5793, 5737],
        [4599, 4683, 4684, 4657, 4623, 5767, 5795, 5739],
        [4598, 4685, 4686, 4658, 4641, 5779, 5807, 5751],
        [4595, 4687, 4688, 4659, 4638, 5777, 5805, 5749],
        [4594, 4690, 4689, 4660, 4635, 5775, 5803, 5747],
        [4593, 4691, 4692, 4661, 4632, 5773, 5801, 5745],
        [4585, 4643, 4645, 4647, 4628, 5770, 5799, 5743],
        [4584, 4642, 4644, 4646, 4629, 5771, 5798, 5742],
        [4574, 4575, 4576, 4577, 4578, 5753, 5781, 5725],
        [12270, 12284, 12271, 12280, 12281, 12265, 12264, 12347],
        [10702, 10703, 10704, 10705, 10706, 11881, 11909, 11853],
        [10712, 10770, 10772, 10774, 10757, 11899, 11926, 11870],
        [10713, 10771, 10773, 10775, 10756, 11898, 11927, 11871],
        [10721, 10819, 10820, 10789, 10760, 11901, 11929, 11873],
        [10722, 10818, 10817, 10788, 10763, 11903, 11931, 11875],
        [10723, 10815, 10816, 10787, 10766, 11905, 11933, 11877],
        [10726, 10813, 10814, 10786, 10769, 11907, 11935, 11879],
        [10727, 10811, 10812, 10785, 10751, 11895, 11923, 11867],
        [10728, 10810, 10809, 10784, 10748, 11893, 11921, 11865],
        [10729, 10825, 10808, 10783, 10745, 11891, 11919, 11863],
        [10724, 10823, 10826, 10782, 10742, 11889, 11917, 11861],
        [10725, 10824, 10822, 10780, 10739, 11886, 11914, 11858],
        [10730, 10827, 10821, 10781, 10735, 11883, 11910, 11854],
        [11283, 11284, 11285, 11286, 10736, 11882, 11911, 11855],
    ],
    dtype=np.int32,
).T
_HALF_LIP_W = _LIP_EDGE_LOOPS.shape[1] // 2
_UPPER_LIP_GRID = _LIP_EDGE_LOOPS[:, :_HALF_LIP_W][1:-2, 5:-5]
_LOWER_LIP_GRID = _LIP_EDGE_LOOPS[:, _HALF_LIP_W:][1:-2, 5:-5]
_SCLERA_SIDE_INDICES = {"left": (17094, 17067), "right": (17480, 17453)}
_CORNEAL_APEX_INDEX = {"left": 17303, "right": 17689}
_LIMBUS_POINT_INDEX = {"left": 17179, "right": 17565}
_UDIM_TILE_REGIONS = (
    (1001, ("skin",)),
    (1002, ("left_eye", "&eye_interiors")),
    (1003, ("left_eye", "&eye_exteriors")),
    (1004, ("right_eye", "&eye_interiors")),
    (1005, ("right_eye", "&eye_exteriors")),
    (1006, ("upper_teeth_and_gums", "lower_teeth_and_gums")),
    (1007, ("tongue",)),
)

QUALITY_PRESETS: dict[str, dict] = {
    "fast": {"landmark_preset": "small", "gmr_mode": "off", "cal_steps": 80, "temp_steps": 100, "anatomical": False},
    "balanced": {"landmark_preset": "large", "gmr_mode": "off", "cal_steps": 100, "temp_steps": 140, "anatomical": True},
    "best": {"landmark_preset": "large", "gmr_mode": "per_frame", "cal_steps": 160, "temp_steps": 280, "anatomical": True},
}


def axis_angle_to_rotmat(aa: torch.Tensor) -> torch.Tensor:
    x, y, z = aa[..., 0], aa[..., 1], aa[..., 2]
    sq = x * x + y * y + z * z
    small = sq < 1e-8
    safe_sq = torch.where(small, torch.ones_like(sq), sq)
    theta = torch.sqrt(safe_sq)
    c1 = torch.where(small, 1.0 - sq / 6.0, torch.sin(theta) / theta)
    c2 = torch.where(small, 0.5 - sq / 24.0, (1.0 - torch.cos(theta)) / safe_sq)
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(K)
    return eye + c1[..., None, None] * K + c2[..., None, None] * (K @ K)


def _safe_div(num: torch.Tensor, den: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return num / (den + eps * torch.where(den < 0, -1.0, 1.0))


def _safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=dim, keepdim=keepdim).clamp_min(eps))


def _safe_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return torch.nn.functional.normalize(x, p=2, dim=dim, eps=eps)


def _vertex_normals_subset(vertices: torch.Tensor, tri_i0: torch.Tensor, tri_i1: torch.Tensor, tri_i2: torch.Tensor, tri_flat: torch.Tensor, n_verts: int, fb: torch.Tensor) -> torch.Tensor:
    v0 = vertices.index_select(-2, tri_i0)
    v1 = vertices.index_select(-2, tri_i1)
    v2 = vertices.index_select(-2, tri_i2)
    fn = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)
    bshape = vertices.shape[:-2]
    vnorm = torch.zeros((*bshape, n_verts, 3), dtype=vertices.dtype, device=vertices.device)
    vnorm.index_add_(-2, tri_flat, torch.cat((fn, fn, fn), dim=-2))
    norms = _safe_norm(vnorm, -1, True, 1e-12)
    return torch.where(norms <= 1e-12, fb.expand_as(vnorm), vnorm / norms.clamp_min(1e-12))


class GNMHeadTorch(nn.Module):
    def __init__(self, npz_path: str | Path | None = None, device: str | torch.device = "cuda", models_root: str | Path | None = None):
        super().__init__()
        self.device_obj = torch.device(device)
        path = Path(npz_path) if npz_path is not None else ensure_asset("gnm_head", models_root)
        with np.load(str(path), allow_pickle=False) as d:
            self.expression_names = [str(x) for x in d["expression_names"]]
            self.identity_names = [str(x) for x in d["identity_names"]]
            self.joint_names = [str(x) for x in d["joint_names"]]
            self.parents = [int(p) for p in d["joint_parent_indices"]]
            self.mesh_component_names = [str(x) for x in d["mesh_component_names"]] if "mesh_component_names" in d.files else []
            self.triangle_uvs_np = np.asarray(d["triangle_uvs"], dtype=np.float32) if "triangle_uvs" in d.files else None
            self.triangles_np = np.asarray(d["triangles"], dtype=np.int32)
            self.template_np = np.asarray(d["template_vertex_positions"], dtype=np.float32)
            self.id_basis_np = np.asarray(d["vertex_identity_basis"], dtype=np.float32)
            self.expr_basis_np = np.asarray(d["expression_basis"], dtype=np.float32)
            base_names = [str(x) for x in d["vertex_group_names"]]
            base_groups = np.asarray(d["vertex_groups"], dtype=np.float32)
            joint_template_np = np.asarray(d["template_joint_positions"], dtype=np.float32)
            joint_id_basis_np = np.asarray(d["joint_identity_basis"], dtype=np.float32)
            skinning_weights_np = np.asarray(d["skinning_weights"], dtype=np.float32)
            pcr_np = np.asarray(d["pose_correctives_regressor"], dtype=np.float32) if "pose_correctives_regressor" in d.files else None

        n_verts = self.template_np.shape[0]
        group_map = {name: base_groups[i] for i, name in enumerate(base_names)}
        group_order = list(base_names)
        extra_path = _DATA_DIR / "fitter_vertex_groups_v4_head.npz"
        if extra_path.exists():
            with np.load(str(extra_path), allow_pickle=False) as ex:
                for name in ex.files:
                    if name not in group_map:
                        arr = np.zeros(n_verts, dtype=np.float32)
                        arr[np.asarray(ex[name], dtype=np.int64)] = 1.0
                        group_map[name] = arr
                        group_order.append(name)

        self.vertex_group_names = group_order
        self._group_map = group_map

        dev = self.device_obj
        with torch.inference_mode(False):
            self.register_buffer("template", torch.from_numpy(self.template_np).to(dev))
            self.register_buffer("id_basis_flat", torch.from_numpy(self.id_basis_np.reshape(self.id_basis_np.shape[0], -1)).to(dev))
            self.register_buffer("expr_basis_flat", torch.from_numpy(self.expr_basis_np.reshape(self.expr_basis_np.shape[0], -1)).to(dev))
            self.register_buffer("joint_template", torch.from_numpy(joint_template_np).to(dev))
            self.register_buffer("joint_id_basis_flat", torch.from_numpy(joint_id_basis_np.reshape(joint_id_basis_np.shape[0], -1)).to(dev))
            self.register_buffer("skinning_weights", torch.from_numpy(skinning_weights_np).to(dev))
            pcr_t = torch.from_numpy(pcr_np).to(dev) if (pcr_np is not None and pcr_np.size > 0) else None
            self.register_buffer("pose_correctives", pcr_t)
            self.register_buffer("eye3", torch.eye(3, dtype=torch.float32, device=dev))
            self.register_buffer("eye4_bot", torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=dev))

        self.num_vertices = n_verts
        self.identity_dim = self.id_basis_np.shape[0]
        self.expression_dim = self.expr_basis_np.shape[0]
        self.num_joints = len(self.parents)

    def vertex_group_mask(self, *names: str) -> np.ndarray:
        mask = np.zeros(self.num_vertices, dtype=bool)
        for raw in names:
            if raw.startswith("&"):
                mask &= self._group_map[raw[1:]] > 0.0
            else:
                mask |= self._group_map[raw.lstrip("|")] > 0.0
        return mask

    def vertex_group_indices(self, *names: str) -> np.ndarray:
        return np.flatnonzero(self.vertex_group_mask(*names)).astype(np.int32)

    def triangle_udim_tiles(self) -> np.ndarray:
        faces = self.triangles_np
        tiles = np.zeros(faces.shape[0], dtype=np.int32)
        defined = set(self.vertex_group_names)
        for tile_id, groups in _UDIM_TILE_REGIONS:
            if not all(g.lstrip("|&-~") in defined for g in groups):
                continue
            mask = self.vertex_group_mask(*groups)
            tiles[np.where(np.all(mask[faces], axis=-1))[0]] = tile_id
        return tiles

    def groups_bool_dict(self) -> dict[str, np.ndarray]:
        return {name: (self._group_map[name] > 0.0) for name in self.vertex_group_names}

    def joint_positions_bind_pose(self, identity: torch.Tensor) -> torch.Tensor:
        j_delta = (identity @ self.joint_id_basis_flat).reshape(*identity.shape[:-1], self.num_joints, 3)
        return self.joint_template + j_delta

    def forward(self, identity: torch.Tensor, expression: torch.Tensor, rotations: torch.Tensor, translation: torch.Tensor):
        B = expression.shape[0]
        V = self.num_vertices
        expr_delta = (expression @ self.expr_basis_flat).reshape(B, V, 3)
        if identity.shape[0] == 1 and B > 1:
            id_verts = self.template + (identity[0] @ self.id_basis_flat).reshape(V, 3)
            just_expr = id_verts.unsqueeze(0) + expr_delta
            bind_joints = self.joint_positions_bind_pose(identity[0]).unsqueeze(0).expand(B, -1, -1)
        else:
            id_verts = self.template + (identity @ self.id_basis_flat).reshape(B, V, 3)
            just_expr = id_verts + expr_delta
            bind_joints = self.joint_positions_bind_pose(identity)

        Rm = axis_angle_to_rotmat(rotations)
        v_posed = just_expr
        if self.pose_correctives is not None:
            feats = (Rm - self.eye3).reshape(B, -1)
            v_posed = just_expr + (feats @ self.pose_correctives).reshape(B, V, 3)

        world_t = []
        bot = self.eye4_bot.view(1, 1, 4).expand(B, 1, 4)
        for j in range(self.num_joints):
            p = self.parents[j]
            tj = bind_joints[:, j] + translation if p < 0 else bind_joints[:, j] - bind_joints[:, p]
            Tj = torch.cat([torch.cat([Rm[:, j], tj.unsqueeze(-1)], dim=-1), bot], dim=-2)
            world_t.append(Tj if p < 0 else world_t[p] @ Tj)
        joint_transforms = torch.stack(world_t, dim=1)

        Rw = joint_transforms[..., :3, :3]
        tw = joint_transforms[..., :3, 3]
        tb = tw - torch.matmul(Rw, bind_joints.unsqueeze(-1)).squeeze(-1)
        wT = self.skinning_weights.T
        Rv = torch.matmul(wT, Rw.reshape(B, self.num_joints, 9)).reshape(B, V, 3, 3)
        tv = torch.matmul(wT, tb)
        vertices = torch.matmul(Rv, v_posed.unsqueeze(-1)).squeeze(-1) + tv
        return vertices, joint_transforms, just_expr

    def evaluate_cam_vertices(
        self,
        identity: np.ndarray,
        expression: np.ndarray,
        rotations: np.ndarray,
        translation: np.ndarray,
        extrinsics: np.ndarray | None = None,
        batch: int = 64,
    ) -> torch.Tensor:
        dev = self.device_obj
        T = expression.shape[0]
        out = torch.empty((T, self.num_vertices, 3), dtype=torch.float32)
        id_t = torch.from_numpy(np.asarray(identity, np.float32).reshape(1, -1)).to(dev)
        R = torch.from_numpy(np.asarray(extrinsics[:3, :3], np.float32)).to(dev) if extrinsics is not None else None
        tr = torch.from_numpy(np.asarray(extrinsics[:3, 3], np.float32)).to(dev) if extrinsics is not None else None
        for s in range(0, T, batch):
            e = min(T, s + batch)
            ex = torch.from_numpy(np.asarray(expression[s:e], np.float32)).to(dev)
            ro = torch.from_numpy(np.asarray(rotations[s:e], np.float32)).to(dev)
            tl = torch.from_numpy(np.asarray(translation[s:e], np.float32)).to(dev)
            v, _, _ = self.forward(id_t, ex, ro, tl)
            if R is not None and tr is not None:
                v = v @ R.T + tr
            out[s:e] = v.detach().cpu()
        return out


def _pnp_one(lm_2d: np.ndarray, weights: np.ndarray, lm_3d: np.ndarray, K: np.ndarray, width: float, height: float):
    valid = (weights > 0.0) & (lm_2d[:, 0] >= 0.0) & (lm_2d[:, 0] < width) & (lm_2d[:, 1] >= 0.0) & (lm_2d[:, 1] < height)
    if np.count_nonzero(valid) < 4:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    try:
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            lm_3d[valid].astype(np.float64),
            lm_2d[valid].astype(np.float64),
            K.astype(np.float64),
            np.zeros((4, 1), dtype=np.float64),
            iterationsCount=100,
            reprojectionError=8.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if not ok:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    return True, cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def solve_pnp_sequence(
    head: GNMHeadTorch,
    identity: np.ndarray,
    expression: np.ndarray,
    rotations: np.ndarray,
    landmarks_2d: np.ndarray,
    landmarks_weights: np.ndarray,
    landmark_indices: np.ndarray,
    image_size: tuple[int, int],
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    T = landmarks_2d.shape[0]
    W, H = float(image_size[0]), float(image_size[1])
    dev = head.device_obj
    id_t = torch.from_numpy(np.asarray(identity, np.float32).reshape(1, -1)).to(dev)
    bind_j0 = head.joint_positions_bind_pose(id_t)[0, 0].detach().cpu().numpy().astype(np.float64)

    rot_zero = np.asarray(rotations, np.float32).copy()
    rot_zero[:, 0, :] = 0.0
    lm_idx = torch.from_numpy(np.asarray(landmark_indices, np.int64)).to(dev)
    lm3d_chunks = []
    for s in range(0, T, 64):
        e = min(T, s + 64)
        v, _, _ = head.forward(
            id_t,
            torch.from_numpy(np.asarray(expression[s:e], np.float32)).to(dev),
            torch.from_numpy(rot_zero[s:e]).to(dev),
            torch.zeros((e - s, 3), dtype=torch.float32, device=dev),
        )
        lm3d_chunks.append(v[:, lm_idx, :].detach().cpu().numpy())
    lm_3d = np.concatenate(lm3d_chunks, axis=0)

    with futures.ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 4)) as pool:
        results = list(pool.map(lambda i: _pnp_one(landmarks_2d[i], landmarks_weights[i], lm_3d[i], K, W, H), range(T)))

    valid = np.array([r[0] for r in results], dtype=bool)
    rots_m = np.stack([r[1] for r in results], axis=0)
    trans = np.stack([r[2] for r in results], axis=0)
    pivoted_t = np.einsum("tij,j->ti", rots_m, bind_j0) - bind_j0 + trans

    v_idx = np.flatnonzero(valid)
    if len(v_idx) == 0:
        out_rot0 = np.zeros((T, 3), dtype=np.float32)
        out_t = np.zeros((T, 3), dtype=np.float32)
    elif len(v_idx) == 1:
        r0 = scipy_transform.Rotation.from_matrix(rots_m[v_idx[0]]).as_rotvec()
        out_rot0 = np.repeat(r0[None], T, axis=0).astype(np.float32)
        out_t = np.repeat(pivoted_t[v_idx[0]][None], T, axis=0).astype(np.float32)
    elif len(v_idx) == T:
        out_rot0 = scipy_transform.Rotation.from_matrix(rots_m).as_rotvec().astype(np.float32)
        out_t = pivoted_t.astype(np.float32)
    else:
        slerp = scipy_transform.Slerp(v_idx, scipy_transform.Rotation.from_matrix(rots_m[v_idx]))
        clamped = np.clip(np.arange(T), v_idx[0], v_idx[-1])
        out_rot0 = slerp(clamped).as_rotvec().astype(np.float32)
        out_t = np.stack([np.interp(np.arange(T), v_idx, pivoted_t[v_idx, d]) for d in range(3)], axis=-1).astype(np.float32)

    out_rots = np.asarray(rotations, np.float32).copy()
    out_rots[:, 0, :] = out_rot0
    return out_rots, out_t


def _outward_hull_triangles(group_verts: np.ndarray, group_idx: np.ndarray) -> np.ndarray:
    hull = spatial.ConvexHull(group_verts)
    simplices = np.asarray(hull.simplices, dtype=np.int32).copy()
    centroid = np.mean(group_verts[np.unique(simplices)], axis=0)
    v0, v1, v2 = group_verts[simplices[:, 0]], group_verts[simplices[:, 1]], group_verts[simplices[:, 2]]
    inward = np.sum(np.cross(v1 - v0, v2 - v0) * (v0 - centroid), axis=-1) < 0.0
    simplices[inward, 1], simplices[inward, 2] = simplices[inward, 2].copy(), simplices[inward, 1].copy()
    return group_idx[simplices]


def _fps_indices(points: np.ndarray, count: int) -> np.ndarray:
    n = points.shape[0]
    if count >= n:
        return np.arange(n, dtype=np.int32)
    dists = spatial.distance.cdist(points, points, metric="euclidean")
    i0, i1 = divmod(int(np.argmax(dists)), n)
    sel = [int(i0), int(i1)]
    min_d = np.minimum(dists[:, i0], dists[:, i1])
    while len(sel) < count:
        nxt = int(np.argmax(min_d))
        sel.append(nxt)
        min_d = np.minimum(min_d, dists[:, nxt])
    return np.asarray(sel, dtype=np.int32)


class FaceLossTorch:
    def __init__(self, head: GNMHeadTorch, include_anatomical: bool = True):
        with torch.inference_mode(False):
            self._init_impl(head, include_anatomical)

    def _init_impl(self, head: GNMHeadTorch, include_anatomical: bool = True):
        dev = head.device_obj
        self.device = dev
        self.include_anatomical = include_anatomical

        id_w = np.ones(head.identity_dim, dtype=np.float32)
        matched = set()
        for i, name in enumerate(head.identity_names):
            if "teeth" in name.lower():
                id_w[i] = 100.0
                matched.add(i)
        if "teeth" in head.vertex_group_names:
            t_mask = head.vertex_group_mask("teeth")
            tot_disp = np.linalg.norm(head.id_basis_np, axis=(1, 2))
            grp_disp = np.linalg.norm(head.id_basis_np[:, t_mask, :], axis=(1, 2))
            for i in range(head.identity_dim):
                if i not in matched and tot_disp[i] > 1e-6 and grp_disp[i] / tot_disp[i] > 0.5:
                    id_w[i] = 100.0
        self.id_comp_weights = torch.from_numpy(id_w).to(dev)
        self.pose_prior_idx = next((head.joint_names.index(n) for n in ("head", "neck") if n in head.joint_names), None)
        self.temporal_joint_weights = torch.tensor(
            [0.1 if "eye" in jn.lower() else (1.0 if "jaw" in jn.lower() else 10.0) for jn in head.joint_names],
            dtype=torch.float32,
            device=dev,
        )
        if not include_anatomical:
            return

        upper_g = _UPPER_LIP_GRID.astype(np.int64)
        lower_g = _LOWER_LIP_GRID.astype(np.int64)
        lip_verts = np.union1d(upper_g.ravel(), lower_g.ravel())
        inc_tris = head.triangles_np[np.any(np.isin(head.triangles_np, lip_verts), axis=-1)].astype(np.int64)
        sub_verts, inv = np.unique(inc_tris.ravel(), return_inverse=True)
        local_tris = inv.reshape(inc_tris.shape)
        self.sl_sub_verts = torch.from_numpy(sub_verts).to(dev)
        self.sl_tri_i0 = torch.from_numpy(local_tris[:, 0]).to(dev)
        self.sl_tri_i1 = torch.from_numpy(local_tris[:, 1]).to(dev)
        self.sl_tri_i2 = torch.from_numpy(local_tris[:, 2]).to(dev)
        self.sl_tri_flat = torch.from_numpy(np.concatenate([local_tris[:, 0], local_tris[:, 1], local_tris[:, 2]])).to(dev)
        self.sl_fb = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=dev)
        self.sl_hu, self.sl_wu = upper_g.shape
        self.sl_hl, self.sl_wl = lower_g.shape
        self.sl_upper_flat = torch.from_numpy(np.searchsorted(sub_verts, upper_g).reshape(-1)).to(dev)
        self.sl_lower_flat = torch.from_numpy(np.searchsorted(sub_verts, lower_g).reshape(-1)).to(dev)
        self.sl_gap = 0.0015

        self.eye_sclera_idx = torch.tensor(
            [_SCLERA_SIDE_INDICES["left"][0], _SCLERA_SIDE_INDICES["left"][1],
             _SCLERA_SIDE_INDICES["right"][0], _SCLERA_SIDE_INDICES["right"][1]],
            dtype=torch.long, device=dev,
        )
        self.eye_apex_idx = torch.tensor([_CORNEAL_APEX_INDEX["left"], _CORNEAL_APEX_INDEX["right"]], dtype=torch.long, device=dev)
        self.eye_limbus_idx = torch.tensor([_LIMBUS_POINT_INDEX["left"], _LIMBUS_POINT_INDEX["right"]], dtype=torch.long, device=dev)
        chk_idx_list, chk_side_list, chk_off_list, chk_inter_list = [], [], [], []
        for is_inter, grp_name, offset in ((False, "eyelid_shrinkwrap", -0.0002), (True, "eyelid_keepabove", 0.001)):
            if grp_name not in head.vertex_group_names:
                continue
            all_chk = head.vertex_group_indices(grp_name)
            for s_idx, side in enumerate(("left", "right")):
                chk = np.intersect1d(head.vertex_group_indices(side), all_chk).astype(np.int64)
                if len(chk):
                    chk_idx_list.append(chk)
                    chk_side_list.append(np.full(len(chk), s_idx, dtype=np.int64))
                    chk_off_list.append(np.full(len(chk), offset, dtype=np.float32))
                    chk_inter_list.append(np.full(len(chk), is_inter, dtype=bool))
        self.has_eyeball = bool(chk_idx_list)
        if self.has_eyeball:
            self.eye_chk_idx = torch.from_numpy(np.concatenate(chk_idx_list)).to(dev)
            self.eye_chk_side = torch.from_numpy(np.concatenate(chk_side_list)).to(dev)
            self.eye_chk_off = torch.from_numpy(np.concatenate(chk_off_list)).to(dev)
            self.eye_chk_inter = torch.from_numpy(np.concatenate(chk_inter_list)).to(dev)
            self.eye_has_contact = bool((~self.eye_chk_inter).any().item())
            self.eye_has_inter = bool(self.eye_chk_inter.any().item())

        avail = set(head.vertex_group_names) | set(head.mesh_component_names)
        mouth_groups = ("upper_lip_region", "lower_lip_region", "left_cheek_region", "right_cheek_region")
        raw_hulls = []
        for cands, tname in ((("lower_teeth_and_gums", "lower_teeth"), "lower_teeth"), (("upper_teeth_and_gums", "upper_teeth"), "upper_teeth")):
            grp = next((g for g in cands if g in avail), None)
            if grp is not None:
                raw_hulls.append(self._build_hull_test(head, grp, mouth_groups, 192, 1e8, tname))
        tongue_groups = [g for g in ("tongue_tip", "tongue_middle", "tongue_back") if g in avail] or (["tongue"] if "tongue" in avail else [])
        for grp in tongue_groups:
            raw_hulls.append(self._build_hull_test(head, grp, mouth_groups, 400, 1e5, grp))
        self._pack_hulls(raw_hulls, dev)

    def _build_hull_test(self, head: GNMHeadTorch, hull_grp: str, query_grps, q_count: int, weight: float, name: str):
        tmpl = head.template_np
        h_idx = head.vertex_group_indices(hull_grp)
        h_tris = _outward_hull_triangles(tmpl[h_idx], h_idx)
        q_idx = head.vertex_group_indices(*query_grps)
        if len(q_idx) > q_count:
            q_idx = q_idx[_fps_indices(tmpl[q_idx], q_count)]
        return {
            "name": name,
            "weight": float(weight),
            "padding": 0.002,
            "hull_tris": h_tris.astype(np.int64),
            "hull_verts": np.unique(h_tris).astype(np.int64),
            "query_idx": q_idx.astype(np.int64),
        }

    def _pack_hulls(self, raw_hulls: list[dict], dev: torch.device) -> None:
        self.num_hulls = len(raw_hulls)
        if not raw_hulls:
            return
        max_t = max(h["hull_tris"].shape[0] for h in raw_hulls)
        max_h = max(h["hull_verts"].shape[0] for h in raw_hulls)
        max_q = max(h["query_idx"].shape[0] for h in raw_hulls)
        K = self.num_hulls
        tri_idx = np.zeros((K, max_t, 3), dtype=np.int64)
        tri_mask = np.zeros((K, max_t), dtype=bool)
        hv_idx = np.zeros((K, max_h), dtype=np.int64)
        hv_mask = np.zeros((K, max_h), dtype=bool)
        q_idx = np.zeros((K, max_q), dtype=np.int64)
        q_mask = np.zeros((K, max_q), dtype=bool)
        weights = np.zeros((K,), dtype=np.float32)
        q_counts = np.zeros((K,), dtype=np.float32)
        for i, h in enumerate(raw_hulls):
            nt, nh, nq = h["hull_tris"].shape[0], h["hull_verts"].shape[0], h["query_idx"].shape[0]
            tri_idx[i, :nt] = h["hull_tris"]
            tri_mask[i, :nt] = True
            hv_idx[i, :nh] = h["hull_verts"]
            hv_mask[i, :nh] = True
            q_idx[i, :nq] = h["query_idx"]
            q_mask[i, :nq] = True
            weights[i] = h["weight"]
            q_counts[i] = float(nq)
        self.hull_tri_flat = torch.from_numpy(tri_idx.reshape(-1)).to(dev)
        self.hull_tri_shape = (K, max_t, 3)
        self.hull_tri_valid = torch.from_numpy(tri_mask).to(dev)
        self.hull_hv_flat = torch.from_numpy(hv_idx.reshape(-1)).to(dev)
        self.hull_hv_shape = (K, max_h)
        self.hull_hv_valid = torch.from_numpy(hv_mask).to(dev)
        self.hull_hv_count = torch.from_numpy(hv_mask.sum(axis=1, keepdims=True).astype(np.float32)).to(dev)
        self.hull_q_flat = torch.from_numpy(q_idx.reshape(-1)).to(dev)
        self.hull_q_shape = (K, max_q)
        self.hull_q_valid = torch.from_numpy(q_mask).to(dev)
        self.hull_weights = torch.from_numpy(weights).to(dev)
        self.hull_q_counts = torch.from_numpy(q_counts).to(dev)
        self.hull_padding = 0.002

    def sticky_lips(self, vertices: torch.Tensor) -> torch.Tensor:
        sub_v = vertices.index_select(-2, self.sl_sub_verts)
        sub_vd = sub_v.detach()
        bshape = sub_v.shape[:-2]
        Hu, Wu, Hl, Wl = self.sl_hu, self.sl_wu, self.sl_hl, self.sl_wl
        up_d = sub_vd.index_select(-2, self.sl_upper_flat)
        lo_d = sub_vd.index_select(-2, self.sl_lower_flat)
        grid = torch.cdist(up_d, lo_d).square().reshape(*bshape, Hu, Wu, Hl, Wl)
        c_up_idx = grid.amin(dim=(-2, -1)).argmin(dim=-2)
        c_lo_idx = grid.amin(dim=(-4, -3)).argmin(dim=-2)
        c_lo_pt = torch.gather(grid, -4, c_up_idx.reshape(*bshape, 1, Wu, 1, 1).expand(*bshape, 1, Wu, Hl, Wl)).squeeze(-4).reshape(*bshape, Wu, -1).argmin(dim=-1)
        c_up_pt = torch.gather(grid, -2, c_lo_idx.reshape(*bshape, 1, 1, 1, Wl).expand(*bshape, Hu, Wu, 1, Wl)).squeeze(-2).movedim(-1, -3).reshape(*bshape, Wl, -1).argmin(dim=-1)

        normals = _vertex_normals_subset(sub_v, self.sl_tri_i0, self.sl_tri_i1, self.sl_tri_i2, self.sl_tri_flat, self.sl_sub_verts.shape[0], self.sl_fb)
        up_p = sub_v.index_select(-2, self.sl_upper_flat).reshape(*bshape, Hu, Wu, 3)
        lo_p = sub_v.index_select(-2, self.sl_lower_flat).reshape(*bshape, Hl, Wl, 3)
        up_n = normals.index_select(-2, self.sl_upper_flat).reshape(*bshape, Hu, Wu, 3)
        lo_n = normals.index_select(-2, self.sl_lower_flat).reshape(*bshape, Hl, Wl, 3)
        u_peak = torch.gather(up_p, -3, c_up_idx.unsqueeze(-2).unsqueeze(-1).expand(*bshape, 1, Wu, 3)).squeeze(-3)
        l_close_p = torch.gather(lo_p.reshape(*bshape, -1, 3), -2, c_lo_pt.unsqueeze(-1).expand(*bshape, Wu, 3))
        l_close_n = torch.gather(lo_n.reshape(*bshape, -1, 3), -2, c_lo_pt.unsqueeze(-1).expand(*bshape, Wu, 3))
        l_peak = torch.gather(lo_p, -3, c_lo_idx.unsqueeze(-2).unsqueeze(-1).expand(*bshape, 1, Wl, 3)).squeeze(-3)
        u_close_p = torch.gather(up_p.reshape(*bshape, -1, 3), -2, c_up_pt.unsqueeze(-1).expand(*bshape, Wl, 3))
        u_close_n = torch.gather(up_n.reshape(*bshape, -1, 3), -2, c_up_pt.unsqueeze(-1).expand(*bshape, Wl, 3))
        du = ((u_peak - l_close_p) * l_close_n).sum(dim=-1)
        dl = ((l_peak - u_close_p) * u_close_n).sum(dim=-1)

        def _ramp(x):
            return 0.5 * (1.0 - torch.cos(math.pi * (x / self.sl_gap).clamp(0.0, 1.0)))

        return (2.0 * torch.stack([_ramp(du), _ramp(dl)], dim=-1)).mean()

    def eyeball_losses(self, vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.has_eyeball:
            z = torch.zeros((), dtype=vertices.dtype, device=vertices.device)
            return z, z
        bshape = vertices.shape[:-2]
        sclera = vertices.index_select(-2, self.eye_sclera_idx).reshape(*bshape, 2, 2, 3)
        center = sclera.mean(dim=-2)
        radius = _safe_norm(sclera[..., 0, :] - sclera[..., 1, :], dim=-1) * 0.5
        cvec = vertices.index_select(-2, self.eye_apex_idx) - center
        bulge = _safe_norm(cvec, dim=-1) - radius
        opt_axis = _safe_normalize(cvec, dim=-1)
        lim_dir = _safe_normalize(vertices.index_select(-2, self.eye_limbus_idx) - center, dim=-1)
        lim_cos = (opt_axis * lim_dir).sum(dim=-1)
        lim_ang = torch.atan2(_safe_norm(torch.linalg.cross(opt_axis, lim_dir, dim=-1), dim=-1), lim_cos)

        chk_v = vertices.index_select(-2, self.eye_chk_idx)
        c_sel = center.index_select(-2, self.eye_chk_side)
        r_sel = radius.index_select(-1, self.eye_chk_side)
        b_sel = bulge.index_select(-1, self.eye_chk_side)
        o_sel = opt_axis.index_select(-2, self.eye_chk_side)
        la_sel = lim_ang.index_select(-1, self.eye_chk_side)
        lc_sel = lim_cos.index_select(-1, self.eye_chk_side)

        chk_vec = chk_v - c_sel
        chk_dist = _safe_norm(chk_vec, dim=-1)
        chk_dir = chk_vec / chk_dist.unsqueeze(-1).clamp_min(1e-12)
        chk_cos = (chk_dir * o_sel).sum(dim=-1)
        chk_ang = torch.atan2(_safe_norm(torch.linalg.cross(chk_dir, o_sel, dim=-1), dim=-1), chk_cos)
        safe_lim = torch.where(la_sel <= 0.0, torch.ones_like(la_sel), la_sel)
        b_off = torch.where(la_sel <= 0.0, torch.zeros_like(chk_ang), 0.5 * (1.0 + torch.cos(chk_ang / safe_lim * math.pi)) * b_sel)
        surf = torch.where(lc_sel < chk_cos, r_sel + b_off, r_sel)
        err = self.eye_chk_off + surf - chk_dist

        inter_err = err.clamp_min(0.0)
        sq_contact = err * err
        sq_inter = inter_err * inter_err
        z = torch.zeros((), dtype=vertices.dtype, device=vertices.device)
        c_loss = sq_contact[..., ~self.eye_chk_inter].mean() if self.eye_has_contact else z
        i_loss = sq_inter[..., self.eye_chk_inter].mean() if self.eye_has_inter else z
        return c_loss, i_loss

    def convex_hull_loss_all(self, vertices: torch.Tensor) -> torch.Tensor:
        if self.num_hulls == 0:
            return torch.zeros((), dtype=vertices.dtype, device=vertices.device)
        bshape = vertices.shape[:-2]
        K, max_t, _ = self.hull_tri_shape
        _, max_h = self.hull_hv_shape
        _, max_q = self.hull_q_shape
        pv = vertices.index_select(-2, self.hull_tri_flat).reshape(*bshape, K, max_t, 3, 3)
        hp = vertices.index_select(-2, self.hull_hv_flat).reshape(*bshape, K, max_h, 3)
        qp = vertices.index_select(-2, self.hull_q_flat).reshape(*bshape, K, max_q, 3)
        v0 = pv[..., 0, :]
        normals = _safe_normalize(torch.linalg.cross(pv[..., 1, :] - v0, pv[..., 2, :] - v0, dim=-1), -1)
        h_mean = (hp * self.hull_hv_valid.unsqueeze(-1)).sum(dim=-2, keepdim=True) / self.hull_hv_count.unsqueeze(-1)
        sign = torch.where((normals * (v0 - h_mean)).sum(dim=-1) < 0.0, -1.0, 1.0)
        normals = normals * sign.unsqueeze(-1)
        nt = normals.transpose(-1, -2)
        hp_proj = torch.matmul(hp, nt).masked_fill(~self.hull_hv_valid.unsqueeze(-1), -1e9)
        support = hp_proj.amax(dim=-2, keepdim=True)
        signed_all = (torch.matmul(qp, nt) - support).masked_fill(~self.hull_tri_valid.unsqueeze(-2), -1e9)
        signed = signed_all.amax(dim=-1)
        pen = (signed - self.hull_padding).clamp_max(0.0) * self.hull_q_valid
        per_hull = (pen * pen).sum(dim=-1) / self.hull_q_counts
        return (per_hull.mean(dim=tuple(range(len(bshape)))) * self.hull_weights).sum() if bshape else (per_hull * self.hull_weights).sum()

    def total_loss(
        self,
        *,
        identity: torch.Tensor,
        expression: torch.Tensor,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        vertices: torch.Tensor,
        joint_transforms: torch.Tensor,
        just_expr_verts: torch.Tensor,
        landmarks_2d_pred: torch.Tensor,
        landmarks_2d_target: torch.Tensor,
        landmarks_weights: torch.Tensor,
        expr_prior_w: float,
        id_prior_w: float,
        use_temporal: bool,
        use_anatomical: bool = True,
        smoothing: float = 1.0,
    ) -> torch.Tensor:
        valid = landmarks_weights > 0.0
        safe_tgt = torch.where(valid.unsqueeze(-1), landmarks_2d_target, landmarks_2d_pred.detach())
        diff = landmarks_2d_pred - safe_tgt
        lm_loss = (landmarks_weights.unsqueeze(-1) * (diff * diff)).sum() / (2.0 * valid.to(diff.dtype).sum()).clamp_min(1e-12)
        total = 2.0 * lm_loss
        total = total + id_prior_w * (identity * identity * self.id_comp_weights).mean()
        total = total + expr_prior_w * (expression * expression).mean()
        if self.pose_prior_idx is not None:
            pr = rotations[..., self.pose_prior_idx, :]
            total = total + 1e-1 * (pr * pr).mean()

        if use_temporal and expression.shape[0] > 1:
            R_diff = torch.diff(joint_transforms[..., :3, :3], n=1, dim=0)
            total = total + ((R_diff * R_diff).mean(dim=(-2, -1)) * self.temporal_joint_weights).mean()
            t_diff = torch.diff(translation, n=1, dim=0)
            total = total + 1e4 * (t_diff * t_diff).mean()
            if smoothing > 0.0:
                vv = torch.diff(just_expr_verts, n=1, dim=0)
                total = total + (5e4 * smoothing) * (vv * vv).mean()
                if expression.shape[0] > 2:
                    va = torch.diff(just_expr_verts, n=2, dim=0)
                    total = total + (5e4 * smoothing) * (va * va).mean()

        if self.include_anatomical and use_anatomical:
            total = total + 1e-3 * self.sticky_lips(vertices)
            ec, ei = self.eyeball_losses(vertices)
            total = total + 1e5 * ec + 1e5 * ei
            total = total + self.convex_hull_loss_all(vertices)
        return total


def _warmup_cosine_lr(step: int, num_steps: int) -> float:
    if num_steps <= 1:
        return 1e-3
    warmup = max(1, round(num_steps * 0.05))
    if step < warmup:
        return 1e-3 + (3e-2 - 1e-3) * (step / warmup)
    prog = min(1.0, (step - warmup) / max(1, num_steps - warmup))
    return 6e-4 + 0.5 * (3e-2 - 6e-4) * (1.0 + math.cos(math.pi * prog))


def _project_pinhole(pts_3d: torch.Tensor, focal: torch.Tensor, principal: torch.Tensor) -> torch.Tensor:
    px = focal[0] * _safe_div(pts_3d[..., 0], pts_3d[..., 2]) + principal[0]
    py = focal[1] * _safe_div(pts_3d[..., 1], pts_3d[..., 2]) + principal[1]
    return torch.stack([px, py], dim=-1)


def fit_face_sequence(
    head: GNMHeadTorch,
    loss_suite: FaceLossTorch,
    *,
    landmarks_2d: np.ndarray,
    landmarks_weights: np.ndarray,
    landmark_indices: np.ndarray,
    image_size: tuple[int, int],
    init_identity: np.ndarray,
    init_expression: np.ndarray,
    init_rotations: np.ndarray,
    init_translation: np.ndarray,
    cal_steps: int = 140,
    temp_steps: int = 220,
    expr_freedom: float = 1.0,
    smoothing: float = 1.0,
    identity_rigidity: float = 1.0,
    temporal_chunk: int = 64,
    on_progress: Callable[[float], None] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    with torch.inference_mode(False), torch.enable_grad():
        dev = head.device_obj
        T = landmarks_2d.shape[0]
        W, H = float(image_size[0]), float(image_size[1])
        ef = max(1e-3, float(expr_freedom))
        sm = max(0.0, float(smoothing))
        ir = max(1e-3, float(identity_rigidity))

        lm_idx = torch.from_numpy(np.asarray(landmark_indices, np.int64)).to(dev)
        lm_2d_all = torch.from_numpy(np.asarray(landmarks_2d, np.float32)).to(dev)
        lm_w_all = torch.from_numpy(np.asarray(landmarks_weights, np.float32)).to(dev)
        principal = torch.tensor([W / 2.0, H / 2.0], dtype=torch.float32, device=dev)

        id_t = torch.from_numpy(np.asarray(init_identity, np.float32).reshape(1, -1).copy()).to(dev)
        expr_t = torch.from_numpy(np.asarray(init_expression, np.float32).copy()).to(dev)
        rot_t = torch.from_numpy(np.asarray(init_rotations, np.float32).copy()).to(dev)
        trans_t = torch.from_numpy(np.asarray(init_translation, np.float32).copy()).to(dev)
        focal_t = torch.tensor([max(W, H), max(W, H)], dtype=torch.float32, device=dev)

        kf = np.unique(np.linspace(0, T - 1, min(32, T), dtype=np.int32))
        kf_t = torch.from_numpy(kf.astype(np.int64)).to(dev)

        p_id = id_t.clone().requires_grad_(True)
        p_expr_k = expr_t[kf_t].clone().requires_grad_(True)
        p_rot_k = rot_t[kf_t].clone().requires_grad_(True)
        p_trans_k = trans_t[kf_t].clone().requires_grad_(True)
        p_focal = focal_t.clone().requires_grad_(True)

        opt1 = torch.optim.Adam([p_id, p_expr_k, p_rot_k, p_trans_k, p_focal], lr=1e-3, betas=(0.95, 0.99), eps=1e-8)
        tgt_k, w_k = lm_2d_all[kf_t], lm_w_all[kf_t]
        anat_start_cal = int(cal_steps * 0.65)
        for step in range(cal_steps):
            if check_interrupted and (step % 10 == 0):
                check_interrupted()
            lr = _warmup_cosine_lr(step, cal_steps)
            for g in opt1.param_groups:
                g["lr"] = lr
            opt1.zero_grad(set_to_none=True)
            verts, jt, jev = head.forward(p_id, p_expr_k, p_rot_k, p_trans_k)
            proj = _project_pinhole(verts[:, lm_idx, :], p_focal.clamp_min(1.0), principal)
            loss = loss_suite.total_loss(
                identity=p_id, expression=p_expr_k, rotations=p_rot_k, translation=p_trans_k,
                vertices=verts, joint_transforms=jt, just_expr_verts=jev,
                landmarks_2d_pred=proj, landmarks_2d_target=tgt_k, landmarks_weights=w_k,
                expr_prior_w=1.0 / ef, id_prior_w=1e-3 * ir, use_temporal=False,
                use_anatomical=(step >= anat_start_cal), smoothing=sm,
            )
            loss.backward()
            opt1.step()
            if on_progress and (step % 10 == 0 or step == cal_steps - 1):
                on_progress(0.5 * (step + 1) / max(1, cal_steps))

        id_fixed = p_id.detach()
        focal_fixed = p_focal.detach().clamp_min(1.0)
        with torch.no_grad():
            expr_t[kf_t] = p_expr_k.detach()
            rot_t[kf_t] = p_rot_k.detach()
            trans_t[kf_t] = p_trans_k.detach()

        if T <= 1:
            if on_progress:
                on_progress(1.0)
        else:
            if temporal_chunk > 0 and T > temporal_chunk:
                stride = max(1, temporal_chunk - 1)
                bounds = []
                s = 0
                while s < max(T - 1, 1):
                    e = s + temporal_chunk
                    if e >= T:
                        cs = max(0, T - temporal_chunk)
                        bounds.append((cs, T, 0 if s == 0 else (s + 1 - cs)))
                        break
                    bounds.append((s, e, 0 if s == 0 else 1))
                    s += stride
            else:
                bounds = [(0, T, 0)]

            n_chunks = len(bounds)
            anat_start_temp = int(temp_steps * 0.65)
            for ci, (s, e, freeze_lead) in enumerate(bounds):
                p_expr = expr_t[s:e].clone().requires_grad_(True)
                p_rot = rot_t[s:e].clone().requires_grad_(True)
                p_trans = trans_t[s:e].clone().requires_grad_(True)
                tgt_c, w_c = lm_2d_all[s:e], lm_w_all[s:e]
                opt2 = torch.optim.Adam([p_expr, p_rot, p_trans], lr=1e-3, betas=(0.95, 0.99), eps=1e-8)
                for step in range(temp_steps):
                    if check_interrupted and (step % 10 == 0):
                        check_interrupted()
                    lr = _warmup_cosine_lr(step, temp_steps)
                    for g in opt2.param_groups:
                        g["lr"] = lr
                    opt2.zero_grad(set_to_none=True)
                    verts, jt, jev = head.forward(id_fixed, p_expr, p_rot, p_trans)
                    proj = _project_pinhole(verts[:, lm_idx, :], focal_fixed, principal)
                    loss = loss_suite.total_loss(
                        identity=id_fixed, expression=p_expr, rotations=p_rot, translation=p_trans,
                        vertices=verts, joint_transforms=jt, just_expr_verts=jev,
                        landmarks_2d_pred=proj, landmarks_2d_target=tgt_c, landmarks_weights=w_c,
                        expr_prior_w=5e-2 / ef, id_prior_w=1e-3 * ir, use_temporal=True,
                        use_anatomical=(step >= anat_start_temp), smoothing=sm,
                    )
                    loss.backward()
                    if freeze_lead > 0:
                        for p in (p_expr, p_rot, p_trans):
                            if p.grad is not None:
                                p.grad[:freeze_lead] = 0.0
                    opt2.step()
                    if on_progress and (step % 10 == 0 or step == temp_steps - 1):
                        on_progress(0.5 + 0.5 * (ci + (step + 1) / max(1, temp_steps)) / n_chunks)
                with torch.no_grad():
                    expr_t[s:e] = p_expr.detach()
                    rot_t[s:e] = p_rot.detach()
                    trans_t[s:e] = p_trans.detach()

        f_np = focal_fixed.cpu().numpy().astype(np.float32)
        K = np.array([[f_np[0], 0.0, W / 2.0], [0.0, f_np[1], H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return {
            "identity": id_fixed[0].cpu().numpy().astype(np.float32),
            "expression": expr_t.cpu().numpy().astype(np.float32),
            "rotations": rot_t.cpu().numpy().astype(np.float32),
            "translation": trans_t.cpu().numpy().astype(np.float32),
            "extrinsics": np.eye(4, dtype=np.float32),
            "intrinsics": K,
        }
