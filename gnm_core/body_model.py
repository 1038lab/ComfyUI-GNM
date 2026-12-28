from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models import ensure_asset
from .renderer import MeshTopology

_SMALL_HALF_ANGLE_SQ = 1e-4


def axis_angle_to_rotmat(aa: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm_sq = (aa * aa).sum(dim=-1, keepdim=True)
    ang = torch.sqrt(norm_sq.clamp_min(eps))
    ax = aa / ang
    s = torch.sin(ang).unsqueeze(-1)
    c = torch.cos(ang).unsqueeze(-1)
    z = torch.zeros_like(ax[..., 0])
    K = torch.stack(
        [
            torch.stack([z, -ax[..., 2], ax[..., 1]], dim=-1),
            torch.stack([ax[..., 2], z, -ax[..., 0]], dim=-1),
            torch.stack([-ax[..., 1], ax[..., 0], z], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand(*aa.shape[:-1], 3, 3)
    return eye + s * K + (1.0 - c) * torch.matmul(K, K)


def rotmat_to_axis_angle(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    ang = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
    v = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    s = torch.sin(ang)
    small = s.abs() < eps
    scale = torch.where(small, torch.full_like(ang, 0.5), ang / (2.0 * torch.where(small, torch.ones_like(s), s)))
    return v * scale.unsqueeze(-1)


def twist_angles(rotations: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    h2 = 0.25 * (rotations * rotations).sum(dim=-1)
    small = h2 <= _SMALL_HALF_ANGLE_SQ
    h_safe = torch.sqrt(torch.where(small, torch.ones_like(h2), h2))
    cos_h = torch.where(small, 1.0 - 0.5 * h2 + (h2 * h2) / 24.0, torch.cos(h_safe))
    sinc_half = torch.where(small, 0.5 * (1.0 - h2 / 6.0 + (h2 * h2) / 120.0), 0.5 * torch.sin(h_safe) / h_safe)
    proj = (rotations * axes).sum(dim=-1) * sinc_half
    return 2.0 * torch.atan2(proj, cos_h)


class GNMBodyTorch(torch.nn.Module):
    def __init__(self, npz_path: str | Path | None = None, device: str | torch.device = "cuda", models_root: str | Path | None = None):
        super().__init__()
        path = Path(npz_path) if npz_path is not None else ensure_asset("gnm_body", models_root)
        self.npz_path = str(path)
        dev = torch.device(device)
        with np.load(self.npz_path, allow_pickle=False) as d:
            self.joint_names = [str(x) for x in d["joint_names"]]
            self.joint_index = {n: i for i, n in enumerate(self.joint_names)}
            self.parents = [int(p) for p in d["joint_parent_indices"]]
            self.identity_names = [str(x) for x in d["identity_names"]]
            self.expression_names = [str(x) for x in d["expression_names"]]
            self.vertex_group_names = [str(x) for x in d["vertex_group_names"]]
            self.rotation_frame = str(d["rotation_frame"])

            self.num_vertices = int(d["template_vertex_positions"].shape[0])
            self.num_joints = int(d["template_joint_positions"].shape[0])
            self.identity_dim = int(d["vertex_identity_basis"].shape[0])
            self.expression_dim = int(d["expression_basis"].shape[0])

            regions: dict[str, list[int]] = {}
            for i, name in enumerate(self.identity_names):
                regions.setdefault(name.split("_", 1)[0], []).append(i)
            self.identity_regions = {k: np.asarray(v, dtype=np.int64) for k, v in regions.items()}

            levels, inv_perm = self._build_topo_levels(self.parents)
            self._num_levels = len(levels)

            self._triangles_np = d["triangles"].astype(np.int64)
            self._template_np = d["template_vertex_positions"].astype(np.float32)
            self._groups_np = {
                n: d["vertex_groups"][i].astype(np.float32) > 0.5
                for i, n in enumerate(self.vertex_group_names)
            }
            self._uvs_np = d["triangle_uvs"].astype(np.float32) if "triangle_uvs" in d.files else None
            self._topo_cache: MeshTopology | None = None
            self.anchor_verts = self._find_head_anchors(self._template_np, self._groups_np)

            with torch.inference_mode(False):
                for li, (c_orig, p_orig, p_prev) in enumerate(levels):
                    self.register_buffer(f"_lvl_c_{li}", torch.tensor(c_orig, dtype=torch.long, device=dev))
                    self.register_buffer(f"_lvl_p_{li}", torch.tensor(p_orig, dtype=torch.long, device=dev))
                    self.register_buffer(f"_lvl_pp_{li}", torch.tensor(p_prev, dtype=torch.long, device=dev))
                self.register_buffer("_topo_inv_perm", torch.tensor(inv_perm, dtype=torch.long, device=dev))

                self.register_buffer("template_vertices", torch.from_numpy(self._template_np).to(dev))
                self.register_buffer("template_joints", torch.from_numpy(d["template_joint_positions"].astype(np.float32)).to(dev))
                self.register_buffer("vertex_id_basis", torch.from_numpy(d["vertex_identity_basis"].astype(np.float32)).to(dev))
                self.register_buffer("joint_id_basis", torch.from_numpy(d["joint_identity_basis"].astype(np.float32)).to(dev))
                self.register_buffer("expr_basis", torch.from_numpy(d["expression_basis"].astype(np.float32)).to(dev))
                self.register_buffer("bone_orientations", torch.from_numpy(d["bone_aligned_template_joint_orientations"].astype(np.float32)).to(dev))
                self.register_buffer("skeletal_pca_mapping", torch.from_numpy(d["skeletal_pca_mapping"].astype(np.float32)).to(dev))
                self.register_buffer("skel_idx_t", torch.from_numpy(self.identity_regions["skel"]).to(dev))

                if "deformation_rig/control_joint_indices" in d.files:
                    ctrl = d["deformation_rig/control_joint_indices"].astype(np.int64)
                    drv = d["deformation_rig/twist_driver_indices"].astype(np.int64)
                    frac = d["deformation_rig/twist_fractions"].astype(np.float32)
                    sw = d["deformation_rig/skinning_weights"].astype(np.float32)
                else:
                    ctrl = np.arange(self.num_joints, dtype=np.int64)
                    drv = np.full(self.num_joints, -1, dtype=np.int64)
                    frac = np.zeros(self.num_joints, dtype=np.float32)
                    sw = d["skinning_weights"].astype(np.float32)

                self.num_deform_joints = int(len(ctrl))
                has_drv = drv != -1
                followed = ctrl[has_drv]
                driver = drv[has_drv]
                twist_scales = frac[has_drv].astype(np.float32) - (driver == followed).astype(np.float32)
                output_idx = np.where(has_drv, self.num_joints + np.cumsum(has_drv, dtype=np.int64) - 1, ctrl)

                self.register_buffer("rig_control_idx", torch.from_numpy(ctrl).to(dev))
                self.register_buffer("rig_followed_idx", torch.from_numpy(followed).to(dev))
                self.register_buffer("rig_driver_idx", torch.from_numpy(driver).to(dev))
                self.register_buffer("rig_twist_scales", torch.from_numpy(twist_scales).to(dev))
                self.register_buffer("rig_output_idx", torch.from_numpy(output_idx).to(dev))
                self.register_buffer("rig_skinning_weights", torch.from_numpy(sw).to(dev))
                self.register_buffer("bone_axes", self.bone_orientations[:, :, 2].contiguous())

    @property
    def device(self) -> torch.device:
        return self.template_vertices.device

    @staticmethod
    def _build_topo_levels(parents: list[int]) -> tuple[list[tuple[list[int], list[int], list[int]]], list[int]]:
        depths = [-1] * len(parents)
        levels: list[tuple[list[int], list[int], list[int]]] = []
        order_all: list[int] = []
        prev_pos: dict[int, int] = {}
        while len(order_all) < len(parents):
            cur = len(levels)
            c_orig, p_orig, p_prev = [], [], []
            for j, p in enumerate(parents):
                if depths[j] != -1:
                    continue
                if cur == 0 and p < 0:
                    c_orig.append(j)
                    p_orig.append(-1)
                    p_prev.append(-1)
                elif cur > 0 and p in prev_pos:
                    c_orig.append(j)
                    p_orig.append(p)
                    p_prev.append(prev_pos[p])
            if not c_orig:
                raise ValueError("Cycle detected in GNM Body joint_parent_indices")
            new_prev: dict[int, int] = {}
            for pos, j in enumerate(c_orig):
                depths[j] = cur
                new_prev[j] = pos
                order_all.append(j)
            levels.append((c_orig, p_orig, p_prev))
            prev_pos = new_prev
        inv_perm = [0] * len(parents)
        for cat_i, orig_j in enumerate(order_all):
            inv_perm[orig_j] = cat_i
        return levels, inv_perm

    @staticmethod
    def _find_head_anchors(tv: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, int]:
        def pick(gname: str, axis: int, use_max: bool) -> int:
            idx = np.nonzero(groups[gname])[0]
            return int(idx[np.argmax(tv[idx, axis]) if use_max else np.argmin(tv[idx, axis])])

        return {
            "nose": pick("nose_region", 2, True),
            "chin": pick("chin_region", 1, False),
            "left_ear": pick("ears", 0, True),
            "right_ear": pick("ears", 0, False),
        }

    def mesh_topology(self) -> MeshTopology:
        if self._topo_cache is None:
            self._topo_cache = MeshTopology(
                triangles=self._triangles_np,
                template=self._template_np,
                groups=self._groups_np,
                triangle_uvs=self._uvs_np,
            )
        return self._topo_cache

    def bone_to_world_rotations(self, r_bone: torch.Tensor) -> torch.Tensor:
        return torch.einsum("jmn,...jn->...jm", self.bone_orientations, r_bone)

    def world_to_bone_rotations(self, r_world: torch.Tensor) -> torch.Tensor:
        return torch.einsum("jnm,...jn->...jm", self.bone_orientations, r_world)

    def bind_joints(self, identity: torch.Tensor | None) -> torch.Tensor:
        if identity is None:
            return self.template_joints
        return self.template_joints + torch.einsum("...i,ijn->...jn", identity, self.joint_id_basis)

    def bind_vertices(self, identity: torch.Tensor | None) -> torch.Tensor:
        if identity is None:
            return self.template_vertices
        return self.template_vertices + torch.einsum("...i,ivn->...vn", identity, self.vertex_id_basis)

    def forward_kinematics(
        self,
        identity: torch.Tensor | None,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        bone_aligned: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r_world = self.bone_to_world_rotations(rotations) if (bone_aligned and self.rotation_frame == "bone_aligned") else rotations
        Rm = axis_angle_to_rotmat(r_world)
        j_bind = self.bind_joints(identity)
        j_bind_b = j_bind.expand(*r_world.shape[:-2], self.num_joints, 3) if (j_bind.ndim == 2 and r_world.ndim > 2) else j_bind

        R_levels: list[torch.Tensor] = []
        t_levels: list[torch.Tensor] = []
        for li in range(self._num_levels):
            c_idx = getattr(self, f"_lvl_c_{li}")
            Rj = Rm.index_select(-3, c_idx)
            jc = j_bind_b.index_select(-2, c_idx)
            if li == 0:
                R_levels.append(Rj)
                t_levels.append(jc + translation.unsqueeze(-2))
            else:
                p_idx = getattr(self, f"_lvl_p_{li}")
                pp_idx = getattr(self, f"_lvl_pp_{li}")
                Rp = R_levels[-1].index_select(-3, pp_idx)
                tp = t_levels[-1].index_select(-2, pp_idx)
                offset = jc - j_bind_b.index_select(-2, p_idx)
                R_levels.append(torch.matmul(Rp, Rj))
                t_levels.append(tp + torch.einsum("...mn,...n->...m", Rp, offset))
        R_w = torch.cat(R_levels, dim=-3).index_select(-3, self._topo_inv_perm)
        t_w = torch.cat(t_levels, dim=-2).index_select(-2, self._topo_inv_perm)
        return R_w, t_w, j_bind_b, r_world

    def deformation_transforms(
        self,
        R_w: torch.Tensor,
        t_w: torch.Tensor,
        r_world: torch.Tensor,
        j_bind: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rig_followed_idx.numel() == 0:
            R_def, t_def = R_w, t_w
        else:
            axes = self.bone_axes[self.rig_followed_idx]
            drv_rot = r_world.index_select(-2, self.rig_driver_idx)
            tw = self.rig_twist_scales * twist_angles(drv_rot, axes)
            R_tw = axis_angle_to_rotmat(axes * tw.unsqueeze(-1))
            R_fol = R_w.index_select(-3, self.rig_followed_idx)
            t_fol = t_w.index_select(-2, self.rig_followed_idx)
            R_comb = torch.cat([R_w, torch.matmul(R_fol, R_tw)], dim=-3)
            t_comb = torch.cat([t_w, t_fol], dim=-2)
            R_def = R_comb.index_select(-3, self.rig_output_idx)
            t_def = t_comb.index_select(-2, self.rig_output_idx)
        j_def = j_bind.index_select(-2, self.rig_control_idx)
        t_base = t_def - torch.einsum("...dmn,...dn->...dm", R_def, j_def)
        return R_def, t_base

    def skin_subset_from_fk(
        self,
        vert_idx: torch.Tensor,
        R_w: torch.Tensor,
        t_w: torch.Tensor,
        r_world: torch.Tensor,
        j_bind: torch.Tensor,
        identity: torch.Tensor | None = None,
        expression: torch.Tensor | None = None,
    ) -> torch.Tensor:
        R_def, t_base = self.deformation_transforms(R_w, t_w, r_world, j_bind)
        v = self.template_vertices.index_select(0, vert_idx)
        if identity is not None:
            v = v + torch.einsum("...i,ikn->...kn", identity, self.vertex_id_basis.index_select(1, vert_idx))
        if expression is not None:
            v = v + torch.einsum("...e,ekn->...kn", expression, self.expr_basis.index_select(1, vert_idx))
        if v.ndim == 2 and R_def.ndim > 3:
            v = v.expand(*R_def.shape[:-3], -1, 3)
        w = self.rig_skinning_weights.index_select(1, vert_idx)
        Rv = torch.einsum("dk,...dmn->...kmn", w, R_def)
        tv = torch.einsum("dk,...dm->...km", w, t_base)
        return torch.einsum("...kmn,...kn->...km", Rv, v) + tv

    @torch.no_grad()
    def skin_vertices(
        self,
        identity: np.ndarray | torch.Tensor | None,
        expression: np.ndarray | torch.Tensor | None,
        rotations: np.ndarray | torch.Tensor,
        translation: np.ndarray | torch.Tensor,
        bone_aligned: bool = True,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        dev = self.device
        rot_all = torch.as_tensor(rotations, dtype=torch.float32)
        tr_all = torch.as_tensor(translation, dtype=torch.float32)
        expr_all = torch.as_tensor(expression, dtype=torch.float32) if expression is not None else None
        idn = torch.as_tensor(identity, dtype=torch.float32, device=dev) if identity is not None else None
        T = rot_all.shape[0]

        if idn is not None and idn.ndim == 1:
            bind_base = self.bind_vertices(idn)
            idn_fk = idn.unsqueeze(0)
        else:
            bind_base = None
            idn_fk = idn

        out = torch.empty((T, self.num_vertices, 3), dtype=torch.float32, device="cpu")
        sw = self.rig_skinning_weights
        expr_flat = self.expr_basis.reshape(self.expression_dim, -1)
        for s in range(0, T, chunk_size):
            e = min(T, s + chunk_size)
            rot_c = rot_all[s:e].to(dev)
            tr_c = tr_all[s:e].to(dev)
            expr_c = expr_all[s:e].to(dev) if expr_all is not None else None
            id_c = idn[s:e] if (idn is not None and idn.ndim == 2) else idn_fk
            v = bind_base.unsqueeze(0).expand(e - s, -1, -1) if bind_base is not None else self.bind_vertices(id_c)
            if expr_c is not None:
                v = v + (expr_c @ expr_flat).reshape(e - s, self.num_vertices, 3)
            R_w, t_w, j_bind, r_world = self.forward_kinematics(id_c, rot_c, tr_c, bone_aligned=bone_aligned)
            R_def, t_base = self.deformation_transforms(R_w, t_w, r_world, j_bind)
            aff = torch.cat([R_def.reshape(e - s, self.num_deform_joints, 9), t_base], dim=-1)
            aff_v = torch.matmul(aff.transpose(1, 2), sw).transpose(1, 2)
            Rv = aff_v[..., :9].reshape(e - s, self.num_vertices, 3, 3)
            tv = aff_v[..., 9:]
            out[s:e] = (torch.einsum("bvmn,bvn->bvm", Rv, v) + tv).cpu()
        return out
