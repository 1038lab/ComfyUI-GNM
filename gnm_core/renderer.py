from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
import math
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .head_model import GNMHeadTorch
from .predictors import draw_landmarks_frame
from .schema import GNMData

_KEY_DIR_CV = np.array([-0.35, 0.45, 0.82], dtype=np.float64)
_KEY_DIR_CV /= np.linalg.norm(_KEY_DIR_CV)
_KEY_IRRADIANCE = 2.9
_TINT = np.array([0.22, 0.38, 0.74], dtype=np.float32)
_INT64_MAX = torch.iinfo(torch.int64).max

RENDER_STYLES = (
    "gnm_studio",
    "studio_clay",
    "clay_gray",
    "mint_clay",
    "silky_blue",
    "per_person",
    "regions",
    "normals",
    "depth",
    "flat_gray",
    "textured_uv",
    "landmarks_729",
)
OUTPUT_MODES = ("mesh_only", "overlay", "head_cutout")
HEAD_CUTS = ("head", "head_and_neck", "face_only", "jaw")
BACKGROUNDS = ("black", "gray", "light_gray", "white")
CUTOUT_FILLS = ("gray", "black", "blur", "clean_plate")

STUDIO_CLAY_BASE = (0.76, 0.74, 0.71)
CLAY_GRAY_BASE = (0.48, 0.48, 0.49)
MINT_CLAY_BASE = (0.14, 0.36, 0.25)
MINT_CLAY_GROUP_COLORS = (
    ("eyelid_thickness", (0.10, 0.27, 0.19)),
    ("eyelid_shrinkwrap", (0.10, 0.27, 0.19)),
    ("scleras", (0.68, 0.72, 0.70)),
    ("irises", (0.08, 0.13, 0.11)),
    ("pupils", (0.02, 0.03, 0.03)),
    ("mouth_sock", (0.04, 0.08, 0.06)),
    ("teeth", (0.62, 0.66, 0.64)),
)

SILKY_BASE = (0.26, 0.44, 0.78)
SILKY_GROUP_COLORS = (
    ("left_brow_region", (0.10, 0.19, 0.38)),
    ("right_brow_region", (0.10, 0.19, 0.38)),
    ("eyelid_thickness", (0.07, 0.12, 0.24)),
    ("eyelid_shrinkwrap", (0.07, 0.12, 0.24)),
    ("upper_lip", (0.16, 0.28, 0.56)),
    ("lower_lip", (0.16, 0.28, 0.56)),
    ("scleras", (0.92, 0.94, 0.98)),
    ("irises", (0.08, 0.16, 0.32)),
    ("pupils", (0.005, 0.005, 0.005)),
    ("mouth_sock", (0.03, 0.05, 0.10)),
    ("gums", (0.14, 0.20, 0.36)),
    ("tongue", (0.20, 0.26, 0.48)),
    ("teeth", (0.88, 0.90, 0.94)),
)

STUDIO_BASE = (0.06, 0.36, 0.53)
STUDIO_GROUP_COLORS = (
    ("left_brow_region", (0.05, 0.25, 0.40)),
    ("right_brow_region", (0.05, 0.25, 0.40)),
    ("eyelid_thickness", (0.03, 0.15, 0.26)),
    ("eyelid_shrinkwrap", (0.03, 0.15, 0.26)),
    ("upper_lip", (0.08, 0.33, 0.50)),
    ("lower_lip", (0.08, 0.33, 0.50)),
    ("scleras", (0.80, 0.88, 0.92)),
    ("irises", (0.03, 0.12, 0.22)),
    ("pupils", (0.005, 0.005, 0.005)),
    ("mouth_sock", (0.02, 0.06, 0.10)),
    ("gums", (0.07, 0.22, 0.34)),
    ("tongue", (0.10, 0.30, 0.45)),
    ("teeth", (0.80, 0.86, 0.90)),
)

REGION_COLORS = (
    ("forehead_region", (0.55, 0.45, 0.80)),
    ("nose_region", (0.85, 0.55, 0.25)),
    ("left_cheek_region", (0.30, 0.70, 0.45)),
    ("right_cheek_region", (0.20, 0.55, 0.70)),
    ("chin_region", (0.75, 0.70, 0.30)),
    ("upper_lip_region", (0.80, 0.35, 0.40)),
    ("lower_lip_region", (0.70, 0.25, 0.35)),
    ("left_orbital_region", (0.35, 0.45, 0.85)),
    ("right_orbital_region", (0.25, 0.65, 0.85)),
    ("left_brow_region", (0.15, 0.20, 0.45)),
    ("right_brow_region", (0.15, 0.20, 0.45)),
    ("ears", (0.65, 0.50, 0.60)),
    ("scleras", (0.92, 0.94, 0.98)),
    ("irises", (0.10, 0.35, 0.20)),
    ("pupils", (0.005, 0.005, 0.005)),
    ("mouth_sock", (0.05, 0.03, 0.04)),
    ("gums", (0.60, 0.25, 0.30)),
    ("tongue", (0.80, 0.30, 0.35)),
    ("teeth", (0.90, 0.90, 0.88)),
)

PERSON_PALETTES = (
    {"skin": (0.24, 0.44, 0.80), "brow": (0.09, 0.18, 0.38), "lid": (0.06, 0.11, 0.24), "lip": (0.15, 0.27, 0.56), "iris": (0.08, 0.16, 0.32)},
    {"skin": (0.80, 0.24, 0.26), "brow": (0.38, 0.08, 0.10), "lid": (0.24, 0.05, 0.06), "lip": (0.56, 0.12, 0.16), "iris": (0.30, 0.08, 0.10)},
    {"skin": (0.22, 0.72, 0.38), "brow": (0.08, 0.34, 0.15), "lid": (0.05, 0.20, 0.09), "lip": (0.13, 0.48, 0.24), "iris": (0.08, 0.28, 0.14)},
    {"skin": (0.86, 0.62, 0.16), "brow": (0.42, 0.28, 0.06), "lid": (0.26, 0.16, 0.04), "lip": (0.62, 0.40, 0.10), "iris": (0.32, 0.20, 0.06)},
)

TEXTURED_FIXED_COLORS = (
    ("scleras", (0.48, 0.44, 0.42)),
    ("irises", (0.04, 0.025, 0.015)),
    ("pupils", (0.002, 0.002, 0.002)),
    ("eyelid_thickness", (0.35, 0.22, 0.18)),
    ("eyelid_shrinkwrap", (0.35, 0.22, 0.18)),
    ("teeth", (0.70, 0.64, 0.54)),
    ("gums", (0.28, 0.07, 0.07)),
    ("tongue", (0.30, 0.08, 0.08)),
    ("mouth_sock", (0.03, 0.008, 0.008)),
)

MOUTH_INTERIOR_GROUPS = ("mouth_sock", "teeth", "gums", "tongue")
EYE_GROUPS = ("eye_interiors", "scleras", "irises", "pupils", "eye_sockets")


@dataclass(frozen=True)
class RenderOptions:
    style: str = "gnm_studio"
    output_mode: str = "mesh_only"
    head_cut: str = "head"
    show_eyes: bool = True
    show_eye_shells: bool = False
    show_mouth_interior: bool = True
    show_ears: bool = True
    shadows: bool = True
    supersample: int = 2
    two_sided: bool = False
    background_color: str = "black"
    cutout_fill: str = "gray"
    cutout_expand: float = 0.06
    hair_extent: float = 0.35
    cutout_feather: int = 12


@dataclass
class MeshTopology:
    triangles: np.ndarray
    template: np.ndarray
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    triangle_uvs: np.ndarray | None = None
    triangle_udims: np.ndarray | None = None

    @classmethod
    def from_head(cls, head: GNMHeadTorch) -> "MeshTopology":
        return cls(
            triangles=head.triangles_np.astype(np.int64),
            template=head.template_np.astype(np.float32),
            groups=head.groups_bool_dict(),
            triangle_uvs=head.triangle_uvs_np.astype(np.float32) if head.triangle_uvs_np is not None else None,
            triangle_udims=head.triangle_udim_tiles().astype(np.int32),
        )

    def _group(self, name: str) -> np.ndarray:
        g = self.groups.get(name)
        return g if g is not None else np.zeros(len(self.template), dtype=bool)

    def select_triangle_ids(self, opts: RenderOptions) -> np.ndarray:
        v = self.template
        keep = np.ones(len(v), dtype=bool)
        if not opts.show_eye_shells:
            keep &= ~self._group("eye_exteriors")
        if opts.head_cut == "head":
            y_cut = 0.176 + 0.28 * np.maximum(0.0, 0.015 - v[:, 2])
            keep &= v[:, 1] >= y_cut
        elif opts.head_cut == "jaw":
            y_cut = 0.180 + 0.6 * np.clip(0.10 - v[:, 2], 0.0, 0.08)
            keep &= v[:, 1] >= y_cut
        elif opts.head_cut == "face_only":
            face = self._group("hockey_mask") | self._group("eyes") | self._group("upper_lip") | self._group("lower_lip")
            face |= self._group("mouth_sock") | self._group("teeth") | self._group("gums") | self._group("tongue")
            keep &= face
        if not opts.show_eyes:
            for n in EYE_GROUPS:
                keep &= ~self._group(n)
        if not opts.show_mouth_interior:
            for n in MOUTH_INTERIOR_GROUPS:
                keep &= ~self._group(n)
        if not opts.show_ears:
            keep &= ~self._group("ears")
        return np.nonzero(keep[self.triangles].all(axis=1))[0]

    def vertex_colors(self, style: str, person_idx: int = 0) -> np.ndarray:
        n = len(self.template)
        if style == "per_person":
            pal = PERSON_PALETTES[person_idx % len(PERSON_PALETTES)]
            col = np.tile(np.array(pal["skin"], np.float32), (n, 1))
            for names, rgb in (
                (("left_brow_region", "right_brow_region"), pal["brow"]),
                (("eyelid_thickness", "eyelid_shrinkwrap"), pal["lid"]),
                (("upper_lip", "lower_lip"), pal["lip"]),
                (("scleras",), (0.92, 0.94, 0.98)),
                (("irises",), pal["iris"]),
                (("pupils",), (0.005, 0.005, 0.005)),
                (("mouth_sock",), (0.03, 0.04, 0.06)),
                (("teeth",), (0.88, 0.90, 0.94)),
            ):
                for name in names:
                    if name in self.groups:
                        col[self.groups[name]] = rgb
            return col
        if style == "regions":
            col = np.tile(np.array([0.45, 0.45, 0.50], dtype=np.float32), (n, 1))
            table = REGION_COLORS
        elif style == "flat_gray":
            return np.tile(np.array([0.60, 0.60, 0.60], dtype=np.float32), (n, 1))
        elif style == "clay_gray":
            return np.tile(np.array(CLAY_GRAY_BASE, dtype=np.float32), (n, 1))
        elif style == "studio_clay":
            return np.tile(np.array(STUDIO_CLAY_BASE, dtype=np.float32), (n, 1))
        elif style == "mint_clay":
            col = np.tile(np.array(MINT_CLAY_BASE, dtype=np.float32), (n, 1))
            table = MINT_CLAY_GROUP_COLORS
        elif style == "gnm_studio":
            col = np.tile(np.array(STUDIO_BASE, dtype=np.float32), (n, 1))
            table = STUDIO_GROUP_COLORS
        elif style == "textured_uv":
            col = np.tile(np.array([0.50, 0.34, 0.26], dtype=np.float32), (n, 1))
            table = TEXTURED_FIXED_COLORS
        else:
            col = np.tile(np.array(SILKY_BASE, dtype=np.float32), (n, 1))
            table = SILKY_GROUP_COLORS
        for name, rgb in table:
            if name in self.groups:
                col[self.groups[name]] = np.array(rgb, dtype=np.float32)
        return col


def repeat_topology(topo: MeshTopology, n: int) -> MeshTopology:
    V = len(topo.template)
    return MeshTopology(
        triangles=np.concatenate([topo.triangles + V * k for k in range(n)]),
        template=np.tile(topo.template, (n, 1)),
        groups={name: np.tile(m, n) for name, m in topo.groups.items()},
        triangle_uvs=np.tile(topo.triangle_uvs, (n, 1, 1)) if topo.triangle_uvs is not None else None,
        triangle_udims=np.tile(topo.triangle_udims, n) if topo.triangle_udims is not None else None,
    )


def _vertex_normals(v: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    v0, v1, v2 = v[:, tris[:, 0]], v[:, tris[:, 1]], v[:, tris[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(1, tris[:, k], fn)
    return vn / (vn.norm(dim=-1, keepdim=True) + 1e-9)


def _rasterize(xy: torch.Tensor, depth: torch.Tensor, tris: torch.Tensor, height: int, width: int, budget: int) -> torch.Tensor:
    dev = xy.device
    B = xy.shape[0]
    nF = tris.shape[0]
    buf = torch.full((B * height * width,), _INT64_MAX, dtype=torch.int64, device=dev)

    p = xy[:, tris].reshape(B * nF, 3, 2)
    d = depth[:, tris].reshape(B * nF, 3)
    x0 = torch.ceil(p[..., 0].amin(1) - 0.5).clamp(0, width)
    x1 = torch.floor(p[..., 0].amax(1) - 0.5).clamp(-1, width - 1)
    y0 = torch.ceil(p[..., 1].amin(1) - 0.5).clamp(0, height)
    y1 = torch.floor(p[..., 1].amax(1) - 0.5).clamp(-1, height - 1)
    nx = (x1 - x0 + 1).clamp(min=0).long()
    ny = (y1 - y0 + 1).clamp(min=0).long()
    valid = (d > 0).all(1) & torch.isfinite(p).all(2).all(1)
    count = torch.where(valid, nx * ny, torch.zeros_like(nx))

    live = torch.nonzero(count > 0).squeeze(1)
    if live.numel() == 0:
        return buf
    cum = torch.cumsum(count[live], 0)
    starts = [0]
    total = int(cum[-1])
    if total > budget:
        cuts = torch.searchsorted(cum, torch.arange(budget, total, budget, device=dev))
        starts += sorted(set(int(c) for c in cuts.tolist()))
    starts.append(live.numel())

    for a, b in zip(starts[:-1], starts[1:]):
        if b <= a:
            continue
        ids = live[a:b]
        cnt = count[ids]
        tri = torch.repeat_interleave(torch.arange(ids.numel(), device=dev), cnt)
        offs = torch.arange(tri.numel(), device=dev) - (torch.cumsum(cnt, 0) - cnt)[tri]
        g = ids[tri]
        px = x0[g].long() + offs % nx[g]
        py = y0[g].long() + offs // nx[g]
        cx = px.to(p.dtype) + 0.5
        cy = py.to(p.dtype) + 0.5
        q = p[g]
        e0 = (q[:, 2, 0] - q[:, 1, 0]) * (cy - q[:, 1, 1]) - (q[:, 2, 1] - q[:, 1, 1]) * (cx - q[:, 1, 0])
        e1 = (q[:, 0, 0] - q[:, 2, 0]) * (cy - q[:, 2, 1]) - (q[:, 0, 1] - q[:, 2, 1]) * (cx - q[:, 2, 0])
        e2 = (q[:, 1, 0] - q[:, 0, 0]) * (cy - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (cx - q[:, 0, 0])
        area = e0 + e1 + e2
        inside = (((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))) & (area.abs() > 1e-12)
        if not bool(inside.any()):
            continue
        g, px, py = g[inside], px[inside], py[inside]
        e0, e1, e2, area = e0[inside], e1[inside], e2[inside], area[inside]
        dd = d[g]
        z = (area / (e0 / dd[:, 0] + e1 / dd[:, 1] + e2 / dd[:, 2])).float()
        key = (z.view(torch.int32).to(torch.int64) << 32) | g
        pix = ((g // nF) * height + py) * width + px
        buf.scatter_reduce_(0, pix, key, reduce="amin")
    return buf


def _barycentric(q: torch.Tensor, cx: torch.Tensor, cy: torch.Tensor) -> torch.Tensor:
    e0 = (q[:, 2, 0] - q[:, 1, 0]) * (cy - q[:, 1, 1]) - (q[:, 2, 1] - q[:, 1, 1]) * (cx - q[:, 1, 0])
    e1 = (q[:, 0, 0] - q[:, 2, 0]) * (cy - q[:, 2, 1]) - (q[:, 0, 1] - q[:, 2, 1]) * (cx - q[:, 2, 0])
    e2 = (q[:, 1, 0] - q[:, 0, 0]) * (cy - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (cx - q[:, 0, 0])
    b = torch.stack([e0, e1, e2], -1)
    s = b.sum(-1, keepdim=True)
    return b / torch.where(s.abs() > 1e-20, s, torch.ones_like(s))


def _gaussian_kernel(s: int, device, dtype) -> torch.Tensor:
    sigma = 0.5 * s
    radius = int(math.ceil(2.0 * s))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = (torch.exp(-0.5 * (x / sigma) ** 2) - math.exp(-0.5 * ((2.0 * s) / sigma) ** 2)).clamp(min=0)
    return k / k.sum()


def _head_cutout_composite(
    bg_u8: np.ndarray,
    mesh_rgb: np.ndarray,
    alpha: np.ndarray,
    opts: RenderOptions,
    clean_plate: np.ndarray | None = None,
    extra_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    T, H, W = alpha.shape
    out_img = np.empty_like(bg_u8, dtype=np.float32)
    out_mask = np.zeros((T, H, W), dtype=np.float32)
    bg_f = bg_u8.astype(np.float32) / 255.0

    plate = None
    if opts.cutout_fill == "clean_plate":
        if clean_plate is not None:
            plate = cv2.resize(clean_plate, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        else:
            plate = np.median(bg_f[:: max(1, T // 24)], axis=0)

    for t in range(T):
        sil = (alpha[t] > 0.1).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(sil, connectivity=8)
        hm = np.zeros((H, W), dtype=np.float32)
        for c in range(1, n):
            if stats[c, cv2.CC_STAT_AREA] < 20:
                continue
            s = (lab == c).astype(np.uint8)
            ys, xs = np.nonzero(s)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            hh, ww = max(1, y1 - y0), max(1, x1 - x0)
            r = max(1, int(round(opts.cutout_expand * hh)))
            m = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            if opts.hair_extent > 0:
                cx, cy = (x0 + x1) / 2.0, y0 + 0.5 * hh - 0.5 * opts.hair_extent * hh
                ax, ay = 0.5 * ww * (1.0 + opts.hair_extent), 0.5 * hh * (1.0 + opts.hair_extent)
                cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, 1, -1)
            cut = min(H, int(y1 + 0.03 * hh) + 1)
            m[cut:] = np.minimum(m[cut:], cv2.dilate(s, np.ones((3, 3), np.uint8))[cut:])
            hm = np.maximum(hm, m.astype(np.float32))
        if extra_mask is not None:
            em = extra_mask[min(t, len(extra_mask) - 1)]
            if em.shape != (H, W):
                em = cv2.resize(em.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            hm = np.maximum(hm, em)
        if opts.cutout_feather > 0:
            ksize = opts.cutout_feather * 2 + 1
            hm = cv2.GaussianBlur(hm, (ksize, ksize), 0)
        out_mask[t] = np.clip(hm, 0.0, 1.0)
        if opts.cutout_fill == "black":
            filled = np.zeros_like(bg_f[t])
        elif opts.cutout_fill == "blur":
            filled = cv2.GaussianBlur(bg_f[t], (51, 51), 0)
        elif opts.cutout_fill == "clean_plate" and plate is not None:
            filled = plate
        else:
            filled = np.full_like(bg_f[t], 0.5)
        base = bg_f[t] * (1.0 - out_mask[t, ..., None]) + filled * out_mask[t, ..., None]
        a = alpha[t, ..., None]
        out_img[t] = base * (1.0 - a) + mesh_rgb[t] * a
    return np.clip(out_img, 0.0, 1.0), out_mask


class GNMRenderer:
    def __init__(
        self,
        topology: MeshTopology,
        opts: RenderOptions,
        device: torch.device,
        uv_texture: np.ndarray | None = None,
        vertex_colors: np.ndarray | None = None,
    ):
        self.opts = opts
        self.device = device
        ids = topology.select_triangle_ids(opts)
        self.tris = torch.as_tensor(topology.triangles[ids], dtype=torch.int64, device=device)
        self.vcol = torch.as_tensor(
            np.asarray(vertex_colors, np.float32) if vertex_colors is not None else topology.vertex_colors(opts.style),
            dtype=torch.float32,
            device=device,
        )
        self.ambient = 0.085 if (vertex_colors is not None and opts.style == "per_person") else 0.0
        self.tex = None
        self.neck_fade = None
        if uv_texture is not None and opts.style == "textured_uv" and topology.triangle_uvs is not None and topology.triangle_udims is not None:
            uv = torch.as_tensor(np.ascontiguousarray(uv_texture), device=device, dtype=torch.float32).clamp(0, 1).pow(2.2)
            self.tex = uv.permute(2, 0, 1)[None]
            self.tri_uv = torch.as_tensor(topology.triangle_uvs[ids], dtype=torch.float32, device=device)
            self.tri_skin = torch.as_tensor(topology.triangle_udims[ids] == 1001, device=device)
            if opts.output_mode in ("overlay", "head_cutout") and opts.head_cut in ("head", "jaw"):
                tv = topology.template
                if opts.head_cut == "head":
                    y_cut = 0.176 + 0.28 * np.maximum(0.0, 0.015 - tv[:, 2])
                else:
                    y_cut = 0.180 + 0.6 * np.clip(0.10 - tv[:, 2], 0.0, 0.08)
                nf = np.clip((tv[:, 1] - y_cut) / 0.035, 0.0, 1.0).astype(np.float32)
                self.neck_fade = torch.as_tensor(nf, dtype=torch.float32, device=device)
        self.light = torch.as_tensor(_KEY_DIR_CV, dtype=torch.float32, device=device)
        self.budget = 1 << 24 if device.type == "cuda" else 1 << 22

    def _shadow_factor(self, verts: torch.Tensor, P: torch.Tensor, N: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        L = self.light
        up = torch.tensor([0.0, 1.0, 0.0], device=L.device)
        u = torch.cross(up, L, dim=0)
        u = u / u.norm()
        v = torch.cross(L, u, dim=0)
        B = verts.shape[0]
        res = 1024
        used = torch.zeros(verts.shape[1], dtype=torch.bool, device=verts.device)
        used[self.tris.reshape(-1)] = True
        vu = verts[:, used]
        a, b, dep = verts @ u, verts @ v, verts @ L
        amin, amax = (vu @ u).amin(1), (vu @ u).amax(1)
        bmin, bmax = (vu @ v).amin(1), (vu @ v).amax(1)
        dmin = (vu @ L).amin(1)
        span = torch.maximum(amax - amin, bmax - bmin).clamp(min=1e-6) * 1.02
        scale = (res - 2) / span
        xy = torch.stack([(a - amin[:, None]) * scale[:, None] + 1.0, (b - bmin[:, None]) * scale[:, None] + 1.0], -1)
        sm = _rasterize(xy, dep - dmin[:, None] + 1.0, self.tris, res, res, self.budget)
        smz = torch.where(sm != _INT64_MAX, (sm >> 32).to(torch.int32).view(torch.float32), torch.full((sm.shape[0],), 1e9, device=self.device)).view(B, res, res)
        texel = 1.0 / scale[frame]
        Pn = P + N * (1.5 * texel)[:, None]
        pa = (Pn @ u - amin[frame]) * scale[frame] + 1.0
        pb = (Pn @ v - bmin[frame]) * scale[frame] + 1.0
        pd = Pn @ L - dmin[frame] + 1.0
        bias = 2.0 * texel
        fx, fy = pa - 0.5, pb - 0.5
        ix, iy = torch.floor(fx), torch.floor(fy)
        wx, wy = fx - ix, fy - iy
        lit = torch.zeros_like(pd)
        for dx, dy, wgt in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
            occ = smz[frame, (iy.long() + dy).clamp(0, res - 1), (ix.long() + dx).clamp(0, res - 1)]
            lit = lit + wgt * (pd <= occ + bias).float()
        return lit

    def render(
        self,
        verts_cam: torch.Tensor,
        fx: float,
        width: int,
        height: int,
        principal: tuple[float, float] | None = None,
        background_u8: np.ndarray | None = None,
        clean_plate_u8: np.ndarray | None = None,
        extra_mask: np.ndarray | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = verts_cam.shape[0]
        s = max(1, int(self.opts.supersample))
        Hs, Ws = height * s, width * s
        per_frame = Hs * Ws * 48
        chunk = max(1, min(16, int((256 << 20) // max(1, per_frame))))

        img_out = torch.empty((T, height, width, 3), dtype=torch.float32)
        mask_out = torch.empty((T, height, width), dtype=torch.float32)
        depth_out = torch.empty((T, height, width, 3), dtype=torch.float32)

        k = _gaussian_kernel(s, self.device, torch.float32)
        cx_off = (s - 1) // 2
        tint = torch.as_tensor(_TINT, device=self.device)
        light_scale = _KEY_IRRADIANCE / math.pi
        nF = self.tris.shape[0]
        pcx, pcy = principal if principal is not None else (width / 2.0, height / 2.0)

        for t0 in range(0, T, chunk):
            v = verts_cam[t0 : t0 + chunk].to(self.device, torch.float32)
            B = v.shape[0]
            z = v[..., 2]
            xy = torch.stack([fx * v[..., 0] / z + pcx, fx * v[..., 1] / z + pcy], -1) * s
            buf = _rasterize(xy, z, self.tris, Hs, Ws, self.budget)
            hit = buf != _INT64_MAX
            gid = (buf & 0xFFFFFFFF).masked_fill(~hit, 0)
            pix = torch.nonzero(hit).squeeze(1)
            img = torch.zeros((B * Hs * Ws, 4), device=self.device)
            zbuf_pix = torch.zeros((B * Hs * Ws,), device=self.device)

            if pix.numel():
                g = gid[pix]
                frame = g // nF
                tri = self.tris[g % nF]
                py = (pix // Ws) % Hs
                px = pix % Ws
                bs = _barycentric(xy[frame[:, None], tri], px.float() + 0.5, py.float() + 0.5)
                zt = z[frame[:, None], tri]
                bp = bs / zt
                bp = bp / bp.sum(-1, keepdim=True)
                P = (bp[..., None] * v[frame[:, None], tri]).sum(1)
                zbuf_pix[pix] = P[:, 2]

                vn = _vertex_normals(v, self.tris)
                N = (bp[..., None] * vn[frame[:, None], tri]).sum(1)
                N = N / (N.norm(dim=-1, keepdim=True) + 1e-9)
                view = -P / (P.norm(dim=-1, keepdim=True) + 1e-9)
                if self.opts.two_sided:
                    N = torch.where(((N * view).sum(-1, keepdim=True) < 0), -N, N)
                facing = ((N * view).sum(-1, keepdim=True) > 0).float()

                if self.opts.style == "normals":
                    rgb = (N * torch.tensor([0.5, -0.5, -0.5], device=self.device) + 0.5).clamp(0, 1) ** 2.2 * facing
                elif self.opts.style == "depth":
                    z_vals = P[:, 2]
                    z_min, z_max = z_vals.amin(), z_vals.amax()
                    d_norm = 1.0 - (z_vals - z_min) / (z_max - z_min).clamp(min=1e-4)
                    rgb = d_norm.clamp(0, 1).pow(2.2).unsqueeze(-1).expand(-1, 3)
                elif self.tex is not None:
                    col = (bp[..., None] * self.vcol[tri]).sum(1)
                    fi = g % nF
                    uvp = (bp[..., None] * self.tri_uv[fi]).sum(1)
                    grid = torch.stack([uvp[:, 0] * 2 - 1, (1 - uvp[:, 1]) * 2 - 1], -1).view(1, 1, -1, 2)
                    texel = F.grid_sample(self.tex, grid, mode="bilinear", align_corners=True)[0, :, 0].T
                    col = torch.where(self.tri_skin[fi][:, None], texel, col)
                    lit = (N @ -self.light).clamp(min=0) * facing.squeeze(-1)
                    if self.opts.shadows:
                        lit = lit * (0.65 + 0.35 * self._shadow_factor(v, P, N, frame))
                    rgb = col * (0.76 + 0.28 * lit)[:, None]
                else:
                    col = (bp[..., None] * self.vcol[tri]).sum(1)
                    if self.opts.style == "studio_clay" and self.ambient == 0:
                        k_dir = torch.tensor([0.62, -0.42, -0.66], device=self.device, dtype=torch.float32)
                        k_dir = k_dir / k_dir.norm()
                        f_dir = torch.tensor([-0.75, 0.15, -0.64], device=self.device, dtype=torch.float32)
                        f_dir = f_dir / f_dir.norm()
                        key = (((N @ k_dir) + 0.18) / 1.18).clamp(min=0) * facing.squeeze(-1)
                        if self.opts.shadows:
                            key = key * (0.62 + 0.38 * self._shadow_factor(v, P, N, frame))
                        fill = (((N @ f_dir) + 0.25) / 1.25).clamp(min=0) * facing.squeeze(-1)
                        nv = (N * view).sum(-1).clamp(min=0)
                        rim = ((1.0 - nv).clamp(min=0) ** 3.0) * (0.35 + 0.65 * key) * facing.squeeze(-1)
                        sky = 0.5 + 0.5 * (-N[:, 1])
                        hvec = k_dir + view
                        hvec = hvec / (hvec.norm(dim=-1, keepdim=True) + 1e-9)
                        satin = ((N * hvec).sum(-1).clamp(min=0) ** 14) * 0.055 * facing.squeeze(-1)
                        warm_key = torch.tensor([1.03, 0.99, 0.94], device=self.device)
                        cool_fill = torch.tensor([0.92, 0.95, 1.00], device=self.device)
                        rgb = (
                            col * (0.78 * key[:, None] * warm_key + 0.22 * fill[:, None] * cool_fill + (0.09 * sky + 0.05)[:, None])
                            + (satin + 0.14 * rim)[:, None] * warm_key
                        )
                    elif self.opts.style in ("clay_gray", "mint_clay") and self.ambient == 0:
                        wrap = (((N @ -self.light) + 0.55) / 1.55).clamp(min=0) * facing.squeeze(-1)
                        if self.opts.shadows:
                            wrap = wrap * (0.80 + 0.20 * self._shadow_factor(v, P, N, frame))
                        nv = (N * view).sum(-1).clamp(min=0)
                        sky = 0.5 + 0.5 * (-N[:, 1])
                        rgb = col * (0.58 * wrap + 0.24 * nv + 0.18 * sky + 0.12)[:, None]
                    elif self.opts.style == "gnm_studio" and self.ambient == 0:
                        wrap = (((N @ -self.light) + 0.35) / 1.35).clamp(min=0) * facing.squeeze(-1)
                        if self.opts.shadows:
                            wrap = wrap * (0.35 + 0.65 * self._shadow_factor(v, P, N, frame))
                        nv = (N * view).sum(-1).clamp(min=0)
                        sky = 0.5 + 0.5 * (-N[:, 1])
                        hvec = -self.light + view
                        hvec = hvec / (hvec.norm(dim=-1, keepdim=True) + 1e-9)
                        spec = ((N * hvec).sum(-1).clamp(min=0) ** 40) * 0.10 * facing.squeeze(-1)
                        rgb = col * (wrap + 0.16 * nv + 0.06 * sky)[:, None] + spec[:, None]
                    else:
                        lit = (N @ -self.light).clamp(min=0) * facing.squeeze(-1)
                        if self.opts.shadows:
                            lit = lit * self._shadow_factor(v, P, N, frame)
                        rgb = col * (light_scale * lit + self.ambient)[:, None]

                img[pix, :3] = rgb
                img[pix, 3] = (bs * self.neck_fade[tri]).sum(1).clamp(0.0, 1.0) if self.neck_fade is not None else 1.0

            img = img.view(B, Hs, Ws, 4).permute(0, 3, 1, 2)
            kh = k.view(1, 1, 1, -1).repeat(4, 1, 1, 1)
            kv = k.view(1, 1, -1, 1).repeat(4, 1, 1, 1)
            r = k.numel() // 2
            img = F.conv2d(F.pad(img, (r, r, 0, 0)), kh, groups=4)
            img = F.conv2d(F.pad(img, (0, 0, r, r)), kv, groups=4)
            img = img[:, :, cx_off::s, cx_off::s][:, :, :height, :width].permute(0, 2, 3, 1)

            alpha = img[..., 3].clamp(0, 1)
            tint_k = 0.0 if (self.opts.style in ("normals", "depth", "gnm_studio", "studio_clay", "clay_gray", "mint_clay") or self.tex is not None or self.ambient > 0) else 0.09
            lin = (img[..., :3] + tint_k * alpha.unsqueeze(-1) * tint).clamp(0, 1)
            srgb = lin.pow(1.0 / 2.2).clamp(0, 1)

            z_center = zbuf_pix.view(B, Hs, Ws)[:, cx_off::s, cx_off::s][:, :height, :width]
            hit_c = z_center > 0
            d_chunk = torch.zeros((B, height, width), device=self.device)
            for bi in range(B):
                if hit_c[bi].any():
                    zv = z_center[bi][hit_c[bi]]
                    zmin, zmax = zv.amin(), zv.amax()
                    dn = 1.0 - (z_center[bi] - zmin) / (zmax - zmin).clamp(min=1e-4)
                    d_chunk[bi] = torch.where(hit_c[bi], dn.clamp(0, 1), torch.zeros_like(dn))
            depth_out[t0 : t0 + B] = d_chunk.unsqueeze(-1).expand(-1, -1, -1, 3).cpu()

            if self.opts.output_mode == "overlay" and background_u8 is not None:
                bg = torch.from_numpy(background_u8[t0 : t0 + B]).to(self.device, torch.float32) / 255.0
                comp = bg * (1.0 - alpha.unsqueeze(-1)) + srgb * alpha.unsqueeze(-1)
                img_out[t0 : t0 + B] = comp.clamp(0, 1).cpu()
                mask_out[t0 : t0 + B] = alpha.cpu()
            elif self.opts.output_mode == "head_cutout" and background_u8 is not None:
                comp_np, cmask_np = _head_cutout_composite(
                    background_u8[t0 : t0 + B],
                    srgb.cpu().numpy(),
                    alpha.cpu().numpy(),
                    self.opts,
                    clean_plate=clean_plate_u8,
                    extra_mask=extra_mask[t0 : t0 + B] if extra_mask is not None else None,
                )
                img_out[t0 : t0 + B] = torch.from_numpy(comp_np)
                mask_out[t0 : t0 + B] = torch.from_numpy(cmask_np)
            else:
                if self.opts.style == "normals":
                    bg_rgb = torch.tensor([0.5, 0.5, 1.0], device=self.device, dtype=torch.float32)
                    comp = srgb * alpha.unsqueeze(-1) + bg_rgb * (1.0 - alpha.unsqueeze(-1))
                elif self.opts.style == "studio_clay" and self.opts.background_color == "gray":
                    yy = torch.linspace(-1.0, 1.0, height, device=self.device)[:, None]
                    xx = torch.linspace(-1.0, 1.0, width, device=self.device)[None, :]
                    r2 = (xx * xx + (yy + 0.12) * (yy + 0.12)).clamp(max=1.8)
                    vig = (0.64 - 0.18 * r2).clamp(0.32, 0.68)[None, :, :, None]
                    bg_rgb = vig * torch.tensor([1.02, 0.99, 0.95], device=self.device)
                    comp = srgb * alpha.unsqueeze(-1) + bg_rgb * (1.0 - alpha.unsqueeze(-1))
                else:
                    fill_val = {"white": 1.0, "light_gray": 0.84, "gray": 0.58}.get(self.opts.background_color, 0.0)
                    comp = srgb * alpha.unsqueeze(-1) + fill_val * (1.0 - alpha.unsqueeze(-1))
                img_out[t0 : t0 + B] = comp.clamp(0, 1).cpu()
                mask_out[t0 : t0 + B] = alpha.cpu()

            if progress:
                progress(min(T, t0 + B), T)

        return img_out, mask_out, depth_out


def render_landmarks_sequence(
    gnm_data: GNMData,
    background_u8: np.ndarray | None = None,
    output_mode: str = "mesh_only",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T, H, W = gnm_data.num_frames, gnm_data.height, gnm_data.width
    img_out = torch.empty((T, H, W, 3), dtype=torch.float32)
    mask_out = torch.zeros((T, H, W), dtype=torch.float32)
    depth_out = torch.zeros((T, H, W, 3), dtype=torch.float32)
    palette = ((0, 255, 128), (255, 80, 80), (80, 180, 255), (255, 210, 60))

    for t in range(T):
        if output_mode == "overlay" and background_u8 is not None:
            canvas = background_u8[min(t, len(background_u8) - 1)].copy()
        else:
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
        m_canvas = np.zeros((H, W, 3), dtype=np.uint8)
        for ti, tr in enumerate(gnm_data.tracks):
            if not tr.valid[t] or tr.landmarks_2d is None:
                continue
            col = palette[ti % len(palette)]
            canvas = draw_landmarks_frame(canvas, tr.landmarks_2d[t], gnm_data.connectivity, landmark_color=col, line_color=col)
            m_canvas = draw_landmarks_frame(m_canvas, tr.landmarks_2d[t], gnm_data.connectivity, landmark_color=(255, 255, 255), line_color=(255, 255, 255))
        img_out[t] = torch.from_numpy(canvas.astype(np.float32) / 255.0)
        mask_out[t] = torch.from_numpy((m_canvas.max(axis=-1) > 0).astype(np.float32))
    return img_out, mask_out, depth_out
