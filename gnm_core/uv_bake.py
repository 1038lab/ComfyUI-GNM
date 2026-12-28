from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .pipeline import get_head_model
from .renderer import MeshTopology, _INT64_MAX, _barycentric, _rasterize, _vertex_normals
from .schema import GNMData


def _bake_single_frame_gpu(
    photo_u8: np.ndarray,
    verts_t: torch.Tensor,
    tris_t: torch.Tensor,
    tri_uv_t: torch.Tensor,
    skin_tri_ids: torch.Tensor,
    skin_v_mask: torch.Tensor,
    fx: float,
    principal: tuple[float, float],
    size: int,
    acc: torch.Tensor,
    wsum: torch.Tensor,
) -> torch.Tensor:
    dev = verts_t.device
    H, W = photo_u8.shape[:2]
    pcx, pcy = principal
    budget = 1 << 24 if dev.type == "cuda" else 1 << 22

    v = verts_t.unsqueeze(0)
    z = v[..., 2].clamp(min=1e-4)
    xy = torch.stack([fx * v[..., 0] / z + pcx, fx * v[..., 1] / z + pcy], dim=-1)

    vn = _vertex_normals(v, tris_t)[0]
    view = -verts_t / (verts_t.norm(dim=-1, keepdim=True) + 1e-9)
    facing = (((vn * view).sum(dim=-1) - 0.28) / 0.52).clamp(0.0, 1.0).pow(2)
    pts = xy[0]
    inside = (pts[:, 0] >= 1.0) & (pts[:, 0] < W - 1.0) & (pts[:, 1] >= 1.0) & (pts[:, 1] < H - 1.0)
    vis = facing * inside.float()

    buf = _rasterize(xy, z, tris_t, H, W, budget)
    zbuf = torch.where(buf != _INT64_MAX, (buf >> 32).to(torch.int32).view(torch.float32), torch.full((H * W,), 1e9, device=dev)).view(H, W)
    ix = pts[:, 0].round().long().clamp(0, W - 1)
    iy = pts[:, 1].round().long().clamp(0, H - 1)
    vis = vis * (verts_t[:, 2] <= zbuf[iy, ix] + 0.004).float()

    img = torch.from_numpy(photo_u8).to(dev, torch.float32) / 255.0
    v_rgb = img[iy, ix]
    skin_sel = skin_v_mask & (vis > 0.7)
    median_skin = v_rgb[skin_sel].median(dim=0).values if skin_sel.any() else torch.tensor([0.75, 0.60, 0.52], device=dev)

    s_tris = tris_t[skin_tri_ids]
    s_vis = vis[s_tris].amin(dim=-1)
    live = torch.nonzero(s_vis > 0.02).squeeze(1)
    if live.numel() == 0:
        return median_skin

    live_tris = s_tris[live]
    live_uv = tri_uv_t[skin_tri_ids[live]]
    n_live = live_tris.shape[0]
    uv_xy = torch.stack([live_uv[..., 0] * (size - 1), (1.0 - live_uv[..., 1]) * (size - 1)], dim=-1).reshape(1, n_live * 3, 2)
    uv_z = torch.ones((1, n_live * 3), dtype=torch.float32, device=dev)
    uv_idx = torch.arange(n_live * 3, dtype=torch.int64, device=dev).view(n_live, 3)

    uv_buf = _rasterize(uv_xy, uv_z, uv_idx, size, size, budget)
    hit = uv_buf != _INT64_MAX
    pix = torch.nonzero(hit).squeeze(1)
    if pix.numel() == 0:
        return median_skin

    f_id = (uv_buf[pix] & 0xFFFFFFFF).long()
    py = (pix // size).float() + 0.5
    px = (pix % size).float() + 0.5
    q = uv_xy[0, uv_idx[f_id]]
    bs = _barycentric(q, px, py)

    src_tri_pts = pts[live_tris[f_id]]
    sample_xy = (bs.unsqueeze(-1) * src_tri_pts).sum(dim=1)
    w_pix = (bs * vis[live_tris[f_id]]).sum(dim=1).clamp(0.0, 1.0)

    gx = (sample_xy[:, 0] / max(1.0, W - 1.0)) * 2.0 - 1.0
    gy = (sample_xy[:, 1] / max(1.0, H - 1.0)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(img.permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T

    acc_flat = acc.view(-1, 3)
    wsum_flat = wsum.view(-1)
    acc_flat[pix] += sampled * w_pix.unsqueeze(-1)
    wsum_flat[pix] += w_pix
    return median_skin


def bake_uv_texture(
    frames_u8: np.ndarray,
    gnm_data: GNMData,
    *,
    device: torch.device,
    resolution: int = 1024,
    frame_mode: str = "best_frontal",
    person_index: int = 0,
    num_blend_views: int = 5,
    mirror_fill: bool = True,
    edge_dilation_px: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not gnm_data.tracks:
        return torch.zeros((1, resolution, resolution, 3), dtype=torch.float32), torch.zeros((1, resolution, resolution), dtype=torch.float32)

    p_idx = max(0, min(int(person_index), len(gnm_data.tracks) - 1))
    tr = gnm_data.tracks[p_idx]
    valid_idx = np.flatnonzero(tr.valid)
    if len(valid_idx) == 0:
        valid_idx = np.array([0], dtype=np.int64)

    if frame_mode == "first_frame":
        chosen = [int(valid_idx[0])]
    elif frame_mode == "multi_view_blend":
        k = min(max(1, int(num_blend_views)), len(valid_idx))
        chosen = [int(i) for i in np.unique(valid_idx[np.linspace(0, len(valid_idx) - 1, k, dtype=np.int32)])]
    else:
        head_mag = np.linalg.norm(tr.rotations[valid_idx, 0, :], axis=-1)
        chosen = [int(valid_idx[int(np.argmin(head_mag))])]

    head = get_head_model(device=device)
    topo = MeshTopology.from_head(head)
    assert topo.triangle_uvs is not None and topo.triangle_udims is not None
    verts_all = head.evaluate_cam_vertices(
        tr.identity,
        tr.expression[chosen],
        tr.rotations[chosen],
        tr.translation[chosen],
        gnm_data.camera.extrinsics,
    ).to(device)
    tris_t = torch.as_tensor(topo.triangles, dtype=torch.int64, device=device)
    tri_uv_t = torch.as_tensor(topo.triangle_uvs, dtype=torch.float32, device=device)
    skin_tri_ids = torch.as_tensor(np.nonzero(topo.triangle_udims == 1001)[0], dtype=torch.int64, device=device)
    skin_v_mask = torch.as_tensor(topo.groups.get("skin_exterior", np.ones(len(topo.template), dtype=bool)), dtype=torch.bool, device=device)

    W, H = gnm_data.width, gnm_data.height
    acc = torch.zeros((resolution, resolution, 3), dtype=torch.float32, device=device)
    wsum = torch.zeros((resolution, resolution), dtype=torch.float32, device=device)
    medians = []

    for local_i, frame_i in enumerate(chosen):
        src = frames_u8[min(frame_i, len(frames_u8) - 1)]
        if src.shape[:2] != (H, W):
            src = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
        medians.append(
            _bake_single_frame_gpu(
                src, verts_all[local_i], tris_t, tri_uv_t, skin_tri_ids, skin_v_mask,
                gnm_data.camera.fx, gnm_data.camera.principal, resolution, acc, wsum,
            )
        )

    eps = 1e-4
    median_skin = torch.stack(medians, dim=0).median(dim=0).values
    observed = wsum > eps
    cov = observed.float()
    tex = torch.where(observed.unsqueeze(-1), acc / wsum.clamp(min=eps).unsqueeze(-1), torch.zeros_like(acc))

    if mirror_fill and observed.any():
        flipped_tex = torch.flip(tex, dims=[1])
        flipped_w = torch.flip(wsum, dims=[1])
        flipped_obs = flipped_w > eps

        dil_unobs = F.max_pool2d((~observed).float().unsqueeze(0).unsqueeze(0), 21, stride=1, padding=10) > 0.5
        seam_band = dil_unobs[0, 0] & observed & flipped_obs
        if seam_band.any():
            delta = (tex[seam_band] - flipped_tex[seam_band]).median(dim=0).values.clamp(-0.22, 0.22)
            flipped_tex = (flipped_tex + delta.view(1, 1, 3)).clamp(0.0, 1.0)

        w_conf = (wsum / 0.15).clamp(0.0, 1.0)
        w_smooth = w_conf.unsqueeze(0).unsqueeze(0)
        for _ in range(5):
            w_smooth = F.avg_pool2d(w_smooth, 11, stride=1, padding=5)
        alpha_obs = (w_smooth[0, 0] * 2.0 - 1.0).clamp(0.0, 1.0)
        alpha_obs = torch.where(observed, alpha_obs, torch.zeros_like(alpha_obs))

        both = observed & flipped_obs
        tex = torch.where(
            both.unsqueeze(-1),
            tex * alpha_obs.unsqueeze(-1) + flipped_tex * (1.0 - alpha_obs.unsqueeze(-1)),
            torch.where((~observed & flipped_obs).unsqueeze(-1), flipped_tex, tex),
        )
        wsum = torch.where(~observed & flipped_obs, flipped_w, wsum)

    valid = (wsum > eps).float()
    dil_steps = int(edge_dilation_px) * max(1, resolution // 256)
    if dil_steps > 0 and valid.any() and (valid < 0.5).any():
        t_ch = tex.permute(2, 0, 1).unsqueeze(0)
        v_ch = valid.unsqueeze(0).unsqueeze(0)
        for _ in range(dil_steps):
            num = F.avg_pool2d(t_ch * v_ch, 3, stride=1, padding=1)
            den = F.avg_pool2d(v_ch, 3, stride=1, padding=1)
            grow = (v_ch < 0.5) & (den > 1e-6)
            t_ch = torch.where(grow, num / den.clamp(min=1e-6), t_ch)
            v_ch = torch.where(grow, torch.ones_like(v_ch), v_ch)
        tex = t_ch[0].permute(1, 2, 0)
        valid = v_ch[0, 0]

    tex = torch.where(valid.unsqueeze(-1) > 0.5, tex, median_skin.view(1, 1, 3))
    return tex.clamp(0.0, 1.0).unsqueeze(0).cpu(), cov.unsqueeze(0).cpu()
