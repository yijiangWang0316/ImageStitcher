"""阶段 5：GPU/CPU 2D 与 3D 亚像素无缝接缝融合模块。

支持 6 种覆盖不同光学模态需求的融合策略：
- `feather`：升余弦距边界羽化权重融合（经典荧光拼接主力）；
- `overlap_cosine`：按实际相邻重叠宽度自适应匹配的余弦交叉淡入淡出；
- `linear`：线性斜坡过渡；
- `multiband`：归一化卷积 Burt-Adelson 多频段拉普拉斯金字塔融合（高低频分离，消除低频晕轮）；
- `poisson`：傅里叶亚像素移位、独立噪声感知的梯度增益与分连通域屏蔽泊松求解；
- `overwrite`：直接硬覆盖（仅用于快速几何预览与消融基准）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .grid_layout import geometric_coverage, interpolate_volume_slice

SUPPORTED_BLEND_MODES = ("feather", "overlap_cosine", "linear", "multiband", "poisson", "overwrite")


def build_raised_cosine_weights(
    height: int,
    width: int,
    *,
    feather_fraction: float = 0.20,
    device: torch.device | str = "cpu",
    min_weight: float = 1e-4,
) -> torch.Tensor:
    """构造二维可分离升余弦距边界羽化枕形权重（边界处一阶导数为 0，平滑过渡）。"""
    dev = torch.device(device)
    by = max(2.0, float(height) * float(np.clip(feather_fraction, 0.02, 0.5)))
    bx = max(2.0, float(width) * float(np.clip(feather_fraction, 0.02, 0.5)))

    ys = torch.arange(height, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(width, device=dev, dtype=torch.float32) + 0.5
    dy = torch.minimum(ys, float(height) - ys)
    dx = torch.minimum(xs, float(width) - xs)

    wy = torch.sin(0.5 * torch.pi * torch.clamp(dy / by, 0.0, 1.0)).pow(2)
    wx = torch.sin(0.5 * torch.pi * torch.clamp(dx / bx, 0.0, 1.0)).pow(2)
    return torch.clamp(wy[:, None] * wx[None, :], min=min_weight)


def build_distance_pillow(height: int, width: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """构造切比雪夫距边界距离图，用于生成各视野的 Voronoi 中分接缝掩膜。"""
    dev = torch.device(device)
    ys = torch.arange(height, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(width, device=dev, dtype=torch.float32) + 0.5
    dy = torch.minimum(ys, float(height) - ys)
    dx = torch.minimum(xs, float(width) - xs)
    return torch.minimum(dy[:, None], dx[None, :])


def _shift_subpixel_zyx(
    tensor_zyx: torch.Tensor,
    frac_y: float,
    frac_x: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """利用双线性散射（splatting）将 `(B, H, W)` 张量亚像素移位至 `(B, H+1, W+1)` 画布块。"""
    _, h, w = tensor_zyx.shape
    dev = tensor_zyx.device
    padded = F.pad(tensor_zyx, (1, 1, 1, 1), mode="constant", value=0.0)
    mask = F.pad(torch.ones((1, h, w), device=dev, dtype=torch.float32), (1, 1, 1, 1), mode="constant", value=0.0)

    wy1 = float(frac_y)
    wy0 = 1.0 - wy1
    wx1 = float(frac_x)
    wx0 = 1.0 - wx1

    p00 = padded[:, 1 : h + 2, 1 : w + 2]
    p01 = padded[:, 1 : h + 2, 0 : w + 1]
    p10 = padded[:, 0 : h + 1, 1 : w + 2]
    p11 = padded[:, 0 : h + 1, 0 : w + 1]
    shifted = (wy0 * wx0) * p00 + (wy0 * wx1) * p01 + (wy1 * wx0) * p10 + (wy1 * wx1) * p11

    m00 = mask[:, 1 : h + 2, 1 : w + 2]
    m01 = mask[:, 1 : h + 2, 0 : w + 1]
    m10 = mask[:, 0 : h + 1, 1 : w + 2]
    m11 = mask[:, 0 : h + 1, 0 : w + 1]
    shifted_mask = (wy0 * wx0) * m00 + (wy0 * wx1) * m01 + (wy1 * wx0) * m10 + (wy1 * wx1) * m11
    return shifted, shifted_mask


def _resample_tile_z(tile_zyx: torch.Tensor, shift_z: float) -> tuple[torch.Tensor, torch.Tensor]:
    """按连续轴向偏移 `shift_z` 对三维视野 `(Z, H, W)` 执行线性重采样，并返回边界权重。"""
    z_dim = tile_zyx.shape[0]
    dev = tile_zyx.device
    if z_dim <= 1 or abs(shift_z) < 1e-4:
        return tile_zyx, torch.ones((z_dim, 1, 1), device=dev, dtype=torch.float32)

    z_out = torch.arange(z_dim, device=dev, dtype=torch.float32)
    z_src = z_out - float(shift_z)
    in_bounds = (z_src >= -0.5) & (z_src <= float(z_dim - 1) + 0.5)
    z_clamped = torch.clamp(z_src, 0.0, float(z_dim - 1))
    z0 = torch.floor(z_clamped).long()
    z1 = torch.clamp(z0 + 1, max=z_dim - 1)
    wz = (z_clamped - z0.float()).view(-1, 1, 1)
    interp = (1.0 - wz) * tile_zyx[z0] + wz * tile_zyx[z1]
    # 越界末端保留极小兜底权重 1e-3，避免仅被单视野覆盖的边缘焦面出现空洞
    z_weight = torch.where(in_bounds, torch.ones_like(z_out), torch.full_like(z_out, 1e-3)).view(-1, 1, 1)
    return interp, z_weight


def _blur_2d_5tap(x_bchw: torch.Tensor) -> torch.Tensor:
    """可分离 Burt-Adelson 五抽头二项式低通滤波 `[1, 4, 6, 4, 1] / 16`。"""
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x_bchw.device, dtype=x_bchw.dtype) / 16.0
    c = x_bchw.shape[1]
    kh = k.view(1, 1, 1, 5).expand(c, 1, 1, 5)
    kv = k.view(1, 1, 5, 1).expand(c, 1, 5, 1)
    h, w = x_bchw.shape[-2], x_bchw.shape[-1]
    px = min(2, max(w - 1, 0))
    py = min(2, max(h - 1, 0))
    out = x_bchw
    if px == 2:
        out = F.conv2d(F.pad(out, (2, 2, 0, 0), mode="reflect"), kh, groups=c)
    if py == 2:
        out = F.conv2d(F.pad(out, (0, 0, 2, 2), mode="reflect"), kv, groups=c)
    return out


def _downsample_2x(x_bchw: torch.Tensor) -> torch.Tensor:
    """金字塔二级降采样。"""
    blurred = _blur_2d_5tap(x_bchw)
    return blurred[:, :, ::2, ::2]


def _upsample_to(x_bchw: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """双线性上采样至精确目标分辨率，兼容任意奇偶画布尺寸。"""
    return F.interpolate(x_bchw, size=target_hw, mode="bilinear", align_corners=False)


@dataclass(frozen=True)
class _MultibandContext:
    """跨全部 Z 层复用的二维多频段金字塔空间上下文（权重金字塔、掩膜金字塔与落位信息）。"""

    n_levels: int
    level_hws: list[tuple[int, int]]
    tile_placements: list[tuple[int, int, float, float, int, int, int, int]]
    w_pyrs: list[list[torch.Tensor]]
    m_pyrs: list[list[torch.Tensor]]
    cov_sum: torch.Tensor


def _prepare_multiband_context(
    n_tiles: int,
    tile_hw: tuple[int, int],
    pos_xy: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    feather_fraction: float,
    pyramid_levels: int,
    device: torch.device,
    tile_weights: Sequence[float] | None = None,
    masks: list[np.ndarray] | None = None,
) -> _MultibandContext:
    """一次性预计算全部视野的二维覆盖掩膜、Voronoi 优势区与多频段归一化权重金字塔。"""
    h, w = tile_hw
    max_lvl_by_dim = max(1, int(np.floor(np.log2(max(min(h, w) // 16, 2)))))
    n_levels = int(np.clip(pyramid_levels, 1, min(6, max_lvl_by_dim)))
    tw_arr = (
        np.ones(n_tiles, dtype=np.float32)
        if tile_weights is None
        else np.clip(np.asarray(tile_weights, dtype=np.float32), 1e-6, 1e6)
    )

    dist_pillow = build_distance_pillow(h, w, device=device)
    taper_w = build_raised_cosine_weights(h, w, feather_fraction=max(feather_fraction, 0.14), device=device)

    foot_masks: list[torch.Tensor] = []
    taper_masks: list[torch.Tensor] = []
    dist_canvas = torch.full((n_tiles, out_h, out_w), -1.0, device=device, dtype=torch.float32)
    cov_sum = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)

    tile_placements: list[tuple[int, int, float, float, int, int, int, int]] = []
    for k in range(n_tiles):
        py, px = float(pos_xy[k, 0]), float(pos_xy[k, 1])
        iy, ix = int(np.floor(py)), int(np.floor(px))
        fy, fx = py - iy, px - ix

        valid = None if masks is None else torch.as_tensor(masks[k], device=device)
        taper = taper_w if valid is None else taper_w * valid
        dist = dist_pillow if valid is None else dist_pillow * valid
        m_k = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)
        t_k = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)
        if fy < 1e-6 and fx < 1e-6:
            y1, x1 = min(iy + h, out_h), min(ix + w, out_w)
            sh, sw = y1 - iy, x1 - ix
            m_k[iy:y1, ix:x1] = 1.0 if valid is None else valid[:sh, :sw]
            t_k[iy:y1, ix:x1] = taper[:sh, :sw]
            score = dist if valid is None else torch.where(valid, dist, -1.0)
            dist_canvas[k, iy:y1, ix:x1] = score[:sh, :sw]
            tile_placements.append((iy, ix, 0.0, 0.0, y1, x1, sh, sw))
        else:
            sh_d, sh_m = _shift_subpixel_zyx(dist.unsqueeze(0), fy, fx)
            sh_t, _ = _shift_subpixel_zyx(taper.unsqueeze(0), fy, fx)
            if valid is not None:
                sh_m, _ = _shift_subpixel_zyx(valid.float()[None], fy, fx)
            y1, x1 = min(iy + h + 1, out_h), min(ix + w + 1, out_w)
            sh, sw = y1 - iy, x1 - ix
            mk_patch = torch.clamp(sh_m[0, :sh, :sw], 0.0, 1.0)
            m_k[iy:y1, ix:x1] = mk_patch
            t_k[iy:y1, ix:x1] = sh_t[0, :sh, :sw]
            dist_canvas[k, iy:y1, ix:x1] = torch.where(
                mk_patch > 1e-6, sh_d[0, :sh, :sw] / torch.clamp(mk_patch, min=1e-6), torch.full_like(mk_patch, -1.0)
            )
            tile_placements.append((iy, ix, fy, fx, y1, x1, sh, sw))
        foot_masks.append(m_k)
        taper_masks.append(t_k)
        cov_sum += m_k
        if tile_weights is not None:
            tw_k = float(tw_arr[k])
            dist_canvas[k] = torch.where(dist_canvas[k] >= 0.0, dist_canvas[k] * tw_k, dist_canvas[k])

    # 构造带平局均分的 Voronoi 优势掩膜（任意被覆盖像素上各视野权重之和严格为 1）
    max_d = dist_canvas.max(dim=0, keepdim=True).values
    is_win = (dist_canvas >= (max_d - 1e-4)) & (dist_canvas >= 0.0)
    win_cnt = torch.clamp(is_win.float().sum(dim=0, keepdim=True), min=1.0)
    voronoi = is_win.float() / win_cnt

    level_hws: list[tuple[int, int]] = [(out_h, out_w)]
    cur_h, cur_w = out_h, out_w
    for _ in range(n_levels):
        cur_h = (cur_h + 1) // 2
        cur_w = (cur_w + 1) // 2
        level_hws.append((cur_h, cur_w))

    w_pyrs: list[list[torch.Tensor]] = []
    m_pyrs: list[list[torch.Tensor]] = []
    for k in range(n_tiles):
        wk_list = [voronoi[k : k + 1].unsqueeze(0)]
        tk_cur = taper_masks[k : k + 1][0].unsqueeze(0).unsqueeze(0)
        mk_list = [foot_masks[k : k + 1][0].unsqueeze(0).unsqueeze(0)]
        tk_list = [tk_cur]
        for _ in range(n_levels):
            wk_list.append(_downsample_2x(wk_list[-1]))
            mk_list.append(_downsample_2x(mk_list[-1]))
            tk_list.append(_downsample_2x(tk_list[-1]))
        # 高/中频细节按平滑后的 Voronoi 切换（避免重影），最粗低频残差层改用全宽羽化权重以平滑过渡低频晕轮
        tw_k = float(tw_arr[k])
        mod_w = []
        for l_idx in range(n_levels):
            w_raw = wk_list[l_idx] * torch.clamp(tk_list[l_idx], min=1e-8) * (mk_list[l_idx] > 1e-6).float() * tw_k
            mod_w.append(w_raw)
        mod_w.append(torch.clamp(tk_list[n_levels], min=1e-8) * (mk_list[n_levels] > 1e-6).float() * tw_k)
        w_pyrs.append(mod_w)
        m_pyrs.append(mk_list)

    raw_sums = [sum(w_pyrs[k][l_idx] for k in range(n_tiles)) for l_idx in range(n_levels + 1)]
    for k in range(n_tiles):
        for l_idx in range(n_levels + 1):
            denom_l = raw_sums[l_idx]
            w_pyrs[k][l_idx] = torch.where(
                denom_l > 1e-18,
                w_pyrs[k][l_idx] / torch.clamp(denom_l, min=1e-18),
                torch.zeros_like(denom_l),
            )

    return _MultibandContext(
        n_levels=n_levels,
        level_hws=level_hws,
        tile_placements=tile_placements,
        w_pyrs=w_pyrs,
        m_pyrs=m_pyrs,
        cov_sum=cov_sum,
    )


def _extract_tile_z_chunk(
    tile: np.ndarray,
    z_start: int,
    z_end: int,
    *,
    is_3d: bool,
    has_z_shift: bool,
    shift_z: float,
    z_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """按需抽取单个视野在 `[z_start, z_end)` 区间的切片（含轴向 Z 亚层插值）并一次性送入目标设备。"""
    arr = np.asarray(tile, dtype=np.float32)
    if not is_3d:
        return torch.from_numpy(arr[None, :, :]).to(device=device, dtype=torch.float32)
    if not has_z_shift:
        return torch.from_numpy(np.ascontiguousarray(arr[z_start:z_end])).to(device=device, dtype=torch.float32)
    z_out_c = np.arange(z_start, z_end, dtype=np.float32)
    z_src_c = np.clip(z_out_c - float(shift_z), 0.0, float(z_dim - 1))
    z0 = np.floor(z_src_c).astype(np.int64)
    z1 = np.minimum(z0 + 1, z_dim - 1)
    wz = (z_src_c - z0)[:, None, None].astype(np.float32)
    interp_np = (1.0 - wz) * arr[z0] + wz * arr[z1]
    return torch.from_numpy(np.ascontiguousarray(interp_np)).to(device=device, dtype=torch.float32)


def _accumulate_multiband_tile_gpu(
    acc_lap: list[torch.Tensor],
    chunk_t: torch.Tensor,
    k: int,
    ctx: _MultibandContext,
) -> None:
    """将单个视野的当前 Z-chunk 在 GPU 上分解为归一化卷积拉普拉斯金字塔并累加至 `acc_lap`。"""
    out_h, out_w = ctx.level_hws[0]
    iy, ix, fy, fx, y1, x1, sh, sw = ctx.tile_placements[k]
    bz = chunk_t.shape[0]

    canvas_k = torch.zeros((bz, 1, out_h, out_w), device=chunk_t.device, dtype=torch.float32)
    if fy < 1e-6 and fx < 1e-6:
        canvas_k[:, 0, iy:y1, ix:x1] = chunk_t[:, :sh, :sw]
    else:
        shifted_k, _ = _shift_subpixel_zyx(chunk_t, fy, fx)
        canvas_k[:, 0, iy:y1, ix:x1] = shifted_k[:, :sh, :sw]

    # 归一化卷积高斯金字塔 G_l = down(num_l) / clamp(down(mask_l), eps)，数学上彻底消除边缘渗黑
    num_cur = canvas_k
    m_pyr_k = ctx.m_pyrs[k]
    w_pyr_k = ctx.w_pyrs[k]
    g_pyr: list[torch.Tensor] = [
        torch.where(m_pyr_k[0] > 1e-8, num_cur / torch.clamp(m_pyr_k[0], min=1e-8), torch.zeros_like(num_cur))
    ]
    for l_idx in range(ctx.n_levels):
        num_cur = _downsample_2x(num_cur)
        mk_l = m_pyr_k[l_idx + 1]
        g_l = torch.where(mk_l > 1e-8, num_cur / torch.clamp(mk_l, min=1e-8), torch.zeros_like(num_cur))
        g_pyr.append(g_l)

    for l_idx in range(ctx.n_levels):
        up_next = _upsample_to(g_pyr[l_idx + 1], ctx.level_hws[l_idx])
        acc_lap[l_idx] += (g_pyr[l_idx] - up_next) * w_pyr_k[l_idx]
    acc_lap[ctx.n_levels] += g_pyr[ctx.n_levels] * w_pyr_k[ctx.n_levels]


def _collapse_multiband_chunk_gpu(acc_lap: list[torch.Tensor], ctx: _MultibandContext) -> torch.Tensor:
    """在 GPU 上由粗到细重构当前 Z-chunk 的融合拉普拉斯金字塔，返回 `(bz, H, W)` 张量。"""
    recon = acc_lap[ctx.n_levels]
    for l_idx in range(ctx.n_levels - 1, -1, -1):
        recon = _upsample_to(recon, ctx.level_hws[l_idx]) + acc_lap[l_idx]
    covered_mask = (ctx.cov_sum > 1e-6).unsqueeze(0).unsqueeze(0)
    return torch.where(covered_mask, recon, torch.zeros_like(recon))[:, 0]


def _group_z_runs_by_validity(
    z_dim: int,
    pos_z: np.ndarray,
    tw_arr: np.ndarray,
    *,
    has_z_shift: bool,
    tile_weights_per_z: np.ndarray | None = None,
) -> list[tuple[int, int, tuple[float, ...]]]:
    """按逐层 Z 有效性与视野权重将 `[0, z_dim)` 合并为连续同权区间，统一内存与流式引擎的端层规则。

    有效层判定与 `_resample_tile_z` / `LazyZTileReader.get_interpolated_slice` 严格一致：
    `-0.5 <= z - shift_z <= (z_dim - 1) + 0.5` 时权重为 `1.0`，否则为 `1e-3`。
    """
    n_tiles = int(tw_arr.shape[0])
    if (not has_z_shift) and tile_weights_per_z is None:
        return [(0, int(z_dim), tuple(float(tw_arr[k]) for k in range(n_tiles)))]

    runs: list[tuple[int, int, tuple[float, ...]]] = []
    cur_start = 0
    cur_key: tuple[float, ...] | None = None
    cur_w: tuple[float, ...] | None = None
    hi = float(z_dim - 1) + 0.5

    for z in range(int(z_dim)):
        if tile_weights_per_z is not None:
            eff = tuple(
                float(tw_arr[k]) * float(max(float(tile_weights_per_z[z, k]), 1e-6)) for k in range(n_tiles)
            )
        else:
            vals: list[float] = []
            for k in range(n_tiles):
                z_src = float(z) - float(pos_z[k])
                zw = 1.0 if (-0.5 <= z_src <= hi) else 1e-3
                vals.append(float(tw_arr[k]) * zw)
            eff = tuple(vals)
        key = tuple(round(v, 10) for v in eff)
        if cur_key is None:
            cur_start = z
            cur_key = key
            cur_w = eff
        elif key != cur_key:
            assert cur_w is not None
            runs.append((cur_start, z, cur_w))
            cur_start = z
            cur_key = key
            cur_w = eff
    if cur_w is not None:
        runs.append((cur_start, int(z_dim), cur_w))
    return runs


def _assemble_multiband_zyx(
    tiles: list[np.ndarray],
    pos_z: np.ndarray,
    pos_xy: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    is_3d: bool,
    feather_fraction: float,
    pyramid_levels: int,
    device: torch.device,
    tile_weights: Sequence[float] | None = None,
    tile_weights_per_z: np.ndarray | None = None,
    masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """归一化卷积 Burt-Adelson 多频段拉普拉斯金字塔融合（按 Z 有效性区间与显存块流式计算）。"""
    first = np.asarray(tiles[0], dtype=np.float32)
    z_dim = first.shape[0] if is_3d else 1
    h, w = first.shape[-2], first.shape[-1]
    n_tiles = len(tiles)
    tw_arr = (
        np.ones(n_tiles, dtype=np.float32)
        if tile_weights is None
        else np.clip(np.asarray(tile_weights, dtype=np.float32), 1e-6, 1e6)
    )

    has_z_shift = bool(is_3d and np.max(np.abs(pos_z)) >= 1e-4)
    z_runs = _group_z_runs_by_validity(
        z_dim, pos_z, tw_arr, has_z_shift=has_z_shift, tile_weights_per_z=tile_weights_per_z if is_3d else None
    )
    chunk_z = 1 if not is_3d else max(1, min(z_dim, int(48_000_000 // max(out_h * out_w, 1))))
    out_np = np.zeros((z_dim, out_h, out_w), dtype=np.float32)
    weight_np: np.ndarray | None = None

    for run_start, run_end, eff_w in z_runs:
        use_tw = None if all(abs(v - 1.0) < 1e-9 for v in eff_w) else eff_w
        ctx = _prepare_multiband_context(
            n_tiles,
            (h, w),
            pos_xy,
            out_h,
            out_w,
            feather_fraction=feather_fraction,
            pyramid_levels=pyramid_levels,
            device=device,
            tile_weights=use_tw,
            masks=masks,
        )
        if weight_np is None:
            weight_np = ctx.cov_sum.cpu().numpy()

        for z_start in range(run_start, run_end, chunk_z):
            z_end = min(run_end, z_start + chunk_z)
            bz = z_end - z_start

            acc_lap: list[torch.Tensor] = [
                torch.zeros((bz, 1, lh, lw), device=device, dtype=torch.float32) for (lh, lw) in ctx.level_hws
            ]
            for k in range(n_tiles):
                chunk_t = _extract_tile_z_chunk(
                    tiles[k],
                    z_start,
                    z_end,
                    is_3d=is_3d,
                    has_z_shift=has_z_shift,
                    shift_z=float(pos_z[k]),
                    z_dim=z_dim,
                    device=device,
                )
                _accumulate_multiband_tile_gpu(acc_lap, chunk_t, k, ctx)

            blended = _collapse_multiband_chunk_gpu(acc_lap, ctx)
            out_np[z_start:z_end] = torch.where(ctx.cov_sum > 1e-6, blended, 0.).cpu().numpy()
        del ctx

    assert weight_np is not None
    return (out_np if is_3d else out_np[0]), weight_np


@dataclass(frozen=True)
class _PoissonDCTPlan:
    """跨全部 Z-chunk 复用的 2D DCT-II 旋转相位与齐次 Neumann 屏蔽泊松特征值分母。"""

    lam: float
    fwd_phase_h: torch.Tensor
    fwd_phase_w: torch.Tensor
    inv_phase_h: torch.Tensor
    inv_phase_w: torch.Tensor
    denom: torch.Tensor


def _build_poisson_dct_plan(h: int, w: int, screen_len_px: float, device: torch.device) -> _PoissonDCTPlan:
    """一次性预计算 DCT-II / IDCT-II 相位表与 2D 屏蔽泊松特征值，避免在每个 Z 块中重复构造。"""
    lam = (2.0 * float(np.pi) / max(float(screen_len_px), 16.0)) ** 2
    ky = torch.arange(h, device=device, dtype=torch.float32)
    kx = torch.arange(w, device=device, dtype=torch.float32)
    fwd_phase_h = torch.exp(-1j * np.pi * ky / (2.0 * float(h)))
    fwd_phase_w = torch.exp(-1j * np.pi * kx / (2.0 * float(w)))
    inv_phase_h = torch.exp(1j * np.pi * ky / (2.0 * float(h)))
    inv_phase_w = torch.exp(1j * np.pi * kx / (2.0 * float(w)))
    # 使用精确半角恒等式 2 - 2*cos(theta) == 4*sin^2(theta/2) 并在 float64 下求特征值，
    # 彻底避免超宽画布（>= 16384 px）在 float32 下发生 1 - cos(theta) -> 0 的灾难性相消。
    ky64 = torch.arange(h, device=device, dtype=torch.float64)
    kx64 = torch.arange(w, device=device, dtype=torch.float64)
    sy = torch.sin((0.5 * float(np.pi) / float(h)) * ky64)
    sx = torch.sin((0.5 * float(np.pi) / float(w)) * kx64)
    denom = ((4.0 * sy * sy)[:, None] + (4.0 * sx * sx)[None, :] + float(lam)).to(dtype=torch.float32)
    return _PoissonDCTPlan(
        lam=lam,
        fwd_phase_h=fwd_phase_h,
        fwd_phase_w=fwd_phase_w,
        inv_phase_h=inv_phase_h,
        inv_phase_w=inv_phase_w,
        denom=denom,
    )


def _dct1d_type2(x: torch.Tensor, phase: torch.Tensor | None = None) -> torch.Tensor:
    """基于 Makhoul 偶奇重排的精确 1D Type-II 离散余弦变换（CPU/CUDA 原生支持）。"""
    n = x.shape[-1]
    v = torch.cat([x[..., ::2], x[..., 1::2].flip(-1)], dim=-1)
    if phase is None:
        k = torch.arange(n, device=x.device, dtype=torch.float32)
        phase = torch.exp(-1j * np.pi * k / (2.0 * float(n)))
    return (torch.fft.fft(v, dim=-1) * phase).real


def _idct1d_type2(x_dct: torch.Tensor, phase: torch.Tensor | None = None) -> torch.Tensor:
    """精确 1D 逆 Type-II 离散余弦变换（与 `_dct1d_type2` 互逆精度达 ~1e-6）。"""
    n = x_dct.shape[-1]
    if phase is None:
        k = torch.arange(n, device=x_dct.device, dtype=torch.float32)
        phase = torch.exp(1j * np.pi * k / (2.0 * float(n)))
    x_rev = torch.cat([torch.zeros_like(x_dct[..., :1]), x_dct[..., 1:].flip(-1)], dim=-1)
    w_spec = torch.complex(x_dct, -x_rev) * phase
    v = torch.fft.ifft(w_spec, dim=-1).real
    out = torch.empty_like(x_dct)
    out[..., ::2] = v[..., : (n + 1) // 2]
    out[..., 1::2] = v[..., (n + 1) // 2 :].flip(-1)
    return out


def _solve_screened_poisson_2d(
    gy: torch.Tensor,
    gx: torch.Tensor,
    u_base: torch.Tensor,
    *,
    screen_len_px: float,
    plan: _PoissonDCTPlan | None = None,
) -> torch.Tensor:
    """齐次 Neumann 边界 2D 屏蔽泊松方程闭式 DCT-II 求解器：(-Delta + lam) U = -div(g) + lam * U_base。"""
    _, h, w = u_base.shape
    if plan is None:
        plan = _build_poisson_dct_plan(h, w, screen_len_px, u_base.device)

    # 计算离散负散度 -div(g)，对应前向差分梯度算子的严格伴随转置
    rhs = torch.zeros_like(u_base)
    rhs[:, :-1, :] -= gy
    rhs[:, 1:, :] += gy
    rhs[:, :, :-1] -= gx
    rhs[:, :, 1:] += gx

    # 屏蔽系数 lam 将波长大于 screen_len_px 的超低频定量折射率锚定至多频段基线
    rhs.add_(u_base, alpha=plan.lam)

    rhs_dct = _dct1d_type2(_dct1d_type2(rhs, plan.fwd_phase_w).transpose(-1, -2), plan.fwd_phase_h).transpose(-1, -2)
    del rhs
    rhs_dct.div_(plan.denom[None, :, :])
    return _idct1d_type2(_idct1d_type2(rhs_dct, plan.inv_phase_w).transpose(-1, -2), plan.inv_phase_h).transpose(-1, -2)


def _build_fft_shift_phase(
    h: int,
    w: int,
    dy_frac: float,
    dx_frac: float,
    device: torch.device,
) -> tuple[int, torch.Tensor | None]:
    """预计算单视野全通傅里叶亚像素移位的频域相位因子，避免在每个 Z-chunk 重复构建频率网格。"""
    pad = min(16, max(4, min(h, w) // 8))
    if abs(dy_frac) < 1e-4 and abs(dx_frac) < 1e-4:
        return pad, None
    hp = h + 2 * pad
    wp = w + 2 * pad
    ky = torch.fft.fftfreq(hp, device=device, dtype=torch.float32)[:, None]
    kx = torch.fft.rfftfreq(wp, device=device, dtype=torch.float32)[None, :]
    phase = torch.exp(-2j * np.pi * (ky * float(dy_frac) + kx * float(dx_frac)))
    return pad, phase


def _fft_shift_2d_batch(
    vol_zhw: torch.Tensor,
    dy_frac: float,
    dx_frac: float,
    *,
    cached_pad_phase: tuple[int, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """全通幺正二维傅里叶亚像素移位（|H(w)| === 1.0，零双线性低通模糊与零噪声方差衰减）。"""
    if cached_pad_phase is not None:
        pad, phase = cached_pad_phase
        if phase is None:
            return vol_zhw
    else:
        if abs(dy_frac) < 1e-4 and abs(dx_frac) < 1e-4:
            return vol_zhw
        _, h, w = vol_zhw.shape
        pad, phase = _build_fft_shift_phase(h, w, dy_frac, dx_frac, vol_zhw.device)
        assert phase is not None
    x = F.pad(vol_zhw.unsqueeze(1), (pad, pad, pad, pad), mode="reflect").squeeze(1)
    _, hp, wp = x.shape
    shifted = torch.fft.irfft2(torch.fft.rfft2(x) * phase[None, :, :], s=(hp, wp))
    return shifted[:, pad:-pad, pad:-pad]


def _box_mean_2d_batch(vol_zhw: torch.Tensor, ksize: int) -> torch.Tensor:
    """对 `(Z, H, W)` 批次执行反射边界局部二维均值滤波。"""
    p = ksize // 2
    return F.avg_pool2d(
        F.pad(vol_zhw.unsqueeze(1), (p, p, p, p), mode="reflect"), kernel_size=ksize, stride=1
    ).squeeze(1)


def _estimate_overlap_feather_fraction(
    pos_xy: np.ndarray,
    h: int,
    w: int,
    fallback: float,
) -> float:
    """从已求解的相邻视野间距自动推断实际重叠带宽度比例。"""
    if len(pos_xy) < 2:
        return float(np.clip(fallback, 0.04, 0.45))
    dists: list[float] = []
    for a in range(len(pos_xy)):
        for b in range(a + 1, len(pos_xy)):
            dy = abs(float(pos_xy[b, 0] - pos_xy[a, 0]))
            dx = abs(float(pos_xy[b, 1] - pos_xy[a, 1]))
            if dy < h and dx < w:
                if dy > dx and (h - dy) > 4:
                    dists.append((h - dy) / float(h))
                elif dx >= dy and (w - dx) > 4:
                    dists.append((w - dx) / float(w))
    ov_est = min(dists) if dists else fallback
    return float(np.clip(ov_est * 0.95, 0.04, 0.45))


def _noise_aware_gain(
    e_avg: torch.Tensor,
    hf: torch.Tensor,
    total: torch.Tensor,
    squared: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Use the independent part of gradient power to attenuate contrast recovery."""
    e_lin = _box_mean_2d_batch(hf.square(), window)
    independent = 1 - squared / total.square().clamp_min(1e-30)  # 1 - 1/W_eff
    noise = (e_avg - e_lin).clamp_min(0) / independent.clamp_min(1e-6)
    rho = (1 - noise / e_avg.clamp_min(1e-20)).clamp(0, 1)
    g = (e_avg / e_lin.clamp_min(1e-20)).clamp(1, 2.25).sqrt()
    valid = (independent > 1e-6) & (e_lin > 1e-20)
    boost = torch.where(valid, rho * (g - 1), 0.0)
    return 1 + torch.where(valid, _box_mean_2d_batch(boost, window), 0.0)


def _gradient_bands(
    gradient: torch.Tensor,
    valid: torch.Tensor | None,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if valid is None:
        low = _box_mean_2d_batch(gradient, window)
        high = gradient - low
        return low, high, _box_mean_2d_batch(high.square(), window)
    count = _box_mean_2d_batch(valid.float(), window).clamp_min(1e-6)
    low = _box_mean_2d_batch(gradient * valid, window) / count
    high = (gradient - low) * valid
    return low, high, _box_mean_2d_batch(high.square(), window) / count


def _poisson_components(
    tiles: list[np.ndarray],
    pos_z: np.ndarray,
    pos_xy: np.ndarray,
    coverage: np.ndarray,
    masks: list[np.ndarray] | None,
    tile_weights,
    tile_weights_per_z,
    **options,
) -> np.ndarray | None:
    """Split before both the base pyramid and DCT, so neither can bridge a gap."""
    covered = coverage > 1e-6
    if covered.all():
        return None
    labels, count = ndimage.label(covered)
    if count == 1:
        return None
    result = np.zeros((*tiles[0].shape[:-2], *covered.shape), dtype=np.float32)
    ht, wt = tiles[0].shape[-2:]
    origins = np.floor(pos_xy).astype(int)
    for component, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        indices = []
        pieces = []
        for k, (y, x) in enumerate(origins):
            if y >= ys.stop or x >= xs.stop or y + ht + 1 <= ys.start or x + wt + 1 <= xs.start:
                continue
            if masks is None:
                if labels[y + ht // 2, x + wt // 2] != component:
                    continue
                pieces.append(tiles[k])
            else:
                # A masked tile can itself span several islands. Assign each
                # source sample to its dominant bilinear destination.
                dy, dx = (pos_xy[k] - origins[k] >= 0.5).astype(int)
                belongs = masks[k] & (labels[y + dy : y + dy + ht, x + dx : x + dx + wt] == component)
                if not belongs.any():
                    continue
                pieces.append(np.where(belongs, tiles[k], np.nan))
            indices.append(k)
        if not indices:
            continue
        y0, x0 = origins[indices].min(axis=0)
        local_pos = pos_xy[indices] - (y0, x0)
        oh, ow = np.ceil(local_pos.max(axis=0) + (ht, wt)).astype(int)
        finite = None if masks is None else [np.isfinite(t) for t in pieces]
        if finite is not None:
            pieces = [np.where(m, t, 0.0) for m, t in zip(finite, pieces, strict=True)]
        sy, sx = slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0)
        # A single unshifted observation already solves its own gradient and DC constraints.
        if len(indices) == 1 and not local_pos.any() and pos_z[indices[0]] == 0:
            np.copyto(result[..., ys, xs], pieces[0][..., sy, sx], where=labels[ys, xs] == component)
            continue
        local, _ = _assemble_poisson_zyx(
            pieces,
            pos_z[indices],
            local_pos,
            oh,
            ow,
            masks=finite,
            solve_box=(sy, sx),
            tile_weights=None if tile_weights is None else np.asarray(tile_weights)[indices],
            tile_weights_per_z=None if tile_weights_per_z is None else tile_weights_per_z[:, indices],
            **options,
        )
        np.copyto(result[..., ys, xs], local, where=labels[ys, xs] == component)
    return result


def _assemble_poisson_zyx(
    tiles: list[np.ndarray],
    pos_z: np.ndarray,
    pos_xy: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    is_3d: bool,
    feather_fraction: float,
    pyramid_levels: int,
    device: torch.device,
    tile_weights: Sequence[float] | None = None,
    tile_weights_per_z: np.ndarray | None = None,
    masks: list[np.ndarray] | None = None,
    solve_box: tuple[slice, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """单遍合流 Z-chunk 的幺正傅里叶移位 + 噪声感知 C² 升余弦梯度域屏蔽泊松无缝融合。

    相比两遍方案，在同一个 Z-chunk 内直接在 GPU 上复用单次上传的视野切片完成多频段基线与梯度场累加，
    并按逐层 Z 有效性区间分组应用 `1.0 / 1e-3` 端层权重，确保内存 3D 与磁盘流式引擎结果严格一致。
    """
    first = np.asarray(tiles[0], dtype=np.float32)
    z_dim = first.shape[0] if is_3d else 1
    ht, wt = first.shape[-2], first.shape[-1]
    n_tiles = len(tiles)
    tw_arr = (
        np.ones(n_tiles, dtype=np.float32)
        if tile_weights is None
        else np.clip(np.asarray(tile_weights, dtype=np.float32), 1e-6, 1e6)
    )

    # 中小画幅沿用归一化多频段金字塔基线；超大网格（如 8x6 万级画布）自动切至 O(1) 显存余弦基线，
    # 因屏蔽泊松仅用 base 锚定超低频（波长 > 0.55*L），大画幅下两者宏观测度一致而显存可从 >50GB 降至 ~5GB。
    use_multiband_base = (n_tiles * out_h * out_w) <= 120_000_000
    eff_frac = _estimate_overlap_feather_fraction(pos_xy, ht, wt, feather_fraction)
    base_cos_w = build_raised_cosine_weights(ht, wt, feather_fraction=eff_frac, device=device, min_weight=1e-4)

    has_z_shift = bool(is_3d and np.max(np.abs(pos_z)) >= 1e-4)
    z_runs = _group_z_runs_by_validity(
        z_dim, pos_z, tw_arr, has_z_shift=has_z_shift, tile_weights_per_z=tile_weights_per_z if is_3d else None
    )

    # 大画幅非多频段基线提前计算纯几何覆盖掩膜（独立于 1e-3 端层 Z 权重）
    weight_np = geometric_coverage(pos_xy, ht, wt, out_h, out_w, masks)
    if solve_box is None:
        separate = _poisson_components(
            tiles,
            pos_z,
            pos_xy,
            weight_np,
            masks,
            tile_weights,
            tile_weights_per_z,
            is_3d=is_3d,
            feather_fraction=feather_fraction,
            pyramid_levels=pyramid_levels,
            device=device,
        )
        if separate is not None:
            return separate, weight_np
    sy, sx = solve_box or (slice(0, out_h), slice(0, out_w))
    solve_h, solve_w = sy.stop - sy.start, sx.stop - sx.start
    covered_2d = torch.as_tensor(weight_np > 1e-6, device=device)
    # Only a nonnegative signal that reaches the count floor warrants clipping.
    # Signed phase data must retain negative values.
    nonnegative_counts = masks is None and min(float(t.min()) for t in tiles) == 0.0

    cos_w = build_raised_cosine_weights(ht, wt, feather_fraction=eff_frac, device=device, min_weight=0.0)
    rim = min(3, max(1, min(ht, wt) // 24))
    cos_w[:rim, :] = 0.0
    cos_w[-rim:, :] = 0.0
    cos_w[:, :rim] = 0.0
    cos_w[:, -rim:] = 0.0

    k_loc = min(15, max(5, (min(ht, wt) // 8) | 1))
    screen_len_px = max(0.55 * float(max(solve_h, solve_w)), 384.0)
    dct_plan = _build_poisson_dct_plan(solve_h, solve_w, screen_len_px, device)

    # 预计算每个视野的画布坐标与傅里叶移位相位
    poisson_tile_meta: list[tuple[int, int, int, int, int, int, float, float, tuple[int, torch.Tensor | None]]] = []
    for k in range(n_tiles):
        py, px = float(pos_xy[k, 0]), float(pos_xy[k, 1])
        iy = max(0, int(np.floor(py)))
        ix = max(0, int(np.floor(px)))
        fy = py - float(iy)
        fx = px - float(ix)
        iy1 = min(out_h, iy + ht)
        ix1 = min(out_w, ix + wt)
        sh, sw = iy1 - iy, ix1 - ix
        pad_phase = _build_fft_shift_phase(ht, wt, fy, fx, device)
        poisson_tile_meta.append((iy, ix, iy1, ix1, sh, sw, fy, fx, pad_phase))

    # 单遍 Z-chunk 流式融合：按 Z 有效性同权区间分组，多频段基线与梯度泊松共享显存内切片
    chunk_z = 1 if not is_3d else max(1, min(z_dim, int(14_000_000 // max(out_h * out_w, 1))))
    out_np = np.empty((z_dim, solve_h, solve_w), dtype=np.float32)

    for run_start, run_end, eff_w in z_runs:
        if use_multiband_base:
            use_tw = None if all(abs(v - 1.0) < 1e-9 for v in eff_w) else eff_w
            mb_ctx: _MultibandContext | None = _prepare_multiband_context(
                n_tiles,
                (ht, wt),
                pos_xy,
                out_h,
                out_w,
                feather_fraction=feather_fraction,
                pyramid_levels=pyramid_levels,
                device=device,
                tile_weights=use_tw,
                masks=masks,
            )
        else:
            mb_ctx = None

        has_uncovered = not bool(covered_2d.all().item())

        for z_start in range(run_start, run_end, chunk_z):
            z_end = min(run_end, z_start + chunk_z)
            bz = z_end - z_start

            if mb_ctx is not None:
                acc_lap: list[torch.Tensor] | None = [
                    torch.zeros((bz, 1, lh, lw), device=device, dtype=torch.float32) for (lh, lw) in mb_ctx.level_hws
                ]
                base_num: torch.Tensor | None = None
                base_den: torch.Tensor | None = None
            else:
                acc_lap = None
                base_num = torch.zeros((bz, out_h, out_w), device=device, dtype=torch.float32)
                base_den = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)

            gy_low_n = torch.zeros((bz, out_h - 1, out_w), device=device, dtype=torch.float32)
            gy_hf_n = torch.zeros((bz, out_h - 1, out_w), device=device, dtype=torch.float32)
            gy_hf_e = torch.zeros((bz, out_h - 1, out_w), device=device, dtype=torch.float32)
            gy_d = torch.zeros((1, out_h - 1, out_w), device=device, dtype=torch.float32)
            gy_w2 = torch.zeros_like(gy_d)

            gx_low_n = torch.zeros((bz, out_h, out_w - 1), device=device, dtype=torch.float32)
            gx_hf_n = torch.zeros((bz, out_h, out_w - 1), device=device, dtype=torch.float32)
            gx_hf_e = torch.zeros((bz, out_h, out_w - 1), device=device, dtype=torch.float32)
            gx_d = torch.zeros((1, out_h, out_w - 1), device=device, dtype=torch.float32)
            gx_w2 = torch.zeros_like(gx_d)

            for k in range(n_tiles):
                # 每个视野的当前 Z-chunk 仅上传 GPU 一次，同时服务于基线累加与梯度域泊松
                t_ch = _extract_tile_z_chunk(
                    tiles[k],
                    z_start,
                    z_end,
                    is_3d=is_3d,
                    has_z_shift=has_z_shift,
                    shift_z=float(pos_z[k]),
                    z_dim=z_dim,
                    device=device,
                )
                if mb_ctx is not None and acc_lap is not None:
                    _accumulate_multiband_tile_gpu(acc_lap, t_ch, k, mb_ctx)

                iy, ix, iy1, ix1, sh, sw, fy, fx, pad_phase = poisson_tile_meta[k]
                if sh < 6 or sw < 6:
                    continue
                tw_k = float(eff_w[k])
                valid = None if masks is None or masks[k].all() else torch.as_tensor(masks[k], device=device)
                if base_num is not None and base_den is not None:
                    bw = base_cos_w[None] * tw_k
                    if valid is not None:
                        bw = bw * valid
                    num = t_ch * bw
                    if max(fy, fx) >= 1e-6:
                        num, _ = _shift_subpixel_zyx(num, fy, fx)
                        bw, _ = _shift_subpixel_zyx(bw, fy, fx)
                    bh, bwid = min(out_h - iy, bw.shape[1]), min(out_w - ix, bw.shape[2])
                    base_num[:, iy : iy + bh, ix : ix + bwid] += num[:, :bh, :bwid]
                    base_den[:, iy : iy + bh, ix : ix + bwid] += bw[:, :bh, :bwid]

                w_p = cos_w[:sh, :sw] * tw_k
                if valid is None:
                    warped = _fft_shift_2d_batch(t_ch, fy, fx, cached_pad_phase=pad_phase)[:, :sh, :sw]
                else:
                    # A Fourier shift would spread a single invalid pixel over the whole tile.
                    num, _ = _shift_subpixel_zyx(t_ch, fy, fx)
                    den, _ = _shift_subpixel_zyx(valid.float()[None], fy, fx)
                    den = den[:, :sh, :sw]
                    warped = num[:, :sh, :sw] / den.clamp_min(1e-8)
                    w_p = w_p * den[0]
                    valid = den > 1e-6
                wy = torch.minimum(w_p[:-1, :], w_p[1:, :]).unsqueeze(0)
                wx = torch.minimum(w_p[:, :-1], w_p[:, 1:]).unsqueeze(0)
                vy = None if valid is None else valid[:, 1:, :] & valid[:, :-1, :]
                vx = None if valid is None else valid[:, :, 1:] & valid[:, :, :-1]
                if valid is not None:
                    wy *= vy
                    wx *= vx
                t_gy_low, t_gy_hf, ey = _gradient_bands(warped.diff(dim=1), vy, k_loc)
                t_gx_low, t_gx_hf, ex = _gradient_bands(warped.diff(dim=2), vx, k_loc)
                gy_w2[:, iy : iy1 - 1, ix:ix1] += wy.square()
                gx_w2[:, iy:iy1, ix : ix1 - 1] += wx.square()

                gy_low_n[:, iy : iy1 - 1, ix:ix1] += t_gy_low * wy
                gy_hf_n[:, iy : iy1 - 1, ix:ix1] += t_gy_hf * wy
                gy_hf_e[:, iy : iy1 - 1, ix:ix1] += ey * wy
                gy_d[:, iy : iy1 - 1, ix:ix1] += wy

                gx_low_n[:, iy:iy1, ix : ix1 - 1] += t_gx_low * wx
                gx_hf_n[:, iy:iy1, ix : ix1 - 1] += t_gx_hf * wx
                gx_hf_e[:, iy:iy1, ix : ix1 - 1] += ex * wx
                gx_d[:, iy:iy1, ix : ix1 - 1] += wx

            # 在 GPU 内直接得到超低频基线并立刻释放临时累加显存；分母阈值 1e-15 避免 1e-3*1e-4 端层像元归零
            if mb_ctx is not None and acc_lap is not None:
                base_t = _collapse_multiband_chunk_gpu(acc_lap, mb_ctx)
                del acc_lap
            else:
                assert base_num is not None and base_den is not None
                base_t = torch.where(
                    base_den > 1e-15, base_num / torch.clamp(base_den, min=1e-15), torch.zeros_like(base_num)
                )
                del base_num, base_den
            if has_uncovered and bool(covered_2d.any().item()):
                # 大画幅（如 12000×9000）全掩膜索引会额外分配 >1 GiB 临时排序缓冲；
                # 跨步抽样至 ~1M 像元求中位数可将显存峰值降至 ~4 MiB 且数值等价。
                med_step = max(1, int(np.sqrt((out_h * out_w) / 1_000_000.0)))
                cov_sub = covered_2d[::med_step, ::med_step]
                use_sub = med_step > 1 and int(cov_sub.sum().item()) >= 64
                for zi in range(bz):
                    sample_vals = base_t[zi, ::med_step, ::med_step][cov_sub] if use_sub else base_t[zi][covered_2d]
                    med_val = torch.median(sample_vals)
                    base_t[zi] = torch.where(covered_2d, base_t[zi], med_val)

            # 逐方向计算局部二阶矩能量守恒梯度并立即累加至泊松右端项 -div(g)
            rhs = torch.zeros_like(base_t[:, sy, sx])

            base_gy = base_t[:, 1:, :] - base_t[:, :-1, :]
            gy_low = torch.where(gy_d > 1e-15, gy_low_n / torch.clamp(gy_d, min=1e-15), base_gy)
            del base_gy, gy_low_n
            gy_hf = torch.where(gy_d > 1e-15, gy_hf_n / torch.clamp(gy_d, min=1e-15), torch.zeros_like(gy_low))
            del gy_hf_n
            gy_e_avg = torch.where(gy_d > 1e-15, gy_hf_e / torch.clamp(gy_d, min=1e-15), torch.zeros_like(gy_low))
            gain_y = _noise_aware_gain(gy_e_avg, gy_hf, gy_d, gy_w2, k_loc)
            del gy_hf_e, gy_e_avg, gy_d, gy_w2
            gy_out = gy_low + gy_hf * gain_y
            del gy_low, gy_hf, gain_y
            gy_out = gy_out[:, sy.start : sy.stop - 1, sx]
            rhs[:, :-1, :] -= gy_out
            rhs[:, 1:, :] += gy_out
            del gy_out

            base_gx = base_t[:, :, 1:] - base_t[:, :, :-1]
            gx_low = torch.where(gx_d > 1e-15, gx_low_n / torch.clamp(gx_d, min=1e-15), base_gx)
            del base_gx, gx_low_n
            gx_hf = torch.where(gx_d > 1e-15, gx_hf_n / torch.clamp(gx_d, min=1e-15), torch.zeros_like(gx_low))
            del gx_hf_n
            gx_e_avg = torch.where(gx_d > 1e-15, gx_hf_e / torch.clamp(gx_d, min=1e-15), torch.zeros_like(gx_low))
            gain_x = _noise_aware_gain(gx_e_avg, gx_hf, gx_d, gx_w2, k_loc)
            del gx_hf_e, gx_e_avg, gx_d, gx_w2
            gx_out = gx_low + gx_hf * gain_x
            del gx_low, gx_hf, gain_x
            gx_out = gx_out[:, sy, sx.start : sx.stop - 1]
            rhs[:, :, :-1] -= gx_out
            rhs[:, :, 1:] += gx_out
            del gx_out

            # 闭式 2D DCT-II 求解 (-Delta + lam) U = -div(g) + lam * U_base
            rhs.add_(base_t[:, sy, sx], alpha=dct_plan.lam)
            del base_t
            rhs_dct = _dct1d_type2(
                _dct1d_type2(rhs, dct_plan.fwd_phase_w).transpose(-1, -2), dct_plan.fwd_phase_h
            ).transpose(-1, -2)
            del rhs
            rhs_dct.div_(dct_plan.denom[None, :, :])
            solved = _idct1d_type2(
                _idct1d_type2(rhs_dct, dct_plan.inv_phase_w).transpose(-1, -2), dct_plan.inv_phase_h
            ).transpose(-1, -2)
            del rhs_dct
            if has_uncovered:
                solved = torch.where(covered_2d[None, sy, sx], solved, torch.zeros_like(solved))
            if nonnegative_counts:
                solved.clamp_min_(0.0)
            out_np[z_start:z_end] = solved.cpu().numpy()
            del solved

        if mb_ctx is not None:
            del mb_ctx

    assert weight_np is not None
    return (out_np if is_3d else out_np[0]), weight_np[sy, sx]


def assemble_tiles_stitch(
    tiles: list[np.ndarray] | np.ndarray,
    positions: np.ndarray,
    *,
    feather_fraction: float = 0.20,
    mode: str = "feather",
    pyramid_levels: int = 5,
    tile_weights: Sequence[float] | None = None,
    tile_weights_per_z: np.ndarray | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """阶段 5 主入口：按全局亚像素坐标将 2D `(Y, X)` 或 3D `(Z, Y, X)` 视野无缝拼装到统一画布。

    返回的第二个数组 `weight_map` 表示**纯几何覆盖掩膜之和**（与轴向越界置信权重 `1e-3` 及羽化衰减解耦），
    确保调用方 `weight_map > 1e-6` 不会把仅被越界端层覆盖的有效边缘像元误判为空洞。
    """
    if mode not in SUPPORTED_BLEND_MODES:
        raise ValueError(f"不支持的融合模式 blend_mode={mode!r}")

    first = np.asarray(tiles[0], dtype=np.float32)
    is_3d = first.ndim == 3
    if is_3d:
        z_dim, h, w = first.shape
    elif first.ndim == 2:
        z_dim = 1
        h, w = first.shape
    else:
        raise ValueError(f"输入视野维度必须为 2D (Y, X) 或 3D (Z, Y, X)，当前为 {first.shape}")

    pos = np.asarray(positions, dtype=np.float64).copy()
    if tile_weights is not None and len(tile_weights) != len(tiles):
        raise ValueError(f"tile_weights 长度 ({len(tile_weights)}) 必须与视野数 ({len(tiles)}) 一致")
    tw_per_z_arr: np.ndarray | None = None
    if tile_weights_per_z is not None:
        tw_per_z_arr = np.asarray(tile_weights_per_z, dtype=np.float32)
        if tw_per_z_arr.shape != (z_dim, len(tiles)):
            raise ValueError(f"tile_weights_per_z 形状 {tw_per_z_arr.shape} 必须为 ({z_dim}, {len(tiles)})")
    if pos.shape[1] == 3:
        # 轴向坐标以中位数居中，最大限度减少边缘 Z 层的越界截断
        pos_z = pos[:, 0] - float(np.median(pos[:, 0]))
        pos_xy = pos[:, 1:3]
    else:
        pos_z = np.zeros(pos.shape[0], dtype=np.float64)
        pos_xy = pos

    origin = np.min(pos_xy, axis=0)
    pos_xy = pos_xy - origin
    out_h = int(np.ceil(np.max(pos_xy[:, 0]) + h))
    out_w = int(np.ceil(np.max(pos_xy[:, 1]) + w))

    masks = None
    if not all(np.isfinite(t).all() for t in tiles):
        if is_3d:
            # Support varies per plane. Never reuse a contaminated pyramid or
            # an invalid observation's footprint on another Z slice.
            result = np.empty((z_dim, out_h, out_w), dtype=np.float32)
            for z in range(z_dim):
                planes = []
                weights = np.ones(len(tiles), dtype=np.float32)
                for k, t in enumerate(tiles):
                    src = z - pos_z[k]
                    if not -0.5 <= src <= z_dim - 0.5:
                        weights[k] = 1e-3
                    planes.append(interpolate_volume_slice(t, src))
                if tw_per_z_arr is not None:
                    weights *= tw_per_z_arr[z]
                if tile_weights is not None:
                    weights *= np.asarray(tile_weights)
                result[z], _ = assemble_tiles_stitch(
                    planes,
                    pos_xy,
                    feather_fraction=feather_fraction,
                    mode=mode,
                    pyramid_levels=pyramid_levels,
                    tile_weights=weights,
                    device=device,
                )
            return result, geometric_coverage(pos_xy, h, w, out_h, out_w)
        masks = [np.isfinite(t) for t in tiles]
        tiles = [np.where(m, t, 0.0) for m, t in zip(masks, tiles, strict=True)]
    dev = torch.device(device)
    with torch.no_grad():
        if mode in {"multiband", "poisson"}:
            assemble = _assemble_poisson_zyx if mode == "poisson" else _assemble_multiband_zyx
            image, weight_map = assemble(
                list(tiles),
                pos_z,
                pos_xy,
                out_h,
                out_w,
                is_3d=is_3d,
                feather_fraction=feather_fraction,
                pyramid_levels=pyramid_levels,
                device=dev,
                tile_weights=tile_weights,
                tile_weights_per_z=tw_per_z_arr,
                masks=masks,
            )
            if masks is not None:
                # Per-plane missing data changes weights, never the stack's crop box.
                weight_map = geometric_coverage(pos_xy, h, w, out_h, out_w)
            return image, weight_map

        if mode == "feather":
            base_w = build_raised_cosine_weights(h, w, feather_fraction=feather_fraction, device=dev)
        elif mode == "overlap_cosine":
            # 自适应估计相邻重叠带宽度，使升余弦过渡严格匹配真实重叠区
            eff_frac = _estimate_overlap_feather_fraction(pos_xy, h, w, feather_fraction)
            base_w = build_raised_cosine_weights(h, w, feather_fraction=eff_frac, device=dev)
        elif mode == "linear":
            ys = torch.arange(h, device=dev, dtype=torch.float32) + 0.5
            xs = torch.arange(w, device=dev, dtype=torch.float32) + 0.5
            by = max(2.0, h * feather_fraction)
            bx = max(2.0, w * feather_fraction)
            wy = torch.clamp(torch.minimum(ys, float(h) - ys) / by, 1e-4, 1.0)
            wx = torch.clamp(torch.minimum(xs, float(w) - xs) / bx, 1e-4, 1.0)
            base_w = wy[:, None] * wx[None, :]
        else:
            base_w = torch.ones((h, w), device=dev, dtype=torch.float32)

        has_z_shift = bool(is_3d and np.max(np.abs(pos_z)) >= 1e-4)
        has_z_weights = bool(has_z_shift or (tw_per_z_arr is not None))
        chunk_z = 1 if not is_3d else max(1, min(z_dim, int(128_000_000 // max(out_h * out_w, 1))))
        out_np = np.zeros((z_dim, out_h, out_w), dtype=np.float32)
        geom_mask_2d = torch.zeros((1, out_h, out_w), device=dev, dtype=torch.float32)
        weight_2d_np = np.zeros((out_h, out_w), dtype=np.float32)

        for z_start in range(0, z_dim, chunk_z):
            z_end = min(z_dim, z_start + chunk_z)
            bz = z_end - z_start
            acc_num = torch.zeros((bz, out_h, out_w), device=dev, dtype=torch.float32)
            acc_den = torch.zeros((bz if has_z_weights else 1, out_h, out_w), device=dev, dtype=torch.float32)

            for k, (tile_np, (py, px)) in enumerate(zip(tiles, pos_xy, strict=True)):
                arr = np.asarray(tile_np, dtype=np.float32)
                if not is_3d:
                    t_zyx = torch.from_numpy(arr[None, :, :]).to(device=dev, dtype=torch.float32)
                    zw = torch.ones((1, 1, 1), device=dev, dtype=torch.float32)
                elif not has_z_shift:
                    t_zyx = torch.from_numpy(np.ascontiguousarray(arr[z_start:z_end])).to(
                        device=dev, dtype=torch.float32
                    )
                    zw = torch.ones((1, 1, 1), device=dev, dtype=torch.float32)
                else:
                    full_t = torch.from_numpy(np.ascontiguousarray(arr)).to(device=dev, dtype=torch.float32)
                    shifted_z, zw_all = _resample_tile_z(full_t, float(pos_z[k]))
                    t_zyx = shifted_z[z_start:z_end]
                    zw = zw_all[z_start:z_end]
                if tw_per_z_arr is not None:
                    z_vec = torch.from_numpy(np.maximum(tw_per_z_arr[z_start:z_end, k], 1e-6)).to(
                        device=dev, dtype=torch.float32
                    )
                    zw = zw * z_vec.view(-1, 1, 1)
                if tile_weights is not None:
                    zw = zw * float(max(float(tile_weights[k]), 1e-6))

                iy = int(np.floor(py))
                ix = int(np.floor(px))
                fy = float(py - iy)
                fx = float(px - ix)
                wk = base_w if masks is None else base_w * torch.as_tensor(masks[k], device=dev)
                if fy < 1e-6 and fx < 1e-6:
                    y1 = min(iy + h, out_h)
                    x1 = min(ix + w, out_w)
                    sh = y1 - iy
                    sw = x1 - ix
                    w_patch = wk[:sh, :sw][None, :, :] * zw
                    if z_start == 0:
                        geom_mask_2d[:, iy:y1, ix:x1] += 1.0
                    if mode == "overwrite":
                        acc_num[:, iy:y1, ix:x1] = t_zyx[:, :sh, :sw]
                        acc_den[:, iy:y1, ix:x1] = 1.0
                    else:
                        acc_num[:, iy:y1, ix:x1] += t_zyx[:, :sh, :sw] * w_patch
                        acc_den[:, iy:y1, ix:x1] += w_patch
                else:
                    weighted_tile = t_zyx * (wk[None, :, :] * zw)
                    shifted_num, _ = _shift_subpixel_zyx(weighted_tile, fy, fx)
                    shifted_den_2d, shifted_mask_2d = _shift_subpixel_zyx(wk[None, :, :], fy, fx)
                    y1 = min(iy + h + 1, out_h)
                    x1 = min(ix + w + 1, out_w)
                    sh = y1 - iy
                    sw = x1 - ix
                    if mode == "overwrite":
                        raw_shifted, raw_mask = _shift_subpixel_zyx(t_zyx, fy, fx)
                        valid = raw_mask[:, :sh, :sw] > 0.5
                        if z_start == 0:
                            geom_mask_2d[:, iy:y1, ix:x1] += valid.float()
                        expanded = valid.expand_as(acc_num[:, iy:y1, ix:x1])
                        norm_patch = raw_shifted[:, :sh, :sw] / torch.clamp(raw_mask[:, :sh, :sw], min=1e-5)
                        acc_num[:, iy:y1, ix:x1] = torch.where(expanded, norm_patch, acc_num[:, iy:y1, ix:x1])
                        acc_den[:, iy:y1, ix:x1] = torch.where(
                            valid.expand_as(acc_den[:, iy:y1, ix:x1]),
                            torch.ones_like(acc_den[:, iy:y1, ix:x1]),
                            acc_den[:, iy:y1, ix:x1],
                        )
                    else:
                        if z_start == 0:
                            geom_mask_2d[:, iy:y1, ix:x1] += torch.clamp(shifted_mask_2d[:, :sh, :sw], 0.0, 1.0)
                        acc_num[:, iy:y1, ix:x1] += shifted_num[:, :sh, :sw]
                        acc_den[:, iy:y1, ix:x1] += shifted_den_2d[:, :sh, :sw] * zw

            # 将纯几何有效覆盖（geom_mask_2d > 1e-6）与权重幅值（acc_den > 1e-18）彻底分离，
            # 防止越界端层权重 1e-3 与羽化边缘权重 1e-4 相乘（~5e-8）卡死在旧 1e-7 阈值上导致边缘归零。
            valid_cov = (geom_mask_2d > 1e-6) & (acc_den > 1e-18)
            stitched_chunk = torch.where(
                valid_cov, acc_num / torch.clamp(acc_den, min=1e-18), torch.zeros_like(acc_num)
            )
            out_np[z_start:z_end] = stitched_chunk.cpu().numpy()
            if z_start == 0:
                weight_2d_np = geom_mask_2d[0].cpu().numpy()

    return (out_np if is_3d else out_np[0]), weight_2d_np
