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

from collections import OrderedDict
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
    origins: list[tuple[int, int]]
    w_pyrs: list[list[torch.Tensor]]
    m_pyrs: list[list[torch.Tensor]]
    cov_sum: torch.Tensor


def _pyramid_patch(canvas, origin, level, patch):
    y, x = origin[0] >> level, origin[1] >> level
    return canvas[..., y : y + patch.size(-2), x : x + patch.size(-1)]


def _upsample_patch(coarse, fine, global_hw, origin, level):
    # align_corners=False uses ceil(N/2)/N on odd axes. Local resizing
    # would change the interpolation phase there. Extend only those axes.
    h, w = global_hw
    ph, pw = fine.shape[-2:]
    y = (origin[0] >> level) if h % 2 else 0
    x = (origin[1] >> level) if w % 2 else 0
    oh, ow = (h if h % 2 else ph), (w if w % 2 else pw)
    if (oh, ow) != (ph, pw):
        padded = coarse.new_zeros((*coarse.shape[:2], (oh + 1) // 2, (ow + 1) // 2))
        padded[..., y // 2 : y // 2 + coarse.size(-2), x // 2 : x // 2 + coarse.size(-1)] = coarse
        coarse = padded
    return _upsample_to(coarse, (oh, ow))[..., y : y + ph, x : x + pw]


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

    # Only maxima, tie counts, coverage and level denominators live in
    # global coordinates. Keep fractional ties, including masked edges.
    best = torch.full((out_h, out_w), -1.0, device=device, dtype=torch.float32)
    cov_sum = torch.zeros_like(best)
    tile_placements = []
    scores = []
    for k, (py, px) in enumerate(pos_xy):
        iy, ix = int(np.floor(py)), int(np.floor(px))
        fy, fx = float(py - iy), float(px - ix)
        valid = None if masks is None else torch.as_tensor(masks[k], device=device)
        dist = dist_pillow if valid is None else dist_pillow * valid
        shifted = max(fy, fx) >= 1e-6
        y1, x1 = min(iy + h + shifted, out_h), min(ix + w + shifted, out_w)
        sh, sw = y1 - iy, x1 - ix
        if shifted:
            d, m = _shift_subpixel_zyx(dist[None], fy, fx)
            if valid is not None:
                m, _ = _shift_subpixel_zyx(valid.float()[None], fy, fx)
            foot = m[0, :sh, :sw].clamp(0, 1)
            score = torch.where(foot > 1e-6, d[0, :sh, :sw] / foot.clamp_min(1e-6), -1.0)
        else:
            foot = 1.0 if valid is None else valid[:sh, :sw].float()
            score = (dist if valid is None else torch.where(valid, dist, -1.0))[:sh, :sw]
        if tile_weights is not None:
            score = torch.where(score >= 0.0, score * float(tw_arr[k]), score)
        tile_placements.append((iy, ix, fy, fx, y1, x1, sh, sw))
        patch = best[iy:y1, ix:x1]
        torch.maximum(patch, score, out=patch)
        cov_sum[iy:y1, ix:x1] += foot
        scores.append((score, foot))

    counts = torch.zeros_like(best)
    for k, (iy, ix, _, _, y1, x1, _, _) in enumerate(tile_placements):
        score, foot = scores[k]
        won = (score >= best[iy:y1, ix:x1] - 1e-4) & (score >= 0)
        counts[iy:y1, ix:x1] += won
        scores[k] = (won, foot)
    del best, patch
    counts.clamp_min_(1.0)

    level_hws = [(out_h, out_w)]
    for _ in range(n_levels):
        lh, lw = level_hws[-1]
        level_hws.append(((lh + 1) // 2, (lw + 1) // 2))
    sums = [cov_sum.new_zeros((1, 1, lh, lw)) for lh, lw in level_hws]
    w_pyrs, m_pyrs, origins = [], [], []
    # Anchor every downsample to the global even lattice. Each 5-tap
    # reduction has radius 2, plus one coarse interpolation neighbour.
    stride = 1 << n_levels
    margin = 3 * stride
    for k, (iy, ix, fy, fx, y1, x1, sh, sw) in enumerate(tile_placements):
        y0 = max(0, (iy // stride) * stride - margin)
        x0 = max(0, (ix // stride) * stride - margin)
        end_y = min(out_h, ((y1 + stride - 1) // stride) * stride + margin)
        end_x = min(out_w, ((x1 + stride - 1) // stride) * stride + margin)
        origins.append((y0, x0))
        won, foot = scores[k]
        scores[k] = None
        taper = taper_w if masks is None else taper_w * torch.as_tensor(masks[k], device=device)
        if max(fy, fx) >= 1e-6:
            taper = _shift_subpixel_zyx(taper[None], fy, fx)[0][0]
        m = cov_sum.new_zeros((1, 1, end_y - y0, end_x - x0))
        t, v = torch.zeros_like(m), torch.zeros_like(m)
        area = (..., slice(iy - y0, y1 - y0), slice(ix - x0, x1 - x0))
        m[area] = foot
        v[area] = won / counts[iy:y1, ix:x1]
        t[area] = taper[:sh, :sw]
        wk, mk = [], []
        for level in range(n_levels + 1):
            weight = t.clamp_min(1e-8)
            if level < n_levels:
                weight.mul_(v)
            weight.mul_(m > 1e-6).mul_(float(tw_arr[k]))
            _pyramid_patch(sums[level], origins[k], level, weight).add_(weight)
            wk.append(weight)
            mk.append(m)
            if level < n_levels:
                m = _downsample_2x(m).contiguous()
                t = _downsample_2x(t)
                v = _downsample_2x(v)
        w_pyrs.append(wk)
        m_pyrs.append(mk)

    del counts
    for k, levels in enumerate(w_pyrs):
        for level, weight in enumerate(levels):
            denom = _pyramid_patch(sums[level], origins[k], level, weight)
            weight.div_(denom.clamp_min(1e-18)).masked_fill_(denom <= 1e-18, 0)
    return _MultibandContext(n_levels, level_hws, tile_placements, origins, w_pyrs, m_pyrs, cov_sum)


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
    iy, ix, fy, fx, y1, x1, sh, sw = ctx.tile_placements[k]
    origin = ctx.origins[k]
    y, x = iy - origin[0], ix - origin[1]
    bz = chunk_t.shape[0]
    canvas_k = chunk_t.new_zeros((bz, 1, *ctx.m_pyrs[k][0].shape[-2:]))
    if max(fy, fx) >= 1e-6:
        chunk_t, _ = _shift_subpixel_zyx(chunk_t, fy, fx)
    canvas_k[:, 0, y : y + sh, x : x + sw] = chunk_t[:, :sh, :sw]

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

    for level, fine in enumerate(g_pyr):
        if level < ctx.n_levels:
            up = _upsample_patch(g_pyr[level + 1], fine, ctx.level_hws[level], origin, level)
            fine = fine - up
        _pyramid_patch(acc_lap[level], origin, level, fine).add_(fine * w_pyr_k[level])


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
    eig_y: torch.Tensor
    eig_x: torch.Tensor

    def denominator(self, start: int, stop: int) -> torch.Tensor:
        # Add in float64, even for very long axes. Only materialize a strip.
        return (self.eig_y[start:stop, None] + self.eig_x + self.lam).float()

    @property
    def denom(self) -> torch.Tensor:
        return self.denominator(0, self.eig_y.numel())


def _half_phase(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k = torch.arange(n // 2 + 1, device=device, dtype=dtype)
    return torch.exp(-1j * np.pi * k / (2.0 * n))


def _build_poisson_dct_plan(h: int, w: int, screen_len_px: float, device: torch.device) -> _PoissonDCTPlan:
    lam = (2.0 * float(np.pi) / max(float(screen_len_px), 16.0)) ** 2

    def eigenvalues(n: int) -> torch.Tensor:
        k = torch.arange(n, device=device, dtype=torch.float64)
        return 4.0 * torch.sin((0.5 * np.pi / n) * k).square()

    ph = _half_phase(h, device, torch.float32)
    pw = _half_phase(w, device, torch.float32)
    return _PoissonDCTPlan(lam, ph, pw, ph.conj(), pw.conj(), eigenvalues(h), eigenvalues(w))


def _dct1d_type2(x: torch.Tensor, phase: torch.Tensor | None = None, *, out=None) -> torch.Tensor:
    """Makhoul DCT. The missing coefficient D[n-k] is -Im(V[k] exp(-iθ))."""
    n = x.shape[-1]
    m = n // 2 + 1
    phase = _half_phase(n, x.device, x.dtype) if phase is None else phase[:m]
    v = torch.cat((x[..., ::2], x[..., 1::2].flip(-1)), dim=-1)
    spec = torch.fft.rfft(v)
    del v
    spec.mul_(phase)
    if out is None:
        out = torch.empty_like(x)
    out[..., :m] = spec.real
    if n > 2:
        torch.neg(spec.imag[..., 1 : n - m + 1].flip(-1), out=out[..., m:])
    return out


def _idct1d_type2(x_dct: torch.Tensor, phase: torch.Tensor | None = None, *, out=None) -> torch.Tensor:
    n = x_dct.shape[-1]
    m = n // 2 + 1
    phase = _half_phase(n, x_dct.device, x_dct.dtype).conj() if phase is None else phase[:m]
    spec = torch.empty((*x_dct.shape[:-1], m), dtype=phase.dtype, device=x_dct.device)
    spec.real.copy_(x_dct[..., :m])
    spec.imag[..., 0] = 0
    torch.neg(x_dct[..., n - m + 1 :].flip(-1), out=spec.imag[..., 1:])
    spec.mul_(phase)
    v = torch.fft.irfft(spec, n=n)
    del spec
    if out is None:
        out = torch.empty_like(x_dct)
    split = (n + 1) // 2
    out[..., ::2] = v[..., :split]
    out[..., 1::2] = v[..., split:].flip(-1)
    return out


_DCT_BLOCK_ELEMENTS = 2 * 1024 * 1024


def _solve_rhs_(rhs: torch.Tensor, plan: _PoissonDCTPlan) -> torch.Tensor:
    """Transform independent rows/columns in place. Never partition a transform axis."""

    def transform(x, op, phase):
        rows = max(1, _DCT_BLOCK_ELEMENTS // (x.size(0) * x.size(-1)))
        # A different tail batch triggers an extra cuFFT plan per direction.
        # Pad independent rows only. Transform length and eigenvalues stay exact.
        blocks = (x.size(1) + rows - 1) // rows
        rows = (x.size(1) + blocks - 1) // blocks
        for block in x.split(rows, dim=1):
            if x.is_cuda and block.size(1) < rows:
                padded = F.pad(block, (0, 0, 0, rows - block.size(1)))
                op(padded, phase, out=padded)
                block.copy_(padded[:, : block.size(1)])
            else:
                op(block, phase, out=block)

    transform(rhs, _dct1d_type2, plan.fwd_phase_w)
    transform(rhs.transpose(1, 2), _dct1d_type2, plan.fwd_phase_h)
    rows = max(1, _DCT_BLOCK_ELEMENTS // rhs.size(-1))
    for start in range(0, rhs.size(1), rows):
        rhs[:, start : start + rows].div_(plan.denominator(start, start + rows))
    transform(rhs, _idct1d_type2, plan.inv_phase_w)
    transform(rhs.transpose(1, 2), _idct1d_type2, plan.inv_phase_h)
    return rhs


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

    return _solve_rhs_(rhs, plan)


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


_ISLAND_SHAPE_HITS: OrderedDict[tuple[int, int], int] = OrderedDict()
_ISLAND_CUDA_PROMOTED: OrderedDict[tuple[int, int], None] = OrderedDict()
_MAX_TRACKED_ISLAND_SHAPES = 64
_MAX_PROMOTED_ISLAND_CUDA_SHAPES = 16


def _should_run_island_on_cuda(ih: int, iw: int) -> bool:
    """动态多岛屿场景下的 cuFFT 计划缓存护栏。

    - 面积 <= 65,536 px（256×256）直接走 CPU（毫秒级、零 cuFFT 计划）；
    - 更大岛屿仅在该确切尺寸 `(ih, iw)` 至少重复出现 2 次（稳定多岛屿 3D 栈）且已晋升尺寸数 <= 16 时
      才启用 CUDA，避免逐层动态微变岛屿持续累积上千个一次性 cuFFT 计划推高 WDDM 进程内存。
    """
    if ih * iw <= 65_536:
        return False
    key = (int(ih), int(iw))
    if key in _ISLAND_CUDA_PROMOTED:
        _ISLAND_CUDA_PROMOTED.move_to_end(key)
        return True
    count = _ISLAND_SHAPE_HITS.get(key, 0) + 1
    _ISLAND_SHAPE_HITS[key] = count
    _ISLAND_SHAPE_HITS.move_to_end(key)
    while len(_ISLAND_SHAPE_HITS) > _MAX_TRACKED_ISLAND_SHAPES:
        _ISLAND_SHAPE_HITS.popitem(last=False)
    if count >= 2 and len(_ISLAND_CUDA_PROMOTED) < _MAX_PROMOTED_ISLAND_CUDA_SHAPES:
        _ISLAND_CUDA_PROMOTED[key] = None
        return True
    return False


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
        # 动态多岛屿场景下结合面积与尺寸复用率决定是否启用 CUDA，防止一次性岛屿尺寸持续累积 cuFFT 计划
        comp_options = dict(options)
        comp_dev = comp_options.get("device")
        if (
            isinstance(comp_dev, torch.device)
            and comp_dev.type == "cuda"
            and not _should_run_island_on_cuda(sy.stop - sy.start, sx.stop - sx.start)
        ):
            comp_options["device"] = torch.device("cpu")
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
            **comp_options,
        )
        np.copyto(result[..., ys, xs], local, where=labels[ys, xs] == component)
    return result


def _fill_uncovered(base: torch.Tensor, covered: torch.Tensor) -> None:
    """Use a deterministic stratified sample without phase-locking to a periodic grid."""
    ids = None
    if covered.numel() >= 4_000_000:
        step = covered.numel() // 1_000_000
        rng = np.random.default_rng(0)
        idx = np.arange(0, covered.numel() - step + 1, step)
        idx += rng.integers(step, size=idx.size)
        ids = torch.as_tensor(idx, device=base.device)
        ids = ids[covered.flatten()[ids]]
        if ids.numel() < 64:
            ids = None
    for plane in base:
        vals = plane.flatten()[ids] if ids is not None else plane[covered]
        plane.masked_fill_(~covered, torch.median(vals))


_POISSON_STRIPE_THRESHOLD = 4_000_000
_POISSON_STRIPE_ELEMENTS = 12_000_000


def _gradient_rhs(
    base: torch.Tensor,
    sy: slice,
    sx: slice,
    cos_w: torch.Tensor,
    window: int,
    geometry,
    weights,
    masks,
    load_chunk,
) -> torch.Tensor:
    """Assemble -div(g) strip by strip. Only core rows write to the shared RHS."""
    bz, height, width = base.shape
    rhs = torch.zeros_like(base[:, sy, sx])
    rows = height
    if height * width > _POISSON_STRIPE_THRESHOLD:
        rows = max(32, min((height + 3) // 4, _POISSON_STRIPE_ELEMENTS // (bz * width)))
    # Both the local bands and the noise gain use *two* successive box means.
    # Each needs its own halo. One extra edge supplies the backward divergence.
    halo = 2 * (window // 2) + 2

    def buffers(h, w):
        shape = (bz, h, w)
        return [base.new_zeros(shape) for _ in range(3)] + [base.new_zeros((1, h, w)) for _ in range(2)]

    def combine(buf, fallback):
        low, high, energy, total, squared = buf
        valid = total > 1e-15
        divisor = total.clamp_min(1e-15)
        low.div_(divisor)
        low.copy_(torch.where(valid, low, fallback))
        high.div_(divisor).masked_fill_(~valid, 0)
        energy.div_(divisor).masked_fill_(~valid, 0)
        gain = _noise_aware_gain(energy, high, total, squared, window)
        return low.add_(high.mul_(gain))

    def accumulate(buf, warped, valid, weight, axis, dst, src):
        a, b = weight.narrow(axis, 0, weight.size(axis) - 1), weight.narrow(axis, 1, weight.size(axis) - 1)
        edge_w = torch.minimum(a, b)
        edge_ok = None
        if valid is not None:
            size = valid.size(axis) - 1
            edge_ok = valid.narrow(axis, 0, size) & valid.narrow(axis, 1, size)
            edge_w *= edge_ok
        bands = _gradient_bands(warped.diff(dim=axis), edge_ok, window)
        w = edge_w[:, src]
        for dest, band in zip(buf[:3], bands, strict=True):
            dest[dst] += band[:, src] * w
        buf[3][dst] += w
        buf[4][dst] += w.square()

    def add_tile(k, lo, hi, gy, gx):
        y, x, y1, x1, sh, sw, fy, fx = geometry[k]
        if y >= hi or y1 <= lo or sh < 6 or sw < 6:
            return
        first, last = max(y, lo), min(y1, hi)
        # Crop integer-shift observations before upload. Fractional Fourier
        # shifts must still see the full reflected tile, never a truncated FFT.
        a, b = max(0, first - y - halo), min(sh, last - y + halo)
        weight = cos_w[None, a:b, :sw] * float(weights[k])
        valid = None
        if masks is not None and not masks[k].all():
            t = load_chunk(k)
            m = torch.as_tensor(masks[k], device=base.device)
            num, _ = _shift_subpixel_zyx(t, fy, fx)
            den, _ = _shift_subpixel_zyx(m.float()[None], fy, fx)
            den = den[:, a:b, :sw]
            warped = num[:, a:b, :sw] / den.clamp_min(1e-8)
            weight *= den
            valid = den > 1e-6
        elif max(fy, fx) < 1e-4:
            warped = load_chunk(k, slice(a, b))[:, :, :sw]
        else:
            warped = _fft_shift_2d_batch(load_chunk(k), fy, fx)[:, a:b, :sw]
        start = first - y - a
        if last - first > 1:
            accumulate(
                gy,
                warped,
                valid,
                weight,
                1,
                (slice(None), slice(first - lo, last - lo - 1), slice(x, x1)),
                slice(start, start + last - first - 1),
            )
        accumulate(
            gx,
            warped,
            valid,
            weight,
            2,
            (slice(None), slice(first - lo, last - lo), slice(x, x1 - 1)),
            slice(start, start + last - first),
        )

    def strip(first, last):
        lo, hi = max(0, first - halo), min(height, last + halo)
        gy, gx = buffers(hi - lo - 1, width), buffers(hi - lo, width - 1)
        for k in range(len(geometry)):
            add_tile(k, lo, hi, gy, gx)
        # Order of the four additions matches the unpartitioned stencil,
        # including component-local Neumann edges and the two strip joins.
        v = combine(gy, base[:, lo:hi].diff(dim=1))
        stop = min(last, sy.stop - 1)
        rhs[:, first - sy.start : stop - sy.start] -= v[:, first - lo : stop - lo, sx]
        start = max(first, sy.start + 1)
        rhs[:, start - sy.start : last - sy.start] += v[:, start - lo - 1 : last - lo - 1, sx]
        del gy, v
        u = combine(gx, base[:, lo:hi].diff(dim=2))[:, first - lo : last - lo, sx.start : sx.stop - 1]
        core = rhs[:, first - sy.start : last - sy.start]
        core[:, :, :-1] -= u
        core[:, :, 1:] += u

    for start in range(sy.start, sy.stop, rows):
        strip(start, min(sy.stop, start + rows))
    return rhs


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
    nonnegative: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Grouped Z validity runs share geometry. Large gradient buffers are strip-local."""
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
            nonnegative=nonnegative,
        )
        if separate is not None:
            return separate, weight_np
    sy, sx = solve_box or (slice(0, out_h), slice(0, out_w))
    solve_h, solve_w = sy.stop - sy.start, sx.stop - sx.start
    covered_2d = torch.as_tensor(weight_np > 1e-6, device=device)
    # 优先使用调用方根据物理模态传入的统一非负契约（确保 RAM、流式、含 NaN 路径全栈语义一致）；
    # 仅在直接底层调用未指定时，按输入有效像元是否触及计数零底自动判定。
    if nonnegative is not None:
        nonnegative_counts = bool(nonnegative)
    else:
        if masks is None:
            minimum = min(float(t.min()) for t in tiles)
        else:
            # A missing sample is neither a signed observation nor evidence of a
            # real zero. Apply the same count-floor test only to observed pixels.
            minimum = min(float(t.min(where=m, initial=np.inf)) for t, m in zip(tiles, masks, strict=True))
        nonnegative_counts = minimum == 0.0

    cos_w = build_raised_cosine_weights(ht, wt, feather_fraction=eff_frac, device=device, min_weight=0.0)
    rim = min(3, max(1, min(ht, wt) // 24))
    cos_w[:rim, :] = 0.0
    cos_w[-rim:, :] = 0.0
    cos_w[:, :rim] = 0.0
    cos_w[:, -rim:] = 0.0

    k_loc = min(15, max(5, (min(ht, wt) // 8) | 1))
    screen_len_px = max(0.55 * float(max(solve_h, solve_w)), 384.0)
    dct_plan = _build_poisson_dct_plan(solve_h, solve_w, screen_len_px, device)

    poisson_tile_meta = []
    for k in range(n_tiles):
        py, px = float(pos_xy[k, 0]), float(pos_xy[k, 1])
        iy = max(0, int(np.floor(py)))
        ix = max(0, int(np.floor(px)))
        fy = py - float(iy)
        fx = px - float(ix)
        iy1 = min(out_h, iy + ht)
        ix1 = min(out_w, ix + wt)
        sh, sw = iy1 - iy, ix1 - ix
        poisson_tile_meta.append((iy, ix, iy1, ix1, sh, sw, fy, fx))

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

            def load_chunk(k, rows=slice(None), start=z_start, end=z_end):
                return _extract_tile_z_chunk(
                    tiles[k][..., rows, :],
                    start,
                    end,
                    is_3d=is_3d,
                    has_z_shift=has_z_shift,
                    shift_z=float(pos_z[k]),
                    z_dim=z_dim,
                    device=device,
                )

            for k in range(n_tiles):
                t_ch = load_chunk(k)
                if mb_ctx is not None and acc_lap is not None:
                    _accumulate_multiband_tile_gpu(acc_lap, t_ch, k, mb_ctx)
                    continue
                iy, ix, iy1, ix1, sh, sw, fy, fx = poisson_tile_meta[k]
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
                    del num, bw
            del t_ch

            if mb_ctx is not None and acc_lap is not None:
                base_t = _collapse_multiband_chunk_gpu(acc_lap, mb_ctx)
                del acc_lap
            else:
                assert base_num is not None and base_den is not None
                base_num.masked_fill_(base_den <= 1e-15, 0)
                base_t = base_num.div_(base_den.clamp_min_(1e-15))
                del base_num, base_den
            if has_uncovered and bool(covered_2d.any().item()):
                _fill_uncovered(base_t, covered_2d)

            rhs = _gradient_rhs(base_t, sy, sx, cos_w, k_loc, poisson_tile_meta, eff_w, masks, load_chunk)
            rhs.add_(base_t[:, sy, sx], alpha=dct_plan.lam)
            del base_t
            solved = _solve_rhs_(rhs, dct_plan)
            del rhs
            if has_uncovered:
                solved.masked_fill_(~covered_2d[None, sy, sx], 0)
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
    nonnegative: bool | None = None,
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
            # 先在全栈有限像元上一次性确定统一非负语义，杜绝单层 NaN 导致其他未改动 Z 层被截断。
            stack_nonneg = nonnegative
            if stack_nonneg is None and mode == "poisson":
                fin_mins = [
                    float(t[np.isfinite(t)].min()) if np.isfinite(t).any() else float("inf") for t in tiles
                ]
                stack_nonneg = min(fin_mins, default=float("inf")) == 0.0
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
                    nonnegative=stack_nonneg,
                )
            return result, geometric_coverage(pos_xy, h, w, out_h, out_w)
        masks = [np.isfinite(t) for t in tiles]
        tiles = [np.where(m, t, 0.0) for m, t in zip(masks, tiles, strict=True)]
    dev = torch.device(device)
    with torch.no_grad():
        if mode in {"multiband", "poisson"}:
            if mode == "poisson":
                image, weight_map = _assemble_poisson_zyx(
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
                    nonnegative=nonnegative,
                )
            else:
                image, weight_map = _assemble_multiband_zyx(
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
