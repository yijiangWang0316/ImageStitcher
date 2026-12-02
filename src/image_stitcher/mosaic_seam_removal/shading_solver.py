"""单图周期性共享暗角逆补偿、虚拟分块马尔可夫光度均衡与二维调和跨缝消痕求解模块。

三阶段接缝消除架构：
1. `estimate_periodic_tile_shading`：利用周期盒式平均消除基频纹波后，跨完整虚拟视野中位聚合
   得到共享各向异性暗角曲面 S(u, v)，并按检测到的接缝羽化宽度平滑重映射回全画幅；
2. `equalize_virtual_tile_gains`：在接缝两侧通过线性外推扣除自然生物宏观斜率，构建二维网格
   马尔可夫随机场（MRF）图拉普拉斯方程求解分块残余曝光增益；
3. `eliminate_seam_discontinuities`：先沿切向平滑消除 1-px 锐利阶跃，再对高低频分离后的低频载波
   在接缝带及四角十字路口执行 GPU/CPU 二维调和拉普拉斯边值插值，同时保留细细胞纹理。
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter

from .grid_detector import MosaicGridGeometry


def _period_macro_reference(net: np.ndarray, pitch_y: float, pitch_x: float) -> np.ndarray:
    """以恰好等于单视野周期的盒式滑动均值 + 轻度高斯滤波提取无周期纹波的宏观生物参考场。"""
    ky = max(3, int(round(pitch_y)))
    kx = max(3, int(round(pitch_x)))
    box = uniform_filter(net, size=(ky, kx), mode="reflect")
    return gaussian_filter(box, sigma=(0.22 * pitch_y, 0.22 * pitch_x), mode="reflect").astype(np.float32)


def estimate_periodic_tile_shading(
    net: np.ndarray,
    grid: MosaicGridGeometry,
    *,
    canonical_size: int = 64,
    shading_strength: float = 1.0,
    bounds: tuple[float, float] = (0.35, 1.35),
) -> tuple[np.ndarray, np.ndarray]:
    """估计标准单元 `[0, 1)^2` 共享照明暗角场 S(u, v)，并按周期相位映射到整个有效画布 S_eff(y, x)。"""
    ah, aw = net.shape
    py, px = grid.pitch_y, grid.pitch_x
    oy, ox = grid.offset_y, grid.offset_x

    macro = _period_macro_reference(net, py, px)
    active_thresh = max(float(np.percentile(macro, 90.0)) * 0.08, 1e-3)

    # 枚举画布内所有完整虚拟图块起点，保证标准坐标 (u, v) 采样无边角截断偏差
    y_starts = []
    y_cur = oy if oy >= 0.0 else oy + py
    if oy > 0.82 * py:
        y_cur = oy - py
    while y_cur + py <= ah + 1.0:
        if y_cur >= -1.0:
            y_starts.append(float(max(y_cur, 0.0)))
        y_cur += py

    x_starts = []
    x_cur = ox if ox >= 0.0 else ox + px
    if ox > 0.82 * px:
        x_cur = ox - px
    while x_cur + px <= aw + 1.0:
        if x_cur >= -1.0:
            x_starts.append(float(max(x_cur, 0.0)))
        x_cur += px

    samples: list[np.ndarray] = []
    for y0 in y_starts:
        if y0 + 0.92 * py > ah:
            continue
        for x0 in x_starts:
            if x0 + 0.92 * px > aw:
                continue
            iy0 = int(np.clip(round(y0), 0, ah - 2))
            iy1 = int(np.clip(round(y0 + py), iy0 + 2, ah))
            ix0 = int(np.clip(round(x0), 0, aw - 2))
            ix1 = int(np.clip(round(x0 + px), ix0 + 2, aw))

            m_patch = macro[iy0:iy1, ix0:ix1]
            if float(np.mean(m_patch)) < active_thresh:
                continue
            # 跳过超过 25% 为纯暗空背景的视野块，避免边缘悬崖扭曲共享暗角曲面
            if float(np.mean(m_patch > 0.5 * active_thresh)) < 0.75:
                continue

            f_patch = net[iy0:iy1, ix0:ix1]
            ratio_patch = f_patch / np.maximum(m_patch, active_thresh * 0.25)
            resized = cv2.resize(
                ratio_patch.astype(np.float32), (canonical_size, canonical_size), interpolation=cv2.INTER_AREA
            )
            med_tile = float(np.median(resized))
            if 0.4 <= med_tile <= 2.0:
                samples.append(resized / max(med_tile, 1e-4))

    if len(samples) >= 2:
        stack = np.stack(samples, axis=0)
        emp = np.median(stack, axis=0).astype(np.float32)
        # 在对数域以反射边界平滑 S(u, v)，保留非对称偏心暗角的真实边缘衰减
        log_emp = np.log(np.clip(emp, 0.25, 2.5))
        smooth_log = gaussian_filter(log_emp, sigma=canonical_size / 11.0, mode="reflect")
        canonical_s = np.exp(smooth_log * float(shading_strength)).astype(np.float32)
    else:
        # 完整视野少于 2 块时回退至全像素相位分箱中位数统计
        yy, xx = np.mgrid[0:ah, 0:aw].astype(np.float32)
        u_map = np.mod((yy - oy) / py, 1.0)
        v_map = np.mod((xx - ox) / px, 1.0)
        valid = macro > active_thresh
        canonical_s = np.ones((canonical_size, canonical_size), dtype=np.float32)
        if int(np.sum(valid)) > 64:
            ratio = net / np.maximum(macro, active_thresh * 0.25)
            bi = np.clip((u_map * canonical_size).astype(np.int32), 0, canonical_size - 1)
            bj = np.clip((v_map * canonical_size).astype(np.int32), 0, canonical_size - 1)
            for r_bin in range(canonical_size):
                for c_bin in range(canonical_size):
                    sel = valid & (bi == r_bin) & (bj == c_bin)
                    if np.any(sel):
                        canonical_s[r_bin, c_bin] = float(np.median(ratio[sel]))
            canonical_s = np.exp(
                gaussian_filter(np.log(np.clip(canonical_s, 0.25, 2.5)), sigma=canonical_size / 8.0, mode="reflect")
                * float(shading_strength)
            ).astype(np.float32)

    # 归一化标准暗角场均值为 1.0，保持全局生物荧光定量强度尺度不变
    canonical_s /= max(float(np.mean(canonical_s)), 1e-6)
    canonical_s = np.clip(canonical_s, float(bounds[0]), float(bounds[1])).astype(np.float32)
    canonical_s /= max(float(np.mean(canonical_s)), 1e-6)

    # 按周期相位 (u(y), v(x)) 精确重映射回有效画布每个像素
    yy = np.arange(ah, dtype=np.float32)
    xx = np.arange(aw, dtype=np.float32)
    u_phase = np.mod((yy - float(oy)) / float(py), 1.0) * (canonical_size - 1.0)
    v_phase = np.mod((xx - float(ox)) / float(px), 1.0) * (canonical_size - 1.0)
    map_x, map_y = np.meshgrid(v_phase, u_phase)

    s_full = cv2.remap(
        canonical_s,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # 与检测到的原图接缝羽化带宽匹配平滑，防止羽化接缝被逆补偿过锐化成反向亮线
    if grid.seam_sigma_y > 0.35:
        s_full = gaussian_filter1d(s_full, sigma=grid.seam_sigma_y, axis=0, mode="reflect")
    if grid.seam_sigma_x > 0.35:
        s_full = gaussian_filter1d(s_full, sigma=grid.seam_sigma_x, axis=1, mode="reflect")

    s_full = np.clip(s_full, float(bounds[0]), float(bounds[1])).astype(np.float32)
    return s_full, canonical_s


def equalize_virtual_tile_gains(
    flat_net: np.ndarray,
    grid: MosaicGridGeometry,
    *,
    reg_lambda: float = 0.08,
    max_gain: float = 1.65,
) -> tuple[np.ndarray, np.ndarray]:
    """在虚拟图块网格上求解二维马尔可夫随机场（MRF）分块曝光均衡增益。"""
    ah, aw = flat_net.shape
    y_bounds = np.concatenate([[0.0], grid.seams_y, [float(ah)]])
    x_bounds = np.concatenate([[0.0], grid.seams_x, [float(aw)]])
    n_rows = len(y_bounds) - 1
    n_cols = len(x_bounds) - 1
    n_cells = n_rows * n_cols
    if n_cells <= 1:
        return flat_net.copy(), np.ones((n_rows, n_cols), dtype=np.float32)

    p90 = float(np.percentile(flat_net, 90.0))
    active_floor = max(p90 * 0.06, 1e-3)

    lap = np.diag(np.full(n_cells, reg_lambda, dtype=np.float64))
    rhs = np.zeros(n_cells, dtype=np.float64)

    margin_y = max(1, int(round(grid.seam_sigma_y + 1.0)))
    margin_x = max(1, int(round(grid.seam_sigma_x + 1.0)))
    strip_w = 4

    # 水平接缝 (r, c) <-> (r+1, c)：从两侧内部条带线性外推至接缝处，完整保留自然宏观生物亮度梯度
    for r in range(n_rows - 1):
        sy = int(round(y_bounds[r + 1]))
        top_lim = int(round(y_bounds[r]))
        bot_lim = int(round(y_bounds[r + 2]))
        if (sy - top_lim) < margin_y + 2 * strip_w + 1 or (bot_lim - sy) < margin_y + 2 * strip_w + 1:
            continue
        for c in range(n_cols):
            x0 = int(round(x_bounds[c])) + 2
            x1 = int(round(x_bounds[c + 1])) - 2
            if x1 - x0 < 6:
                continue
            a_near = flat_net[sy - margin_y - strip_w : sy - margin_y, x0:x1].mean(axis=0)
            a_far = flat_net[sy - margin_y - 2 * strip_w : sy - margin_y - strip_w, x0:x1].mean(axis=0)
            b_near = flat_net[sy + margin_y : sy + margin_y + strip_w, x0:x1].mean(axis=0)
            b_far = flat_net[sy + margin_y + strip_w : sy + margin_y + 2 * strip_w, x0:x1].mean(axis=0)

            step_dist = (margin_y + 0.5 * strip_w) / float(strip_w)
            prof_a = a_near + step_dist * (a_near - a_far)
            prof_b = b_near + step_dist * (b_near - b_far)
            valid = (
                (prof_a > active_floor)
                & (prof_b > active_floor)
                & (a_near > active_floor)
                & (b_near > active_floor)
            )
            if int(np.sum(valid)) < max(4, (x1 - x0) // 3):
                continue
            log_ratios = np.log(prof_b[valid] / prof_a[valid])
            med_lr = float(np.median(log_ratios))
            iqr_lr = float(np.percentile(log_ratios, 75.0) - np.percentile(log_ratios, 25.0))
            if abs(med_lr) > 0.60:
                continue
            coherence = float(np.exp(-2.5 * iqr_lr)) * (float(np.sum(valid)) / float(x1 - x0))
            w_edge = 0.85 * coherence
            idx_a = r * n_cols + c
            idx_b = (r + 1) * n_cols + c
            lap[idx_a, idx_a] += w_edge
            lap[idx_b, idx_b] += w_edge
            lap[idx_a, idx_b] -= w_edge
            lap[idx_b, idx_a] -= w_edge
            rhs[idx_a] += w_edge * med_lr
            rhs[idx_b] -= w_edge * med_lr

    # 垂直接缝 (r, c) <-> (r, c+1)：同样执行斜率补偿线性外推
    for c in range(n_cols - 1):
        sx = int(round(x_bounds[c + 1]))
        left_lim = int(round(x_bounds[c]))
        right_lim = int(round(x_bounds[c + 2]))
        if (sx - left_lim) < margin_x + 2 * strip_w + 1 or (right_lim - sx) < margin_x + 2 * strip_w + 1:
            continue
        for r in range(n_rows):
            y0 = int(round(y_bounds[r])) + 2
            y1 = int(round(y_bounds[r + 1])) - 2
            if y1 - y0 < 6:
                continue
            a_near = flat_net[y0:y1, sx - margin_x - strip_w : sx - margin_x].mean(axis=1)
            a_far = flat_net[y0:y1, sx - margin_x - 2 * strip_w : sx - margin_x - strip_w].mean(axis=1)
            b_near = flat_net[y0:y1, sx + margin_x : sx + margin_x + strip_w].mean(axis=1)
            b_far = flat_net[y0:y1, sx + margin_x + strip_w : sx + margin_x + 2 * strip_w].mean(axis=1)

            step_dist = (margin_x + 0.5 * strip_w) / float(strip_w)
            prof_a = a_near + step_dist * (a_near - a_far)
            prof_b = b_near + step_dist * (b_near - b_far)
            valid = (
                (prof_a > active_floor)
                & (prof_b > active_floor)
                & (a_near > active_floor)
                & (b_near > active_floor)
            )
            if int(np.sum(valid)) < max(4, (y1 - y0) // 3):
                continue
            log_ratios = np.log(prof_b[valid] / prof_a[valid])
            med_lr = float(np.median(log_ratios))
            iqr_lr = float(np.percentile(log_ratios, 75.0) - np.percentile(log_ratios, 25.0))
            if abs(med_lr) > 0.60:
                continue
            coherence = float(np.exp(-2.5 * iqr_lr)) * (float(np.sum(valid)) / float(y1 - y0))
            w_edge = 0.85 * coherence
            idx_a = r * n_cols + c
            idx_b = r * n_cols + (c + 1)
            lap[idx_a, idx_a] += w_edge
            lap[idx_b, idx_b] += w_edge
            lap[idx_a, idx_b] -= w_edge
            lap[idx_b, idx_a] -= w_edge
            rhs[idx_a] += w_edge * med_lr
            rhs[idx_b] -= w_edge * med_lr

    alpha = np.linalg.solve(lap, rhs).reshape(n_rows, n_cols)
    alpha -= float(np.mean(alpha))
    cap = float(np.log(max(max_gain, 1.05)))
    gains = np.exp(np.clip(alpha, -cap, cap)).astype(np.float32)

    # 栅格化分块增益场，并按有效接缝羽化带宽做轻度平滑
    gain_map = np.ones((ah, aw), dtype=np.float32)
    for r in range(n_rows):
        ry0, ry1 = int(round(y_bounds[r])), int(round(y_bounds[r + 1]))
        for c in range(n_cols):
            cx0, cx1 = int(round(x_bounds[c])), int(round(x_bounds[c + 1]))
            gain_map[ry0:ry1, cx0:cx1] = gains[r, c]

    blur_y = max(grid.seam_sigma_y, 0.8)
    blur_x = max(grid.seam_sigma_x, 0.8)
    gain_map = gaussian_filter(gain_map, sigma=(blur_y, blur_x), mode="nearest").astype(np.float32)
    return (flat_net * gain_map).astype(np.float32), gains


def eliminate_seam_discontinuities(
    equalized_net: np.ndarray,
    grid: MosaicGridGeometry,
    *,
    seam_half_width: int = 0,
    device: str = "cpu",
) -> np.ndarray:
    """两步跨缝消痕：第 1 步切向升余弦阶跃抵消，第 2 步高低频分离 + PyTorch 二维调和十字路口桥接。"""
    ah, aw = equalized_net.shape
    work = equalized_net.astype(np.float32).copy()

    # 第 1 步：沿接缝切向平滑估计相干法向阶跃，并用反对称升余弦斜坡局部抵消
    p90 = max(float(np.percentile(work, 90.0)), 1e-4)
    empty_floor = 0.04 * p90

    hw_x = seam_half_width if seam_half_width > 0 else int(np.clip(round(0.14 * grid.pitch_x), 4, 12))
    hw_y = seam_half_width if seam_half_width > 0 else int(np.clip(round(0.14 * grid.pitch_y), 4, 12))

    # 垂直接缝切向阶跃抵消（保留垂直方向高频细胞纹理）
    tang_sigma_y = max(0.16 * grid.pitch_y, 4.0)
    for sx_f in grid.seams_x:
        sx = int(round(sx_f))
        if sx - hw_x < 1 or sx + hw_x >= aw - 1:
            continue
        left_ref = gaussian_filter1d(work[:, max(0, sx - 2) : sx].mean(axis=1), sigma=tang_sigma_y, mode="reflect")
        right_ref = gaussian_filter1d(work[:, sx : min(aw, sx + 2)].mean(axis=1), sigma=tang_sigma_y, mode="reflect")
        jump = right_ref - left_ref
        both_active = (left_ref > empty_floor) & (right_ref > empty_floor)
        jump = np.where(both_active, np.clip(jump, -0.35 * p90, 0.35 * p90), 0.0)
        for dx in range(-hw_x, hw_x):
            col = sx + dx
            dist = abs(dx + 0.5) / float(hw_x)
            if dist >= 1.0:
                continue
            decay = 0.5 * (1.0 + np.cos(np.pi * dist))
            sign = 0.5 if dx < 0 else -0.5
            work[:, col] = np.maximum(work[:, col] + (sign * decay * jump).astype(np.float32), 0.0)

    # 水平接缝切向阶跃抵消
    tang_sigma_x = max(0.16 * grid.pitch_x, 4.0)
    for sy_f in grid.seams_y:
        sy = int(round(sy_f))
        if sy - hw_y < 1 or sy + hw_y >= ah - 1:
            continue
        top_ref = gaussian_filter1d(work[max(0, sy - 2) : sy, :].mean(axis=0), sigma=tang_sigma_x, mode="reflect")
        bot_ref = gaussian_filter1d(work[sy : min(ah, sy + 2), :].mean(axis=0), sigma=tang_sigma_x, mode="reflect")
        jump = bot_ref - top_ref
        both_active = (top_ref > empty_floor) & (bot_ref > empty_floor)
        jump = np.where(both_active, np.clip(jump, -0.35 * p90, 0.35 * p90), 0.0)
        for dy in range(-hw_y, hw_y):
            row = sy + dy
            dist = abs(dy + 0.5) / float(hw_y)
            if dist >= 1.0:
                continue
            decay = 0.5 * (1.0 + np.cos(np.pi * dist))
            sign = 0.5 if dy < 0 else -0.5
            work[row, :] = np.maximum(work[row, :] + (sign * decay * jump).astype(np.float32), 0.0)

    # 第 2 步：二维 PyTorch 调和（拉普拉斯）边值求解，抹平接缝带及四角十字交汇暗槽
    band_y = max(3, int(round(max(grid.seam_sigma_y * 2.2, 0.09 * grid.pitch_y))))
    band_x = max(3, int(round(max(grid.seam_sigma_x * 2.2, 0.09 * grid.pitch_x))))
    band_y = min(band_y, max(int(0.22 * grid.pitch_y), 3))
    band_x = min(band_x, max(int(0.22 * grid.pitch_x), 3))

    yy = np.arange(ah, dtype=np.float32)
    xx = np.arange(aw, dtype=np.float32)

    wy_1d = np.zeros(ah, dtype=np.float32)
    for sy_f in grid.seams_y:
        d = np.abs(yy - float(sy_f)) / float(band_y)
        wy_1d = np.maximum(wy_1d, np.where(d < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, 1.0))), 0.0))

    wx_1d = np.zeros(aw, dtype=np.float32)
    for sx_f in grid.seams_x:
        d = np.abs(xx - float(sx_f)) / float(band_x)
        wx_1d = np.maximum(wx_1d, np.where(d < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, 1.0))), 0.0))

    seam_weight = np.maximum(wy_1d[:, None], wx_1d[None, :]).astype(np.float32)

    # 在真实前景与未扫描纯黑空槽交界处关小调和门控，保持空白槽边界锐利不溢光
    local_min = cv2.erode(work, np.ones((2 * band_y + 1, 2 * band_x + 1), dtype=np.uint8))
    local_max = cv2.dilate(work, np.ones((2 * band_y + 1, 2 * band_x + 1), dtype=np.uint8))
    active_gate = np.where(
        (local_max > 2.5 * empty_floor) & (local_min < 0.8 * empty_floor),
        0.15,
        1.0,
    ).astype(np.float32)
    active_gate = gaussian_filter(active_gate, sigma=2.0).astype(np.float32)
    blend_alpha = seam_weight * active_gate

    if float(np.max(blend_alpha)) <= 1e-4:
        return work

    # 分离细细胞高频细节与低频照明载波，仅在低频载波上求解二维调和方程
    detail_sigma = 1.35
    low_freq = gaussian_filter(work, sigma=detail_sigma, mode="reflect").astype(np.float32)
    high_freq = work - low_freq
    # 仅在 1-px 接缝核心极窄处温和衰减冲激伪影，周围细胞细结构完整保留
    core_damp = 1.0 - 0.55 * np.power(seam_weight, 3.0)
    high_freq = high_freq * core_damp

    dev = torch.device(device)
    with torch.no_grad():
        u = torch.from_numpy(low_freq)[None, None].to(device=dev, dtype=torch.float32)
        u_init = u.clone()
        alpha_t = torch.from_numpy(blend_alpha > 0.08)[None, None].to(device=dev)
        blend_w = torch.from_numpy(blend_alpha)[None, None].to(device=dev, dtype=torch.float32)

        lap_kernel = torch.tensor(
            [[[[0.05, 0.20, 0.05], [0.20, 0.00, 0.20], [0.05, 0.20, 0.05]]]],
            device=dev,
            dtype=torch.float32,
        )
        n_iters = max(48, int(max(band_y, band_x) * 8))
        for _ in range(n_iters):
            padded = F.pad(u, (1, 1, 1, 1), mode="reflect")
            avg = F.conv2d(padded, lap_kernel)
            u = torch.where(alpha_t, avg, u_init)

        u_final = (1.0 - blend_w) * u_init + blend_w * u
        reconstructed = u_final[0, 0].cpu().numpy() + high_freq

    return np.maximum(reconstructed, 0.0).astype(np.float32)


def measure_seam_jump_energy(plane: np.ndarray, grid: MosaicGridGeometry) -> float:
    """量化全部检测接缝处的平均跨缝阶跃梯度能量（相对视野内部梯度中位数）。"""
    active = plane[grid.active_y0 : grid.active_y1, grid.active_x0 : grid.active_x1].astype(np.float64)
    ah, aw = active.shape
    dy = np.abs(active[1:, :] - active[:-1, :]).mean(axis=1)
    dx = np.abs(active[:, 1:] - active[:, :-1]).mean(axis=0)

    seam_vals: list[float] = []
    for sy in grid.seams_y:
        idx = int(np.clip(round(sy) - 1, 0, ah - 2))
        lo = max(0, idx - 1)
        hi = min(ah - 1, idx + 2)
        seam_vals.append(float(np.max(dy[lo:hi])))
    for sx in grid.seams_x:
        idx = int(np.clip(round(sx) - 1, 0, aw - 2))
        lo = max(0, idx - 1)
        hi = min(aw - 1, idx + 2)
        seam_vals.append(float(np.max(dx[lo:hi])))

    if not seam_vals:
        return 0.0
    bg_grad = 0.5 * (float(np.median(dy)) + float(np.median(dx)))
    return float(max(np.mean(seam_vals) - bg_grad, 0.0))
