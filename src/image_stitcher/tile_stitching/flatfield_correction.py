"""阶段 1 与阶段 3.5：多模态平场/暗角校正与无标记加性背景碗面估计模块。

支持自动模态识别及以下三类显微成像物理模型（兼容手动平场/暗场与全自动回顾估计）：
- 荧光显微（`fluorescence`）：乘性照明暗角场 S(y, x) + 相机电子暗偏置 D(y, x)；
  在共聚焦/STED 等零背景稀疏样本上自动切换至阶段 3.5 重叠区比值求解（与细胞占据率无关）；
- 透射明场（`brightfield`）：形态学闭运算提取亮背景照明包络 + 乘性平场校正；
- 无标记定量相位/折射率（`quantitative_phase`，如 3D PGT / ODT）：
  零均值加性光学碗面 B(y, x)，并在阶段 3.5 通过重叠区差分偶函数基底精确求解，消除组织偏置与线性倾斜规范自由度。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, grey_opening, map_coordinates

from .modality import (
    MODALITY_BRIGHTFIELD,
    MODALITY_FLUORESCENCE,
    MODALITY_QUANTITATIVE_PHASE,
    SUPPORTED_MODALITIES,
    detect_imaging_modality,
    get_modality_policy,
)

SUPPORTED_VIGNETTING_MODES = (
    "auto",
    "circular",
    "ellipsoidal",
    "polynomial",
    "log_polar",
    "additive_polynomial",
    "none",
)


@dataclass(frozen=True)
class VignettingProfile:
    """估计得到的平场/暗角校正结果，包含乘性照明场 S(y,x)、暗偏置 D(y,x) 与加性碗面 B(y,x)。"""

    shading: np.ndarray
    dark_offset: np.ndarray
    additive_background: np.ndarray
    correction_kind: str
    mode: str
    modality: str
    normalization: str
    peak_to_corner: float
    diagnostics: dict[str, Any]


def _fill_nonfinite_with_median(plane: np.ndarray) -> np.ndarray:
    """在背景/平场估计阶段将个别 NaN/Inf 替换为有限像元中位数，防止单点异常污染整幅拟合场。"""
    if np.all(np.isfinite(plane)):
        return plane
    fin = np.isfinite(plane)
    fill_val = float(np.median(plane[fin])) if bool(np.any(fin)) else 0.0
    return np.where(fin, plane, np.float32(fill_val)).astype(np.float32)


def _project_lateral(tile: np.ndarray, *, preserve_nonfinite: bool = False) -> np.ndarray:
    """将 2D `(Y, X)` 或 3D `(Z, Y, X)` 视野投影为横向二维平均平面用于光学场估计。"""
    arr = np.asarray(tile, dtype=np.float32)
    if arr.ndim == 3:
        if np.all(np.isfinite(arr)):
            return arr.mean(axis=0, dtype=np.float32)
        fin = np.isfinite(arr)
        cnt = fin.sum(axis=0)
        safe_sum = np.where(fin, arr, np.float32(0.0)).sum(axis=0, dtype=np.float32)
        proj = np.where(cnt > 0, safe_sum / np.maximum(cnt, 1), np.nan).astype(np.float32)
        return proj if preserve_nonfinite else _fill_nonfinite_with_median(proj)
    if arr.ndim == 2:
        return arr if preserve_nonfinite else _fill_nonfinite_with_median(arr)
    raise ValueError(f"输入视野维度必须为 2D (Y, X) 或 3D (Z, Y, X)，当前为 {arr.shape}")


def _design_matrix(u: np.ndarray, v: np.ndarray, basis: str) -> tuple[np.ndarray, np.ndarray]:
    """构造归一化极坐标下的多项式设计矩阵与对应 Tikhonov 正则对角阵。"""
    r2 = u * u + v * v
    r4 = r2 * r2
    r6 = r4 * r2
    if basis == "circular":
        mat = np.column_stack([np.ones_like(u), u, v, r2, r4, r6])
        reg = np.diag([0.0, 2e-3, 2e-3, 2e-3, 2e-2, 4e-2])
        return mat, reg
    if basis == "ellipsoidal":
        mat = np.column_stack([np.ones_like(u), u, v, r2, u * u - v * v, 2.0 * u * v, r4])
        reg = np.diag([0.0, 2e-3, 2e-3, 2e-3, 5e-3, 5e-3, 2e-2])
        return mat, reg
    if basis == "even_bowl":
        # 仅保留偶对称项，避免视野数较少时样本分布不均引入伪线性锯齿斜坡
        mat = np.column_stack([np.ones_like(u), r2, u * u - v * v, 2.0 * u * v, r4, r6])
        reg = np.diag([0.0, 2e-3, 5e-3, 5e-3, 2e-2, 4e-2])
        return mat, reg
    # 默认 10 项各向异性 Zernike/径向多项式基底
    mat = np.column_stack(
        [
            np.ones_like(u),
            u,
            v,
            r2,
            u * u - v * v,
            2.0 * u * v,
            u * r2,
            v * r2,
            r4,
            r6,
        ]
    )
    reg = np.diag([0.0, 1e-3, 1e-3, 2e-3, 5e-3, 5e-3, 1e-2, 1e-2, 2e-2, 4e-2])
    return mat, reg


def _has_independent_empty_tile_floor(stack: np.ndarray) -> bool:
    """检查多视野荧光堆栈是否存在独立低信号空白背景视野（抗致密组织内少量亮点干扰）。

    当照明平坦（无径向暗角调制）时，均匀致密组织与相机暗底 DC 不可辨识；只有当至少一个视野
    整体（95% 分位）落在低底噪区且与含样本视野的 95% 分位存在 >= 2x 分离时，才认为存在真实空白背景。
    """
    if stack.ndim != 3 or stack.shape[0] < 2:
        return False
    step_y = max(1, stack.shape[1] // 96)
    step_x = max(1, stack.shape[2] // 96)
    sub = stack[:, ::step_y, ::step_x]
    tile_p95 = np.percentile(sub, 95.0, axis=(1, 2))
    lo_p95 = float(np.min(tile_p95))
    hi_p95 = float(np.max(tile_p95))
    return bool(hi_p95 >= 2.0 * max(lo_p95, 1e-6) and (hi_p95 - lo_p95) > 1e-3)


def _estimate_pedestal_from_radial_floor(
    stack: np.ndarray,
    dark_quantile: float,
    *,
    require_empty_tile_when_flat: bool = False,
) -> float:
    """利用中心环与外环的背景底噪及前景对比度衰减比，分离相机电子暗偏置 D 与受暗角调制的漫反射背景。"""
    _, h, w = stack.shape
    abs_min = float(np.percentile(stack, max(dark_quantile * 0.5, 0.3)))
    if abs_min <= 0.0:
        return 0.0

    # 下采样至 <= 128 进行抗噪径向统计，兼顾精度与大图速度
    ds_h = min(h, 128)
    ds_w = min(w, 128)
    if ds_h < h or ds_w < w:
        small = np.stack([cv2.resize(t, (ds_w, ds_h), interpolation=cv2.INTER_AREA) for t in stack], axis=0)
    else:
        small = stack
    sm_tiles = np.stack([gaussian_filter(t, sigma=1.5) for t in small], axis=0)

    yy, xx = np.mgrid[0:ds_h, 0:ds_w].astype(np.float32)
    yc, xc = 0.5 * (ds_h - 1.0), 0.5 * (ds_w - 1.0)
    rad_norm = np.hypot(yy - yc, xx - xc) / max(float(np.hypot(yc, xc)), 1.0)

    inner_mask = rad_norm <= 0.40
    outer_mask = rad_norm >= 0.72

    f_in_tiles = np.percentile(sm_tiles[:, inner_mask], max(dark_quantile, 3.0), axis=1)
    f_out_tiles = np.percentile(sm_tiles[:, outer_mask], max(dark_quantile, 3.0), axis=1)

    # 若中心与边缘底噪基本持平，则几乎无暗角调制背景；此时无径向暗角可辨识性，
    # 若开启致密组织保护则仅在存在独立空白背景视野证据时估计暗底，否则保守返回 0 保留未知 DC。
    if float(np.median(f_in_tiles)) <= 1.035 * max(float(np.median(f_out_tiles)), 1e-6):
        if require_empty_tile_when_flat and not _has_independent_empty_tile_floor(stack):
            return 0.0
        return float(np.clip(np.min(f_out_tiles), 0.0, abs_min))

    # 由前后景动态范围比值 lam = C_out / C_in 近似外环暗角衰减，反解 D = (F_out - lam * F_in) / (1 - lam)
    c_in_tiles = np.percentile(sm_tiles[:, inner_mask], 92.0, axis=1) - np.percentile(
        sm_tiles[:, inner_mask], 8.0, axis=1
    )
    c_out_tiles = np.percentile(sm_tiles[:, outer_mask], 92.0, axis=1) - np.percentile(
        sm_tiles[:, outer_mask], 8.0, axis=1
    )
    valid_c = c_in_tiles > np.maximum(0.45 * f_in_tiles, 1e-3)
    if int(np.sum(valid_c)) >= 2:
        ratios = c_out_tiles[valid_c] / c_in_tiles[valid_c]
        lam = float(np.median(ratios))
        if 0.35 <= lam <= 0.96:
            d_candidates = (f_out_tiles[valid_c] - lam * f_in_tiles[valid_c]) / max(1.0 - lam, 0.05)
            d_est = float(np.median(d_candidates))
            return float(np.clip(d_est, 0.0, float(np.min(f_out_tiles)) * 0.80))

    if require_empty_tile_when_flat and not _has_independent_empty_tile_floor(stack):
        return 0.0
    return float(np.clip(0.25 * float(np.min(f_out_tiles)), 0.0, float(np.min(f_out_tiles)) * 0.50))


def _fit_multiplicative_polynomial(
    envelope_ds: np.ndarray,
    weight_ds: np.ndarray,
    out_hw: tuple[int, int],
    *,
    basis: str,
    asymmetric_sign: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """在对数域使用非对称 Huber IRLS 拟合平滑乘性照明曲面，并三次插值还原至原始分辨率。"""
    ds_h, ds_w = envelope_ds.shape
    yy, xx = np.mgrid[0:ds_h, 0:ds_w].astype(np.float64)
    yc = 0.5 * (ds_h - 1.0)
    xc = 0.5 * (ds_w - 1.0)
    radius = max(float(np.hypot(yc, xc)), 1.0)
    u = ((yy - yc) / radius).ravel()
    v = ((xx - xc) / radius).ravel()

    valid = (weight_ds.ravel() > 1e-5) & (envelope_ds.ravel() > 1e-5)
    design_ds, reg = _design_matrix(u, v, basis)
    if int(valid.sum()) < 24:
        return np.ones(out_hw, dtype=np.float32), np.zeros(design_ds.shape[1], dtype=np.float32)

    x_mat = design_ds[valid]
    y_vec = np.log(np.maximum(envelope_ds.ravel()[valid], 1e-5)).astype(np.float64)
    base_w = weight_ds.ravel()[valid].astype(np.float64)
    w_irls = base_w.copy()
    coeffs = np.zeros(x_mat.shape[1], dtype=np.float64)

    for _ in range(8):
        wx = x_mat * w_irls[:, None]
        coeffs = np.linalg.solve(x_mat.T @ wx + reg, x_mat.T @ (w_irls * y_vec))
        residual = y_vec - x_mat @ coeffs
        mad = float(np.median(np.abs(residual - np.median(residual)))) * 1.4826 + 1e-4
        huber_k = 1.35 * mad
        abs_r = np.abs(residual)
        psi = np.where(abs_r <= huber_k, 1.0, huber_k / np.maximum(abs_r, 1e-8))
        # 荧光下压低正向残差（残留亮细胞），明场下压低负向残差（残留暗吸收物）
        if asymmetric_sign > 0:
            psi = np.where(residual > huber_k, 0.35 * psi, psi)
        elif asymmetric_sign < 0:
            psi = np.where(residual < -huber_k, 0.35 * psi, psi)
        w_irls = base_w * psi

    fit_ds = np.exp(np.clip(design_ds @ coeffs, -2.0, 1.0)).reshape(ds_h, ds_w).astype(np.float32)
    h, w = out_hw
    fitted = cv2.resize(fit_ds, (w, h), interpolation=cv2.INTER_CUBIC) if (ds_h != h or ds_w != w) else fit_ds
    return fitted.astype(np.float32), coeffs.astype(np.float32)


def _fit_additive_bowl(
    stack: np.ndarray,
    out_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """阶段 1 加性背景碗面初估计：对去中值后的多视野中位数平面拟合零均值平滑碗面。"""
    n_tiles, h, w = stack.shape
    ds_h = min(h, 96)
    ds_w = min(w, 96)
    ds_tiles = np.stack([cv2.resize(t, (ds_w, ds_h), interpolation=cv2.INTER_AREA) for t in stack], axis=0)
    # 先扣除各视野各自常数中位数，消除图块间基线漂移对共享碗面的干扰
    tile_meds = np.median(ds_tiles.reshape(n_tiles, -1), axis=1)
    centered = ds_tiles - tile_meds[:, None, None]
    med_map = np.median(centered, axis=0).astype(np.float64)

    yy, xx = np.mgrid[0:ds_h, 0:ds_w].astype(np.float64)
    yc = 0.5 * (ds_h - 1.0)
    xc = 0.5 * (ds_w - 1.0)
    radius = max(float(np.hypot(yc, xc)), 1.0)
    u = ((yy - yc) / radius).ravel()
    v = ((xx - xc) / radius).ravel()

    # 视野数 <= 6 时强制使用偶对称基底，防止组织偏置在视野一侧引发伪线性斜坡
    basis = "even_bowl" if n_tiles <= 6 else "ellipsoidal"
    design_ds, reg = _design_matrix(u, v, basis)
    y_vec = med_map.ravel()
    w_irls = np.ones_like(y_vec)
    coeffs = np.zeros(design_ds.shape[1], dtype=np.float64)

    for _ in range(8):
        wx = design_ds * w_irls[:, None]
        coeffs = np.linalg.solve(design_ds.T @ wx + reg, design_ds.T @ (w_irls * y_vec))
        residual = y_vec - design_ds @ coeffs
        mad = float(np.median(np.abs(residual - np.median(residual)))) * 1.4826 + 1e-8
        huber_k = 1.35 * mad
        abs_r = np.abs(residual)
        w_irls = np.where(abs_r <= huber_k, 1.0, huber_k / np.maximum(abs_r, 1e-10))

    bowl_ds = (design_ds @ coeffs).reshape(ds_h, ds_w).astype(np.float32)
    bowl_ds -= float(np.mean(bowl_ds))
    bowl_full = cv2.resize(bowl_ds, (w, h), interpolation=cv2.INTER_CUBIC) if (ds_h != h or ds_w != w) else bowl_ds
    bowl_full -= float(np.mean(bowl_full))
    return bowl_full.astype(np.float32), coeffs.astype(np.float32)


def _fit_log_polar_surface(envelope_ds: np.ndarray, weight_ds: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """对数极坐标重采样与低阶角向谐波滤波拟合暗角曲面（对标 Huygens Log-Polar 模型）。"""
    dh, dw = envelope_ds.shape
    yc = 0.5 * (dh - 1.0)
    xc = 0.5 * (dw - 1.0)
    max_r = float(np.hypot(yc, xc)) + 1.0
    n_theta = 72
    n_rho = 64

    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
    rhos = np.linspace(0.0, np.log1p(max_r), n_rho, dtype=np.float32)
    radii = np.expm1(rhos)
    map_y = yc + np.sin(thetas)[:, None] * radii[None, :]
    map_x = xc + np.cos(thetas)[:, None] * radii[None, :]

    lp_val = cv2.remap(
        envelope_ds.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    lp_w = cv2.remap(
        weight_ds.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    log_lp = np.log(np.maximum(lp_val, 1e-5))

    # 角度方向周期延拓后进行加权高斯平滑，并仅保留前 2 阶角向傅里叶谐波
    pad_t = 12
    padded_num = np.pad(log_lp * lp_w, ((pad_t, pad_t), (0, 0)), mode="wrap")
    padded_den = np.pad(lp_w, ((pad_t, pad_t), (0, 0)), mode="wrap")
    smooth_num = gaussian_filter(padded_num, sigma=(4.5, 5.5), mode="nearest")[pad_t:-pad_t]
    smooth_den = gaussian_filter(padded_den, sigma=(4.5, 5.5), mode="nearest")[pad_t:-pad_t]
    smooth_log = smooth_num / np.maximum(smooth_den, 1e-5)

    fft_theta = np.fft.rfft(smooth_log, axis=0)
    fft_theta[3:, :] = 0.0
    smooth_log = np.fft.irfft(fft_theta, n=n_theta, axis=0).astype(np.float32)

    # 逆映射回笛卡尔坐标系
    yy, xx = np.mgrid[0:dh, 0:dw].astype(np.float32)
    dy = yy - yc
    dx = xx - xc
    ang = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    rho_px = np.log1p(np.hypot(dy, dx))
    idx_x = (rho_px / np.log1p(max_r)) * (n_rho - 1.0)
    idx_y = (ang / (2.0 * np.pi)) * n_theta
    wrapped = np.vstack([smooth_log, smooth_log[:1, :]])
    cart_log = cv2.remap(
        wrapped,
        idx_x.astype(np.float32),
        idx_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    surf_ds = np.exp(np.clip(cart_log, -2.0, 1.0)).astype(np.float32)
    h, w = out_hw
    return cv2.resize(surf_ds, (w, h), interpolation=cv2.INTER_CUBIC) if (dh != h or dw != w) else surf_ds


def _peak_to_corner(shading: np.ndarray) -> float:
    """计算照明暗角场的中心峰值与四角均值之比，衡量光学暗角严重程度。"""
    h, w = shading.shape
    ch, cw = max(1, h // 10), max(1, w // 10)
    corners = float(
        np.mean(
            [
                shading[:ch, :cw].mean(),
                shading[:ch, -cw:].mean(),
                shading[-ch:, :cw].mean(),
                shading[-ch:, -cw:].mean(),
            ]
        )
    )
    return float(np.max(shading) / max(corners, 1e-6))


def _estimate_sparse_fg_shading(
    active_net: np.ndarray,
    out_hw: tuple[int, int],
    *,
    basis: str,
    normalization: str,
    bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """暗背景稀疏荧光（如共聚焦/STED）阶段 1 的占据率无偏暗角先验估计（带经验贝叶斯收缩）。"""
    n_act, h, w = active_net.shape
    sy = max(1, h // 256)
    sx = max(1, w // 256)
    grid_n = 16
    bin_vals: list[list[list[float]]] = [[[] for _ in range(grid_n)] for _ in range(grid_n)]
    n_fg_tiles = 0

    for k in range(n_act):
        sub = active_net[k][::sy, ::sx].astype(np.float32)
        sub = gaussian_filter(sub, sigma=1.0 if (sy == 1 and sx == 1) else 0.7, mode="reflect")
        sh, sw = sub.shape
        p99 = float(np.percentile(sub, 99.0))
        low = sub[sub <= float(np.percentile(sub, 60.0))]
        bg_med = float(np.median(low)) if low.size else 0.0
        bg_mad = float(np.median(np.abs(low - bg_med))) * 1.4826 if low.size else 0.0
        thr = max(bg_med + 4.5 * bg_mad, bg_med + 0.05 * max(p99 - bg_med, 0.0), 1e-5)
        fg = sub > thr
        if int(fg.sum()) < max(40, int(0.005 * sh * sw)):
            continue
        n_fg_tiles += 1
        fg_scale = max(float(np.percentile(sub[fg], 75.0)), 1e-6)
        ys = np.linspace(0, sh, grid_n + 1, dtype=int)
        xs = np.linspace(0, sw, grid_n + 1, dtype=int)
        min_cell_px = max(6, int(0.04 * (sh / grid_n) * (sw / grid_n)))
        for gy in range(grid_n):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            for gx in range(grid_n):
                x0, x1 = int(xs[gx]), int(xs[gx + 1])
                m = fg[y0:y1, x0:x1]
                if int(m.sum()) >= min_cell_px:
                    cell = sub[y0:y1, x0:x1]
                    bin_vals[gy][gx].append(float(np.percentile(cell[m], 85.0)) / fg_scale)

    ones = np.ones(out_hw, dtype=np.float32)
    if n_fg_tiles < 2:
        return ones, np.zeros(1, dtype=np.float32), {"sparse_fg_tiles": n_fg_tiles, "sparse_shrink": 0.0}

    env = np.ones((grid_n, grid_n), dtype=np.float64)
    w_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    min_t = 2 if n_fg_tiles >= 5 else 1
    for gy in range(grid_n):
        for gx in range(grid_n):
            vs = bin_vals[gy][gx]
            if len(vs) >= min_t:
                env[gy, gx] = float(np.median(vs))
                w_grid[gy, gx] = float(len(vs))

    valid = w_grid > 0
    if int(valid.sum()) < 16:
        return ones, np.zeros(1, dtype=np.float32), {"sparse_fg_tiles": n_fg_tiles, "sparse_shrink": 0.0}

    yy, xx = np.mgrid[0:grid_n, 0:grid_n].astype(np.float64)
    yc, xc = 0.5 * (grid_n - 1.0), 0.5 * (grid_n - 1.0)
    rad = max(float(np.hypot(yc, xc)), 1.0)
    u = ((yy - yc) / rad).ravel()
    v = ((xx - xc) / rad).ravel()

    eff_basis = "ellipsoidal" if (basis in {"polynomial", "log_polar"} and n_fg_tiles <= 16) else basis
    design, reg = _design_matrix(u, v, eff_basis)
    w_tot = float(np.sum(w_grid[valid]))
    reg_s = reg * max(1.0, 0.08 * w_tot)
    reg_s[0, 0] = 0.0

    x_mat = design[valid.ravel()]
    y_vec = np.log(np.maximum(env.ravel()[valid.ravel()], 1e-3))
    bw = w_grid.ravel()[valid.ravel()]
    w_irls = bw.copy()
    coeffs = np.zeros(x_mat.shape[1], dtype=np.float64)
    for _ in range(8):
        wx = x_mat * w_irls[:, None]
        coeffs = np.linalg.solve(x_mat.T @ wx + reg_s, x_mat.T @ (w_irls * y_vec))
        res = y_vec - x_mat @ coeffs
        mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826 + 1e-4
        hk = 1.35 * mad
        ar = np.abs(res)
        w_irls = bw * np.where(ar <= hk, 1.0, hk / np.maximum(ar, 1e-8))

    # 经验贝叶斯信噪比收缩：当拟合方差相对残差不显著时自动向平坦场 1.0 收缩，避免凭空伪造暗角
    pred = x_mat @ coeffs
    pred_centered = pred - float(np.average(pred, weights=bw))
    res_final = y_vec - pred
    var_fit = float(np.average(pred_centered**2, weights=bw))
    var_res = float(np.average(res_final**2, weights=bw))
    snr = var_fit / max(var_res, 1e-6)
    shrink = float(np.clip(snr / (snr + 0.15), 0.0, 1.0))
    coeffs_shrunk = coeffs.copy()
    coeffs_shrunk[1:] *= shrink

    fy, fx = np.mgrid[0:64, 0:64].astype(np.float64)
    fu = ((fy - 31.5) / float(np.hypot(31.5, 31.5))).ravel()
    fv = ((fx - 31.5) / float(np.hypot(31.5, 31.5))).ravel()
    fdesign, _ = _design_matrix(fu, fv, eff_basis)
    fit_64 = np.exp(np.clip(fdesign @ coeffs_shrunk, -1.5, 0.5)).reshape(64, 64).astype(np.float32)
    fit_full = cv2.resize(fit_64, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_CUBIC)
    ref = max(float(np.max(fit_full) if normalization == "peak" else np.mean(fit_full)), 1e-6)
    shading = np.clip(fit_full / ref, bounds[0], bounds[1]).astype(np.float32)
    return (
        shading,
        coeffs_shrunk.astype(np.float32),
        {
            "sparse_fg_tiles": int(n_fg_tiles),
            "sparse_valid_bins": int(valid.sum()),
            "sparse_snr": float(snr),
            "sparse_shrink": float(shrink),
        },
    )


def _stationary_contrast_field(
    field: np.ndarray,
    positions: np.ndarray,
    tile_hw: tuple[int, int],
) -> np.ndarray | None:
    """Fit smooth detector variation from differences, never from shared specimen levels.

    A specimen periodic at the scan step is in the difference operator's null
    space. When views repeat, fitting its intensity envelope is unsafe. A small
    polynomial basis on measured differences excludes that periodic component.
    """
    h, w = tile_hw
    dh, dw = field.shape
    yy, xx = np.mgrid[:dh, :dw]

    def basis(y, x):
        u, v = 2 * y / (dh - 1) - 1, 2 * x / (dw - 1) - 1
        return np.stack([u**i * v ** (k - i) for k in range(1, 5) for i in range(k + 1)], axis=-1)

    features = basis(yy, xx)
    blocks, targets = [], []
    steps = set()
    for i, origin in enumerate(positions):
        for dy, dx in positions[i + 1 :] - origin:
            if abs(dy) > h - 12 or abs(dx) > w - 12:
                continue
            key = (round(dy), round(dx))
            if key in steps:
                continue
            steps.add(key)
            y, x = yy - dy * dh / h, xx - dx * dw / w
            ok = (y >= 0) & (y <= dh - 1) & (x >= 0) & (x <= dw - 1)
            sel = np.flatnonzero(ok)[:: max(1, int(ok.sum()) // 2048)]
            j, k = np.unravel_index(sel, ok.shape)
            ys, xs = y[j, k], x[j, k]
            blocks.append(features[j, k] - basis(ys, xs))
            targets.append(field[j, k] - map_coordinates(field, [ys, xs], order=1))
    if not blocks:
        return None
    design = np.vstack(blocks)
    rhs = np.concatenate(targets)
    u_svd, s_svd, vt_svd = np.linalg.svd(design, full_matrices=False)
    if s_svd.size == 0 or s_svd[0] <= 1e-12:
        return None
    keep = s_svd >= (1e-2 * float(s_svd[0]))
    if not np.any(keep):
        return None
    coef = vt_svd[keep].T @ ((u_svd[:, keep].T @ rhs) / s_svd[keep])
    return (features @ coef).astype(np.float32)


def _estimate_stationary_2d_dark_stray(
    raw_planes: list[np.ndarray],
    planes: list[np.ndarray],
    pos_yx: np.ndarray,
    base_dark: np.ndarray,
    *,
    dark_is_calibrated: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """从大网格（>= 12 视野）荧光数据中估计经重叠差分闭环验证的非对称 2D 静止杂散光/暗场偏移 D(y, x)。

    物理根因（转盘共聚焦 / 宽场荧光）：
        I_k(u) = g_k * S(u) * F(p) + D(u)
    为彻底阻断周期等于扫描步距的真实样本（AT=0，即使叠加任意逐视野基座偏移 a_k）泄漏进非参数 p15 候选，
    统一采用可辨识分量分解 C = alpha_p * C_poly + alpha_r * R_nonpoly：
    1. C_poly 严格由重叠差分空间 SVD 拟合，天然正交于所有同周期样本零空间；
    2. 非多项式残余 R_nonpoly 必须在去除 C_poly 后的重叠残差上独立通过 obs_ratio >= 0.35、
       2-fold 留出 CV（额外增益 >= 5%）、全量 Huber IRLS 与 ±1 px 位姿扰动四重门控后才允许叠加；
    3. 仅当未提供人工标定暗场且去杂散光后存在独立空白背景视野时，才在干净堆栈上复核相机标量暗底。
    """
    n_tiles = len(planes)
    h, w = planes[0].shape
    if n_tiles < 12 or min(h, w) < 32:
        return base_dark, {"enabled": False, "reason": "too_few_tiles"}
    if np.ptp(base_dark) > 0:
        # A measured detector map already contains the stationary structure.
        # Fitting the raw overlaps again would subtract its contrast twice.
        return base_dark, {"enabled": False, "reason": "calibrated_dark_map"}

    ds_h, ds_w = min(h, 192), min(w, 192)
    stack = np.stack([cv2.resize(p, (ds_w, ds_h), interpolation=cv2.INTER_AREA) for p in planes], axis=0)
    p15_ds = np.percentile(stack, 15.0, axis=0).astype(np.float32)
    sigma_ds = max(1.5, float(min(ds_h, ds_w)) / 64.0)
    smooth_ds = gaussian_filter(p15_ds, sigma=sigma_ds, mode="nearest").astype(np.float32)
    p15_full = (
        cv2.resize(smooth_ds, (w, h), interpolation=cv2.INTER_CUBIC) if (ds_h != h or ds_w != w) else smooth_ds
    )
    cand_full = (p15_full - float(np.mean(p15_full))).astype(np.float32)
    cand_full_std = float(np.std(cand_full))
    if not np.isfinite(cand_full_std) or cand_full_std <= 1e-6:
        return base_dark, {"enabled": False, "reason": "flat_candidate"}

    poly_ds = _stationary_contrast_field(smooth_ds, pos_yx, (h, w))
    cand_poly: np.ndarray | None = None
    if poly_ds is not None:
        poly_full = cv2.resize(poly_ds, (w, h), interpolation=cv2.INTER_CUBIC) if (ds_h != h or ds_w != w) else poly_ds
        poly_zm = (poly_full - float(np.mean(poly_full))).astype(np.float32)
        if np.isfinite(float(np.std(poly_zm))) and float(np.std(poly_zm)) > 1e-6:
            cand_poly = poly_zm

    rows_coords: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rows_pair_ij: list[tuple[int, int]] = []
    rows_vi: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    rows_p: list[np.ndarray] = []
    pid = 0
    for i in range(n_tiles):
        ti_raw = raw_planes[i]
        for j in range(i + 1, n_tiles):
            dy = float(pos_yx[j, 0] - pos_yx[i, 0])
            dx = float(pos_yx[j, 1] - pos_yx[i, 1])
            oy0, oy1 = max(0, int(np.ceil(dy))), min(h, int(np.floor(h + dy)))
            ox0, ox1 = max(0, int(np.ceil(dx))), min(w, int(np.floor(w + dx)))
            if min(oy1 - oy0, ox1 - ox0) < 12 or (oy1 - oy0) * (ox1 - ox0) < int(0.03 * h * w):
                continue
            sy = max(1, (oy1 - oy0) // 32)
            sx = max(1, (ox1 - ox0) // 32)
            gi, gj = np.meshgrid(
                np.arange(oy0, oy1, sy, dtype=np.float64), np.arange(ox0, ox1, sx, dtype=np.float64), indexing="ij"
            )
            yj, xj = gi - dy, gj - dx
            vi = map_coordinates(ti_raw, [gi, gj], order=1, mode="nearest")
            vj = map_coordinates(raw_planes[j], [yj, xj], order=1, mode="nearest")
            diff = (vi - vj).ravel()
            fin = np.isfinite(diff)
            if int(np.count_nonzero(fin)) < 24:
                continue
            gi_f, gj_f, yj_f, xj_f = gi.ravel()[fin], gj.ravel()[fin], yj.ravel()[fin], xj.ravel()[fin]
            yv = diff[fin].astype(np.float64)
            rows_coords.append((gi_f, gj_f, yj_f, xj_f))
            rows_pair_ij.append((i, j))
            rows_vi.append(vi.ravel()[fin])
            rows_y.append(yv - float(np.mean(yv)))
            rows_p.append(np.full(yv.size, pid, dtype=np.int32))
            pid += 1

    if pid < 4:
        return base_dark, {"enabled": False, "reason": "insufficient_overlaps", "overlap_pairs": int(pid)}

    y_raw = np.concatenate(rows_y)
    p_all = np.concatenate(rows_p)
    counts = np.bincount(p_all)

    def _center_p(vec: np.ndarray) -> np.ndarray:
        return vec - (np.bincount(p_all, weights=vec) / counts)[p_all]

    def _sample_diff(field_2d: np.ndarray, ddy: float = 0.0, ddx: float = 0.0) -> np.ndarray:
        return _center_p(
            np.concatenate(
                [
                    map_coordinates(field_2d, [gi_f, gj_f], order=1, mode="nearest")
                    - map_coordinates(field_2d, [yj_f + ddy, xj_f + ddx], order=1, mode="nearest")
                    for gi_f, gj_f, yj_f, xj_f in rows_coords
                ]
            ).astype(np.float64)
        )

    yp_shifted: list[np.ndarray] | None = None

    def _get_yp_shifted() -> list[np.ndarray]:
        nonlocal yp_shifted
        if yp_shifted is None:
            yp_shifted = [
                _center_p(
                    np.concatenate(
                        [
                            vi_p - map_coordinates(planes[j_idx], [yj_f + ddy, xj_f + ddx], order=1, mode="nearest")
                            for (_, j_idx), vi_p, (_, _, yj_f, xj_f) in zip(
                                rows_pair_ij, rows_vi, rows_coords, strict=True
                            )
                        ]
                    ).astype(np.float64)
                )
                for ddy, ddx in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
            ]
        return yp_shifted

    def _validate_candidate(
        cand_map: np.ndarray,
        target_y: np.ndarray,
        *,
        min_obs: float,
        min_cv_gain: float,
        min_full_gain: float,
        base_field: np.ndarray | None = None,
    ) -> tuple[bool, float, np.ndarray, dict[str, Any]]:
        c_std = float(np.std(cand_map))
        if not np.isfinite(c_std) or c_std <= 1e-6:
            return False, 0.0, np.zeros_like(target_y), {"reason": "flat_candidate"}
        x_vec = _sample_diff(cand_map)
        obs_ratio = float(np.std(x_vec) / max(c_std, 1e-12))
        if obs_ratio < min_obs:
            return False, 0.0, x_vec, {"reason": "low_obs_ratio", "obs_ratio": round(obs_ratio, 4)}

        delta = 1.5 * (1.4826 * float(np.median(np.abs(target_y - float(np.median(target_y))))) + 1e-6)

        def _huber(r: np.ndarray) -> float:
            a = np.abs(r)
            return float(np.mean(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

        l0 = _huber(target_y)
        if not np.isfinite(l0) or l0 <= 1e-18:
            return False, 0.0, x_vec, {"reason": "no_overlap_residual"}

        fold_stats: list[list[float]] = []
        for fold in (0, 1):
            tr = (p_all % 2) == fold
            va = ~tr
            den_tr = float(x_vec[tr] @ x_vec[tr])
            if den_tr <= 1e-24:
                return False, 0.0, x_vec, {"reason": "degenerate_fold"}
            af = float((x_vec[tr] @ target_y[tr]) / den_tr)
            l_va0 = _huber(target_y[va])
            gf = 1.0 - _huber(target_y[va] - af * x_vec[va]) / max(l_va0, 1e-24)
            fold_stats.append([round(af, 4), round(100.0 * gf, 2)])
            if not (0.25 <= af <= 1.35) or gf < min_cv_gain:
                return False, 0.0, x_vec, {
                    "reason": "failed_heldout_cv",
                    "obs_ratio": round(obs_ratio, 4),
                    "folds": fold_stats,
                }

        w_irls = np.ones_like(target_y)
        alpha = 0.0
        for _ in range(6):
            den = float(np.sum(w_irls * x_vec * x_vec))
            if den <= 1e-18:
                alpha = 0.0
                break
            alpha = float(np.clip(float(np.sum(w_irls * x_vec * target_y)) / den, 0.0, 1.3))
            r_cur = target_y - alpha * x_vec
            mad = 1.4826 * float(np.median(np.abs(r_cur - float(np.median(r_cur))))) + 1e-6
            w_irls = np.minimum(1.0, 1.35 * mad / np.maximum(np.abs(r_cur), 1e-9))

        gain_all = 1.0 - _huber(target_y - alpha * x_vec) / max(l0, 1e-24)
        if not (0.30 <= alpha <= 1.30) or gain_all < min_full_gain:
            return False, 0.0, x_vec, {
                "reason": "weak_gain",
                "alpha": round(alpha, 4),
                "gain_pct": round(100.0 * gain_all, 2),
            }

        a0 = float((x_vec @ target_y) / max(float(x_vec @ x_vec), 1e-24))
        if a0 <= 0.0:
            return False, 0.0, x_vec, {"reason": "nonpositive_ls"}
        min_stab = 1.0
        y_shifts = _get_yp_shifted()
        for (ddy, ddx), yp_base in zip(((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)), y_shifts, strict=True):
            xp = _sample_diff(cand_map, ddy, ddx)
            yp = yp_base if base_field is None else (yp_base - _sample_diff(base_field, ddy, ddx))
            dp = float(xp @ xp)
            if dp <= 1e-24:
                return False, 0.0, x_vec, {"reason": "degenerate_perturbation"}
            ap = float((xp @ yp) / dp)
            min_stab = min(min_stab, ap / a0)
        if min_stab < 0.50:
            return False, 0.0, x_vec, {
                "reason": "unstable_under_pose_perturbation",
                "stability": round(min_stab, 4),
            }
        return True, alpha, x_vec, {
            "alpha": round(alpha, 4),
            "obs_ratio": round(obs_ratio, 4),
            "gain_pct": round(100.0 * gain_all, 2),
            "stability": round(min_stab, 4),
            "folds": fold_stats,
        }

    # 第一级：严格在重叠差分空间可辨识的光滑多项式分量（对任意周期纹理 + 逐视野基座偏移天然免疫）
    delta_2d: np.ndarray | None = None
    best_stats: dict[str, Any] = {"reason": "no_identifiable_candidate"}
    residual_accepted = False
    model_used = "none"

    if cand_poly is not None:
        ok_p, alpha_p, x_poly, stats_p = _validate_candidate(
            cand_poly, y_raw, min_obs=0.20, min_cv_gain=0.03, min_full_gain=0.05
        )
        best_stats = stats_p
        if ok_p:
            delta_poly = (np.float32(alpha_p) * cand_poly).astype(np.float32)
            delta_2d = delta_poly
            model_used = "poly_diff"
            # 第二级：仅对超出多项式子空间的非多项式残余独立检验可观测率与留出增量，阻断同周期纹理零空间泄漏
            cand_resid = (cand_full - delta_poly).astype(np.float32)
            cand_resid -= float(np.mean(cand_resid))
            y_rem = y_raw - alpha_p * x_poly
            ok_r, alpha_r, _, stats_r = _validate_candidate(
                cand_resid,
                y_rem,
                min_obs=0.35,
                min_cv_gain=0.05,
                min_full_gain=0.05,
                base_field=delta_poly,
            )
            if ok_r:
                delta_2d = (delta_poly + np.float32(alpha_r) * cand_resid).astype(np.float32)
                residual_accepted = True
                model_used = "poly_plus_residual"
                best_stats["residual_alpha"] = stats_r["alpha"]
                best_stats["residual_obs_ratio"] = stats_r["obs_ratio"]
                best_stats["residual_gain_pct"] = stats_r["gain_pct"]

    if delta_2d is None:
        # 多项式未能解释（如高度局域化的非多项式光斑）时，先扣除逐视野中位数再检查跨视野变化，
        # 彻底防止“周期样本 + 逐视野基座漂移”绕过非参数分支。
        tile_meds_ds = np.median(stack, axis=(1, 2), keepdims=True)
        centered_stack = stack - tile_meds_ds
        spread_c = np.percentile(centered_stack, 85.0, axis=0) - np.percentile(centered_stack, 15.0, axis=0)
        if float(np.percentile(spread_c, 90.0)) < 1.5 * float(np.std(smooth_ds)):
            return base_dark, {"enabled": False, "reason": "unobservable_stationary_field", **best_stats}
        ok_f, alpha_f, _, stats_f = _validate_candidate(
            cand_full, y_raw, min_obs=0.35, min_cv_gain=0.04, min_full_gain=0.05
        )
        if not ok_f:
            return base_dark, {"enabled": False, **stats_f}
        delta_2d = (np.float32(alpha_f) * cand_full).astype(np.float32)
        best_stats = stats_f
        model_used = "nonparametric"

    delta_floor = float(np.percentile(delta_2d, 1.0))
    stray_nonneg = np.maximum(delta_2d - np.float32(delta_floor), 0.0).astype(np.float32)

    # 仅在未提供人工标定暗场且去杂散光后的干净堆栈确实存在独立空白背景视野时，
    # 才重算径向暗底（修复强偏心杂散光导致阶段 1 径向外推严重低估的问题，同时绝不误扣致密组织 DC）。
    eff_base = base_dark
    if not dark_is_calibrated:
        stray_ds = (
            cv2.resize(stray_nonneg, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            if (ds_h != h or ds_w != w)
            else stray_nonneg
        )
        clean_stack = np.maximum(stack - stray_ds[None, :, :], 0.0).astype(np.float32)
        if _has_independent_empty_tile_floor(clean_stack):
            re_pedestal = _estimate_pedestal_from_radial_floor(
                clean_stack, dark_quantile=3.0, require_empty_tile_when_flat=True
            )
            if re_pedestal > float(np.mean(base_dark)):
                eff_base = np.full((h, w), re_pedestal, dtype=np.float32)

    base_scalar = float(np.mean(eff_base))
    dark_2d = (eff_base + stray_nonneg).astype(np.float32)
    return dark_2d, {
        "enabled": True,
        "model": model_used,
        "residual_accepted": residual_accepted,
        "pedestal": base_scalar,
        **best_stats,
        "ptp_counts": round(float(np.ptp(dark_2d)), 3),
    }


def estimate_vignetting_from_overlaps(
    tiles: list[np.ndarray] | np.ndarray,
    positions_yx: np.ndarray,
    *,
    dark_offset: np.ndarray | None = None,
    mode: str = "ellipsoidal",
    modality: str = "fluorescence",
    normalization: str = "peak",
    bounds: tuple[float, float] = (0.35, 1.25),
    include_linear_tilt: bool = False,
    tile_indices: Sequence[int] | np.ndarray | None = None,
    dark_is_calibrated: bool = False,
) -> VignettingProfile:
    """阶段 3.5 重叠区对数比值暗角精确求解器（完全消除生物样本宏观亮度与占据率偏差）。

    在已配准的任意相邻重叠区中，同一物理点 p 处的未知样本荧光 F(p) 在两视野比值中严格相消：
        log I_i(p) - log I_j(p) = d_ij + [Phi(u_i, v_i) - Phi(u_j, v_j)] @ c
    1. 偶对称项 [r^2, u^2-v^2, 2uv, r^4] 通过逐对加权 Schur 中心化消去曝光差 d_ij 后以 Huber IRLS 求解，
       对任意逐视野随机曝光跳变完全免疫。
    2. 当 `include_linear_tilt=True` 且横/纵向重叠边数量充足（>= 4 对）时，在去除偶对称暗角后的
       每对中位数残差上采用经验贝叶斯收缩估计光学光源偏心斜坡 (c_u, c_v)：系统性宽场灯源倾斜
       跨所有边同号一致被完整保留，而随机逐视野曝光涨落自动收缩至 0。
    """
    raw_planes = [_project_lateral(t, preserve_nonfinite=True) for t in tiles]
    planes = [_fill_nonfinite_with_median(p) for p in raw_planes]
    n_tiles = len(planes)
    h, w = planes[0].shape
    lo_bound, hi_bound = float(bounds[0]), float(bounds[1])
    pos = np.asarray(positions_yx, dtype=np.float64)
    if pos.shape[1] == 3:
        pos = pos[:, 1:3]

    orig_idx = (
        np.arange(n_tiles, dtype=np.int64)
        if tile_indices is None
        else np.asarray(tile_indices, dtype=np.int64).ravel()
    )
    if orig_idx.size != n_tiles:
        raise ValueError(f"tile_indices 长度 {orig_idx.size} 与视野数 {n_tiles} 不一致")

    df = np.zeros((h, w), dtype=np.float32) if dark_offset is None else np.asarray(dark_offset, dtype=np.float32)
    stray_2d_info: dict[str, Any] = {"enabled": False, "reason": "not_applicable"}
    if modality == MODALITY_FLUORESCENCE and n_tiles >= 12:
        auto_cal = bool(
            dark_offset is not None
            and float(np.mean(df)) > 0.0
            and not _has_independent_empty_tile_floor(np.stack(planes, axis=0))
        )
        df, stray_2d_info = _estimate_stationary_2d_dark_stray(
            raw_planes, planes, pos, df, dark_is_calibrated=(dark_is_calibrated or auto_cal)
        )
    net_planes = [np.maximum(p - df, 0.0).astype(np.float32) for p in planes]

    yc, xc = 0.5 * (h - 1.0), 0.5 * (w - 1.0)
    rad = max(float(np.hypot(yc, xc)), 1.0)
    is_circular = mode == "circular"

    def _feat(y: np.ndarray, x: np.ndarray, use_r4: bool) -> np.ndarray:
        u = (y - yc) / rad
        v = (x - xc) / rad
        r2 = u * u + v * v
        if is_circular:
            return np.column_stack([r2, r2 * r2]) if use_r4 else r2[:, None]
        if use_r4:
            return np.column_stack([r2, u * u - v * v, 2.0 * u * v, r2 * r2])
        return np.column_stack([r2, u * u - v * v, 2.0 * u * v])

    rows_coords: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rows_y: list[np.ndarray] = []
    rows_pair: list[np.ndarray] = []
    pair_deltas: list[tuple[float, float, int]] = []
    pair_idx = 0

    for i in range(n_tiles):
        ti = net_planes[i]
        thr_i = max(float(np.percentile(ti, 80.0)) * 0.35, 3.0 if float(ti.max()) > 20.0 else 1e-4)
        for j in range(i + 1, n_tiles):
            dy = float(pos[j, 0] - pos[i, 0])
            dx = float(pos[j, 1] - pos[i, 1])
            oy0, oy1 = max(0, int(np.ceil(dy))), min(h, int(np.floor(h + dy)))
            ox0, ox1 = max(0, int(np.ceil(dx))), min(w, int(np.floor(w + dx)))
            if (oy1 - oy0) < 12 or (ox1 - ox0) < 12 or (oy1 - oy0) * (ox1 - ox0) < int(0.03 * h * w):
                continue
            tj = net_planes[j]
            thr_j = max(float(np.percentile(tj, 80.0)) * 0.35, 3.0 if float(tj.max()) > 20.0 else 1e-4)
            sy = max(1, (oy1 - oy0) // 64)
            sx = max(1, (ox1 - ox0) // 64)
            yi = np.arange(oy0, oy1, sy, dtype=np.float64)
            xi = np.arange(ox0, ox1, sx, dtype=np.float64)
            gi, gj = np.meshgrid(yi, xi, indexing="ij")
            yj, xj = gi - dy, gj - dx
            vi = map_coordinates(ti, [gi, gj], order=1, mode="nearest")
            vj = map_coordinates(tj, [yj, xj], order=1, mode="nearest")
            fg = (vi > thr_i) & (vj > thr_j)
            if int(fg.sum()) < 30:
                continue
            rows_coords.append((gi[fg], gj[fg], yj[fg], xj[fg]))
            rows_y.append(np.log(vi[fg] / vj[fg]))
            rows_pair.append(np.full(int(fg.sum()), pair_idx, dtype=np.int32))
            pair_deltas.append((dy, dx, int(orig_idx[j] - orig_idx[i])))
            pair_idx += 1

    ones = np.ones((h, w), dtype=np.float32)
    zeros = np.zeros((h, w), dtype=np.float32)
    if pair_idx == 0:
        return VignettingProfile(
            shading=ones,
            dark_offset=df,
            additive_background=zeros,
            correction_kind="multiplicative",
            mode=f"{mode}_overlap",
            modality=modality,
            normalization=normalization,
            peak_to_corner=1.0,
            diagnostics={"source": "overlap_ratios", "overlap_pairs": 0, "sparse_dark_bg": True,
                         "stray_light_2d": stray_2d_info},
        )

    y_all = np.concatenate(rows_y)
    p_all = np.concatenate(rows_pair)
    use_r4 = bool(y_all.size >= 2000 and pair_idx >= 4)
    phi_all = np.vstack([_feat(gi, gj, use_r4) - _feat(yj, xj, use_r4) for gi, gj, yj, xj in rows_coords])

    # SVD 条件数检查：窄重叠带上 r^2 与 r^4 若高度共线，自动退化回二次偶基底以防数值振荡
    if use_r4:
        svals = np.linalg.svd(phi_all - phi_all.mean(axis=0), compute_uv=False)
        if svals[-1] < 1e-6 or (svals[0] / svals[-1]) > 25.0:
            use_r4 = False
            phi_all = np.vstack([_feat(gi, gj, False) - _feat(yj, xj, False) for gi, gj, yj, xj in rows_coords])

    n_feat = phi_all.shape[1]
    if is_circular:
        reg = np.diag([5e-3, 6e-2] if use_r4 else [5e-3])
    else:
        reg = np.diag([5e-3, 1.5e-2, 1.5e-2, 6e-2] if use_r4 else [5e-3, 1.5e-2, 1.5e-2])
    reg_scaled = reg * max(1.0, y_all.size * 5e-4)

    w_irls = np.ones(y_all.size, dtype=np.float64)
    coeffs = np.zeros(n_feat, dtype=np.float64)
    for _ in range(10):
        # 逐对进行加权 Schur 中心化，精确消去每对视野的相对曝光常数 d_ij
        phi_c = phi_all.copy()
        y_c = y_all.copy()
        for p in range(pair_idx):
            m = p_all == p
            wp = w_irls[m]
            sw = float(wp.sum())
            if sw > 1e-9:
                phi_c[m] -= (wp[:, None] * phi_all[m]).sum(axis=0) / sw
                y_c[m] -= float((wp * y_all[m]).sum()) / sw
        wx = phi_c * w_irls[:, None]
        coeffs = np.linalg.solve(phi_c.T @ wx + reg_scaled, phi_c.T @ (w_irls * y_c))
        res = np.empty_like(y_all)
        for p in range(pair_idx):
            m = p_all == p
            wp = w_irls[m]
            sw = float(wp.sum())
            diff = y_all[m] - phi_all[m] @ coeffs
            dp = float((wp * diff).sum()) / max(sw, 1e-9)
            res[m] = diff - dp
        mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826 + 1e-4
        hk = 1.35 * mad
        ar = np.abs(res)
        w_irls = np.where(ar <= hk, 1.0, hk / np.maximum(ar, 1e-8))

    # 光学正半定 Hessian 约束：限制各向异性项幅值，防止孤立细胞核重叠点诱发 45 度马鞍伪影
    if not is_circular and n_feat >= 3:
        c_r2 = float(coeffs[0])
        aniso = float(np.hypot(coeffs[1], coeffs[2]))
        max_aniso = max(0.75 * abs(c_r2), 0.03)
        if aniso > max_aniso and aniso > 1e-8:
            scale_a = max_aniso / aniso
            coeffs[1] *= scale_a
            coeffs[2] *= scale_a

    fy, fx = np.mgrid[0:64, 0:64].astype(np.float64)
    fy_full = fy * (h - 1.0) / 63.0
    fx_full = fx * (w - 1.0) / 63.0
    fu = (fy_full - yc) / rad
    fv = (fx_full - xc) / rad
    log_even64 = (_feat(fy_full.ravel(), fx_full.ravel(), use_r4) @ coeffs).reshape(64, 64)

    # 双不变量交叉验证的光源偏心线性斜坡估计（同时抵御样本宏观亮度梯度与逐视野曝光系统漂移）：
    # 1. 重叠对中位数 c_ov：样本在重叠像素严格相消（免疫脑片等宏观梯度），但可能混入单调曝光漂移；
    # 2. 块内对数中位数 c_in：每块先扣自身中位数使任意曝光系数 E_k 严格相消（免疫曝光漂移），但受宏观梯度影响；
    # 仅当两者符号一致时取幅值较小的保守交集，既拦截平坦光场+曝光漂移造假，又准确恢复真实斜光照明。
    c_u, c_v = 0.0, 0.0
    c_u_ov, c_v_ov = 0.0, 0.0
    c_u_in, c_v_in = 0.0, 0.0
    tilt_source = "disabled"
    if not is_circular:
        # 优先使用双向时序可辨识光源斜坡求解（螺旋 / 蛇形等非单调扫描自动激活，单调光栅扫描严格跳过）：
        # 按扫描时序间隔显式分离衰减与空间斜坡。
        def _bidir_tilt(fwd, bwd) -> tuple[bool, float]:
            if len(fwd) < 3 or len(bwd) < 3:
                return False, 0.0
            # r_ij / du = c_u + beta * (j-i) / du, likewise for v.
            # Solve on both time directions with equal total influence. Pure
            # temporal decay has zero intercept regardless of the two spans.
            data = np.asarray(fwd + bwd, dtype=np.float64)
            t, values = data.T
            design = np.column_stack((np.ones_like(t), t / np.max(np.abs(t))))
            balance = np.repeat([1 / len(fwd), 1 / len(bwd)], [len(fwd), len(bwd)])
            weights = balance
            for _ in range(6):
                fit_weights = weights
                gram = design.T @ (weights[:, None] * design)
                if np.linalg.cond(gram) > 1e4:
                    return True, 0.0
                beta = np.linalg.solve(gram, design.T @ (weights * values))
                residual = values - design @ beta
                mad = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-6
                weights = balance * np.minimum(1.0, 1.35 * mad / np.maximum(np.abs(residual), 1e-9))
            m = float(beta[0])
            influence = np.linalg.solve(gram, design.T)[0] * fit_weights
            se = max(mad * float(np.linalg.norm(influence)), 0.005)
            val = float(np.clip(m * m * m / (m * m + (2 * se) ** 2), -0.25, 0.25))
            return True, val if abs(val) >= 0.01 else 0.0

        cu_fwd: list[tuple[float, float]] = []
        cu_bwd: list[tuple[float, float]] = []
        cv_fwd: list[tuple[float, float]] = []
        cv_bwd: list[tuple[float, float]] = []
        cu_samples: list[float] = []
        cv_samples: list[float] = []
        for p in range(pair_idx):
            m = p_all == p
            dy_p, dx_p, span = pair_deltas[p]
            du_p = dy_p / rad
            dv_p = dx_p / rad
            pair_med = float(np.median(y_all[m] - phi_all[m] @ coeffs))
            if abs(du_p) > 1.5 * abs(dv_p) and abs(du_p) > 0.15:
                val_u = pair_med / du_p
                cu_samples.append(val_u)
                (cu_fwd if du_p > 0.0 else cu_bwd).append((span / du_p, val_u))
            elif abs(dv_p) > 1.5 * abs(du_p) and abs(dv_p) > 0.15:
                val_v = pair_med / dv_p
                cv_samples.append(val_v)
                (cv_fwd if dv_p > 0.0 else cv_bwd).append((span / dv_p, val_v))

        bidir_u, c_u_bi = _bidir_tilt(cu_fwd, cu_bwd)
        bidir_v, c_v_bi = _bidir_tilt(cv_fwd, cv_bwd)
        if bidir_u:
            c_u = c_u_bi
            c_u_ov = c_u_bi
        if bidir_v:
            c_v = c_v_bi
            c_v_ov = c_v_bi

        # 缺乏双向时序覆盖的轴（例如单调光栅扫描）仅在显式启用 include_linear_tilt 时回退双不变量法
        need_fallback_u = include_linear_tilt and not bidir_u
        need_fallback_v = include_linear_tilt and not bidir_v
        if need_fallback_u or need_fallback_v:
            if need_fallback_u and len(cu_samples) >= 4:
                arr_u = np.asarray(cu_samples, dtype=np.float64)
                mu = float(np.median(arr_u))
                mad_u = float(np.median(np.abs(arr_u - mu))) * 1.4826
                se_u = max(mad_u / np.sqrt(len(arr_u)), 0.005)
                shrink_u = (mu * mu) / (mu * mu + (2.0 * se_u) ** 2)
                c_u_ov = float(np.clip(shrink_u * mu, -0.35, 0.35))
            if need_fallback_v and len(cv_samples) >= 4:
                arr_v = np.asarray(cv_samples, dtype=np.float64)
                mv = float(np.median(arr_v))
                mad_v = float(np.median(np.abs(arr_v - mv))) * 1.4826
                se_v = max(mad_v / np.sqrt(len(arr_v)), 0.005)
                shrink_v = (mv * mv) / (mv * mv + (2.0 * se_v) ** 2)
                c_v_ov = float(np.clip(shrink_v * mv, -0.35, 0.35))

            # 计算曝光无关的块内去偶对称中位数场，并用 Huber IRLS 拟合块内线性斜率 (c_u_in, c_v_in)
            tile_meds = np.array([float(np.median(np.maximum(pl - df, 0.0))) for pl in planes], dtype=np.float64)
            fg_floor = max(float(np.percentile(tile_meds, 80.0)) * 0.05, 1e-4)
            active_floor = max(float(np.median(tile_meds)) * 0.25, fg_floor)
            norm_log_tiles: list[np.ndarray] = []
            for idx_t, pl in enumerate(planes):
                if tile_meds[idx_t] < active_floor:
                    continue
                sub_ds = cv2.resize(np.maximum(pl - df, 0.0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
                t_floor = max(float(np.percentile(sub_ds, 10.0)) * 0.2, fg_floor, 1e-5)
                log_t = np.log(np.maximum(sub_ds.astype(np.float64), t_floor)) - log_even64
                log_t -= float(np.median(log_t))
                norm_log_tiles.append(log_t)

            if len(norm_log_tiles) >= 4:
                med_log_64 = np.median(np.stack(norm_log_tiles, axis=0), axis=0)
                # 避开最外 2 像素插值边界，用稳健 Huber 回归求解块内平面斜率
                inner = slice(2, 62)
                a_mat = np.column_stack(
                    [fu[inner, inner].ravel(), fv[inner, inner].ravel(), np.ones(60 * 60, dtype=np.float64)]
                )
                b_vec = med_log_64[inner, inner].ravel()
                w_in = np.ones_like(b_vec)
                beta_in = np.zeros(3, dtype=np.float64)
                for _ in range(6):
                    beta_in = np.linalg.lstsq(a_mat * np.sqrt(w_in)[:, None], b_vec * np.sqrt(w_in), rcond=None)[0]
                    r_in = b_vec - a_mat @ beta_in
                    mad_in = float(np.median(np.abs(r_in - np.median(r_in)))) * 1.4826 + 1e-4
                    hk_in = 1.35 * mad_in
                    w_in = np.where(np.abs(r_in) <= hk_in, 1.0, hk_in / np.maximum(np.abs(r_in), 1e-8))
                c_u_in = float(np.clip(beta_in[0], -0.35, 0.35))
                c_v_in = float(np.clip(beta_in[1], -0.35, 0.35))

            if need_fallback_u and c_u_ov * c_u_in > 0.0:
                c_u = float(np.sign(c_u_ov) * min(abs(c_u_ov), abs(c_u_in)))
                tilt_source = "dual_invariant"
            if need_fallback_v and c_v_ov * c_v_in > 0.0:
                c_v = float(np.sign(c_v_ov) * min(abs(c_v_ov), abs(c_v_in)))
                tilt_source = "dual_invariant"

        # A fallback on the other axis must not hide a bidirectional fit.
        if (bidir_u and c_u != 0.0) or (bidir_v and c_v != 0.0):
            tilt_source = "bidirectional_temporal"

    log_s64 = log_even64 + c_u * fu + c_v * fv
    s64 = np.exp(np.clip(log_s64 - float(log_s64.max()), -2.0, 0.5)).astype(np.float32)
    raw_shading = cv2.resize(s64, (w, h), interpolation=cv2.INTER_CUBIC)
    ref = max(float(np.max(raw_shading) if normalization == "peak" else np.mean(raw_shading)), 1e-6)
    shading = np.clip(raw_shading / ref, lo_bound, hi_bound).astype(np.float32)
    if normalization == "mean":
        shading = np.clip(shading / max(float(np.mean(shading)), 1e-6), lo_bound, hi_bound).astype(np.float32)

    return VignettingProfile(
        shading=shading,
        dark_offset=df,
        additive_background=zeros,
        correction_kind="multiplicative",
        mode=f"{mode}_overlap",
        modality=modality,
        normalization=normalization,
        peak_to_corner=_peak_to_corner(shading),
        diagnostics={
            "source": "overlap_ratios",
            "sparse_dark_bg": not include_linear_tilt,
            "overlap_pairs": int(pair_idx),
            "overlap_fg_pixels": int(y_all.size),
            "used_quartic": bool(use_r4),
            "dark_scalar": float(np.mean(df)),
            "linear_tilt_uv": [float(c_u), float(c_v)],
            "linear_tilt_source": tilt_source,
            "linear_tilt_overlap_uv": [float(c_u_ov), float(c_v_ov)],
            "linear_tilt_intratile_uv": [float(c_u_in), float(c_v_in)],
            "stray_light_2d": stray_2d_info,
            "poly_coeffs": [float(c) for c in coeffs],
        },
    )


def _bowl_surface(hw: tuple[int, int], coeffs: np.ndarray) -> np.ndarray:
    """在实际像元中心求值，避免把小网格的边界外推误差带到窄重叠。"""
    h, w = hw
    u = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    v = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    a, b, c, d = np.asarray(coeffs, dtype=np.float32)
    field = a * u * u + b * v * v + c * u * v
    if d:
        aspect = (h - 1) ** 2 / ((h - 1) ** 2 + (w - 1) ** 2)
        field += d * (aspect * u * u + (1 - aspect) * v * v) ** 2
    field -= field.mean(dtype=np.float64)
    return field


def estimate_additive_bowl_from_overlaps(
    tiles: list[np.ndarray] | np.ndarray,
    positions_yx: np.ndarray,
    *,
    modality: str = "quantitative_phase",
    normalization: str = "mean",
) -> VignettingProfile:
    """显式坐标的定量相位重叠估计。只校正可观测曲率和经独立边验证的增量。"""
    return _fit_overlap_bowl(tiles, positions_yx, modality=modality, normalization=normalization)


def _fit_overlap_bowl(
    tiles: list[np.ndarray] | np.ndarray,
    positions_yx: np.ndarray,
    *,
    modality: str = "quantitative_phase",
    normalization: str = "mean",
    pose_radius: float = 0.25,
    valid_tiles: np.ndarray | None = None,
) -> VignettingProfile:
    h, w = tiles[0].shape[-2:]
    pos = np.asarray(positions_yx, dtype=np.float64)[:, -2:]
    order = np.lexsort((pos[:, 1], pos[:, 0]))
    if valid_tiles is not None:
        order = order[np.asarray(valid_tiles, dtype=bool)[order]]
    pos = pos[order]
    raw_planes = [_project_lateral(tiles[k], preserve_nonfinite=True) for k in order]
    planes = [_fill_nonfinite_with_median(p) for p in raw_planes]
    n_tiles = len(planes)
    zeros = np.zeros((h, w), dtype=np.float32)
    diag = {"source": "overlap_differences", "bowl_ptp": 0.0, "pose_radius_px": pose_radius}

    def _profile(field: np.ndarray = zeros, reason: str | None = None) -> VignettingProfile:
        if reason:
            diag["rejected_reason"] = reason
        diag.update(bowl_ptp=float(np.ptp(field)), bowl_std=float(np.std(field)))
        return VignettingProfile(
            shading=np.ones_like(zeros),
            dark_offset=zeros,
            additive_background=field,
            correction_kind="additive",
            modality=modality,
            normalization=normalization,
            peak_to_corner=1.0,
            mode=(
                "additive_centrosymmetric_median_calibrated"
                if "alpha_calibrated" in diag
                else "additive_polynomial_overlap"
            ),
            diagnostics=diag,
        )

    # 独立的 y²、x² 基底。在单行或单列扫描中，未观测轴对应精确零列。
    aspect = (h - 1) ** 2 / ((h - 1) ** 2 + (w - 1) ** 2)

    def _feat(y, x):
        u, v = 2 * y / (h - 1) - 1, 2 * x / (w - 1) - 1
        return np.column_stack([u * u, v * v, u * v, (aspect * u * u + (1 - aspect) * v * v) ** 2])

    rows_coords: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rows_pair_ij: list[tuple[int, int]] = []
    rows_vi: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    rows_pair: list[np.ndarray] = []
    pair_idx = 0

    for i in range(n_tiles):
        ti_raw = raw_planes[i]
        for j in range(i + 1, n_tiles):
            dy = float(pos[j, 0] - pos[i, 0])
            dx = float(pos[j, 1] - pos[i, 1])
            oy0, oy1 = max(0, int(np.ceil(dy))), min(h, int(np.floor(h + dy)))
            ox0, ox1 = max(0, int(np.ceil(dx))), min(w, int(np.floor(w + dx)))
            if min(oy1 - oy0, ox1 - ox0) < 8 or (oy1 - oy0) * (ox1 - ox0) < max(32, int(0.02 * h * w)):
                continue
            tj_raw = raw_planes[j]
            sy = max(1, (oy1 - oy0) // 48)
            sx = max(1, (ox1 - ox0) // 48)
            yi = np.arange(oy0, oy1, sy, dtype=np.float64)
            xi = np.arange(ox0, ox1, sx, dtype=np.float64)
            gi, gj = np.meshgrid(yi, xi, indexing="ij")
            yj, xj = gi - dy, gj - dx
            vi = map_coordinates(ti_raw, [gi, gj], order=1, mode="nearest")
            vj = map_coordinates(tj_raw, [yj, xj], order=1, mode="nearest")
            diff_full = (vi - vj).ravel()
            fin_mask = np.isfinite(diff_full)
            if int(np.count_nonzero(fin_mask)) < 32:
                continue
            rows_coords.append((gi.ravel()[fin_mask], gj.ravel()[fin_mask], yj.ravel()[fin_mask], xj.ravel()[fin_mask]))
            rows_pair_ij.append((i, j))
            rows_vi.append(vi.ravel()[fin_mask])
            rows_y.append(diff_full[fin_mask])
            rows_pair.append(np.full(int(np.count_nonzero(fin_mask)), pair_idx, dtype=np.int32))
            pair_idx += 1

    diag["overlap_pairs"] = pair_idx
    if not pair_idx:
        return _profile(reason="no_overlaps")
    p_all = np.concatenate(rows_pair)
    y_all = np.concatenate(rows_y).astype(np.float64)
    counts = np.bincount(p_all)

    def _center(vec, weights=None):
        if weights is None:
            means = np.bincount(p_all, weights=vec) / counts
        else:
            sums = np.bincount(p_all, weights=weights)
            means = np.bincount(p_all, weights=vec * weights) / np.maximum(sums, 1e-12)
        return vec - means[p_all]

    target = _center(y_all)
    delta = 1.5 * (1.4826 * np.median(np.abs(target - np.median(target))) + 1e-7)

    def _loss(r):
        a = np.abs(r)
        return float(np.mean(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

    loss0 = _loss(target)
    diag.update(loss_zero=loss0, overlap_pixels=len(target))
    if not np.isfinite(loss0) or loss0 <= 1e-18:
        return _profile(reason="no_contrast")

    # 完整视野零均值基底的 RMS。用一维矩计算四次项的方差，避免分配全分辨率设计矩阵。
    u = np.linspace(-1.0, 1.0, h)
    v = np.linspace(-1.0, 1.0, w)
    uu, vv = aspect * u * u, (1 - aspect) * v * v
    moment2 = np.mean(uu**2) + 2 * np.mean(uu) * np.mean(vv) + np.mean(vv**2)
    moment4 = sum(c * np.mean(uu**k) * np.mean(vv ** (4 - k)) for k, c in enumerate((1, 4, 6, 4, 1)))
    scale = np.array(
        [
            np.std(u * u),
            np.std(v * v),
            np.sqrt(np.mean(u * u) * np.mean(v * v)),
            np.sqrt(max(0.0, moment4 - moment2**2)),
        ]
    )
    phi = np.vstack([_feat(i, j) - _feat(y, x) for i, j, y, x in rows_coords])
    centered = np.column_stack([_center(col) for col in phi.T])
    normalized = centered / np.maximum(scale, 1e-12)
    quartic = target.size >= 1500 and pair_idx >= 3
    if quartic:
        s = np.linalg.svd(normalized, compute_uv=False)
        # 列按整视野 RMS 归一化后，窄重叠（<=15%）的 r⁴ 与 u²/v² 强共线（cond ≈ 16~24），
        # 仅在有效重叠 >= ~17%（cond <= 14）时才启用四次项，避免窄重叠微弱噪声被外推成 ~1 mRIU 假枕状碗面。
        quartic = bool(s[-1] > 1e-6 and s[0] <= 14.0 * s[-1])
    n = 4 if quartic else 3
    _, singular, vt = np.linalg.svd(normalized[:, :n], full_matrices=False)
    keep = singular >= max(1e-8, singular[0] / 100)
    diag.update(used_quartic=quartic, rank=int(keep.sum()))
    if not keep.any():
        return _profile(reason="rank_zero")
    basis = np.zeros((4, int(keep.sum())))
    basis[:n] = vt[keep].T / scale[:n, None]
    design = phi @ basis

    def _robust_fit(matrix, obs):
        weights = np.ones_like(obs)
        for _ in range(6):
            mat = np.column_stack([_center(col, weights) for col in matrix.T])
            rhs = _center(obs, weights)
            # 仅在保留的奇异子空间中重加权。每次都按重叠对消去基线。
            gram = mat.T @ (weights[:, None] * mat)
            beta = np.linalg.lstsq(gram, mat.T @ (weights * rhs), rcond=1e-10)[0]
            residual = rhs - mat @ beta
            mad = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-7
            weights = np.minimum(1.0, 1.35 * mad / np.maximum(np.abs(residual), 1e-12))
        return beta

    coeffs = basis @ _robust_fit(design, y_all)
    poly = _bowl_surface((h, w), coeffs)
    poly_res = target - centered @ coeffs
    loss_poly = _loss(poly_res)
    diag.update(loss_poly=loss_poly, poly_coeffs=coeffs.tolist())

    def _difference(field, dy=0.0, dx=0.0):
        return _center(
            np.concatenate(
                [
                    map_coordinates(field, [i, j], order=1, mode="nearest")
                    - map_coordinates(field, [y + dy, x + dx], order=1, mode="nearest")
                    for i, j, y, x in rows_coords
                ]
            ).astype(np.float64)
        )

    def _identifiable(field, obs, baseline=None):
        x0 = _difference(field)
        den = x0 @ x0
        ratio = np.sqrt(den / x0.size) / max(float(np.std(field)), 1e-12)
        a0 = (x0 @ obs) / max(den, 1e-24)
        if ratio < 0.20 or a0 <= 0:
            return False, float(ratio), 0.0
        stability = 1.0
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for step in (1.0, 1.5):
                xp = _difference(field, dy * step, dx * step)
                stability = min(stability, (xp @ obs) / max(xp @ xp, 1e-24) / a0)
            if stability < 0.65:
                return False, float(ratio), float(stability)
        for dy, dx in ((pose_radius, 0), (-pose_radius, 0), (0, pose_radius), (0, -pose_radius)):
            xp = _difference(field, dy, dx)
            yp = _center(
                np.concatenate(
                    [
                        vi - map_coordinates(planes[k], [y + dy, x + dx], order=1, mode="nearest")
                        for (_, k), vi, (_, _, y, x) in zip(rows_pair_ij, rows_vi, rows_coords, strict=True)
                    ]
                ).astype(np.float64)
            )
            if baseline is not None:
                yp -= _difference(baseline, dy, dx)
            stability = min(stability, (xp @ yp) / max(xp @ xp, 1e-24) / a0)
        return stability >= 0.5, float(ratio), float(stability)

    gain_required = 0.004 if quartic else 0.05
    poly_reject: str | None = None
    poly_accepted = False
    if not np.isfinite(loss_poly) or loss_poly >= (1 - gain_required) * loss0:
        poly_reject = "no_gain" if quartic else "narrow_overlap_weak_quadratic"
    else:
        ok, obs, stab = _identifiable(poly, target)
        diag.update(obs_ratio=obs, pose_stability_ratio=stab)
        if ok:
            poly_accepted = True
        else:
            poly_reject = "unidentifiable_under_pose_perturbation"

    if poly_accepted and (n_tiles < 12 or loss_poly <= 0.01 * loss0 or keep.sum() < 3):
        return _profile(poly)
    if (not poly_accepted) and (n_tiles < 12 or keep.sum() < 3):
        return _profile(reason=poly_reject)

    # 大网格（>= 12 视野，二维重叠秩 >= 3）：构造中心反演非参数中值场。
    # - 若多项式已通过检验：仅提取多项式子空间之外的增量 R，经 2-fold 留出验证与独立可辨识检验后叠加；
    # - 若窄重叠拒绝了弱多项式外推（避免假 r²/r⁴ 枕影）：在零多项式基线上直接用 2-fold 留出验证与可辨识检验
    #   标定中心反演中值场，使 BRAIN 8×6 等真实非二次光学残差仍能恢复，而 DRG / Codex A/B 严格归零。
    ds_h, ds_w = min(h, 128), min(w, 128)
    stack = np.stack([cv2.resize(p - np.median(p), (ds_w, ds_h), interpolation=cv2.INTER_AREA) for p in planes])
    med = np.median(stack, axis=0)
    even = gaussian_filter(0.5 * (med + med[::-1, ::-1]), sigma=max(1.5, min(ds_h, ds_w) / 42), mode="nearest")

    if not poly_accepted:
        med_full = cv2.resize((even - even.mean()).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        med_full -= med_full.mean()
        dm = _difference(med_full)
        obs_m = float(np.std(dm) / max(float(np.std(med_full)), 1e-12))
        diag["median_obs_ratio"] = obs_m
        if obs_m < 0.20:
            return _profile(reason=poly_reject)
        for fold in (0, 1):
            train = (p_all % 2) == fold
            val = ~train
            den_tr = float(dm[train] @ dm[train])
            if den_tr <= 1e-24:
                return _profile(reason=poly_reject)
            af = float((dm[train] @ target[train]) / den_tr)
            if not 0.15 <= af <= 1.5 or _loss(target[val] - af * dm[val]) >= 0.996 * _loss(target[val]):
                return _profile(reason=poly_reject)
        alpha_m = float(_robust_fit(dm[:, None], y_all)[0])
        if not 0.15 <= alpha_m <= 1.5 or _loss(target - alpha_m * dm) >= 0.996 * loss0:
            return _profile(reason=poly_reject)
        ok_m, obs_m2, stab_m = _identifiable(med_full, target)
        if not ok_m:
            return _profile(reason=poly_reject)
        diag.update(
            alpha_calibrated=alpha_m,
            source="centrosymmetric_median_overlap_calibrated",
            obs_ratio=obs_m2,
            pose_stability_ratio=stab_m,
            poly_coeffs=[0.0, 0.0, 0.0, 0.0],
        )
        return _profile((np.float32(alpha_m) * med_full).astype(np.float32))

    gy, gx = np.meshgrid(np.linspace(0, h - 1, ds_h), np.linspace(0, w - 1, ds_w), indexing="ij")
    span = _feat(gy.ravel(), gx.ravel()) @ basis
    span -= span.mean(axis=0)
    remainder = (even - even.mean()).ravel()
    remainder = remainder - span @ np.linalg.lstsq(span, remainder, rcond=None)[0]
    remainder = cv2.resize(remainder.reshape(ds_h, ds_w).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    remainder -= remainder.mean()
    dr = _difference(remainder)
    x_poly = centered @ basis
    # 增量必须提供多项式解释不了的独立信息，不能用可观测的背景给零空间纹理背书。
    orth = dr - x_poly @ np.linalg.lstsq(x_poly, dr, rcond=None)[0]
    partial = float(np.std(orth) / max(np.std(remainder), 1e-12))
    diag["increment_obs_ratio"] = partial
    if partial < 0.20:
        return _profile(poly)

    # 逐重叠对交叉验证。拟合增量时允许原多项式重新标定，避免窄边卷曲外推至中心。
    joint = np.column_stack([x_poly, dr])
    for fold in (0, 1):
        train = (p_all % 2) == fold
        val = ~train
        beta, _, rank, _ = np.linalg.lstsq(joint[train], target[train], rcond=1e-8)
        if rank < joint.shape[1] or beta[-1] <= 0:
            return _profile(poly)
        base = np.linalg.lstsq(x_poly[train], target[train], rcond=None)[0]
        before = _loss(target[val] - x_poly[val] @ base)
        if _loss(target[val] - joint[val] @ beta) >= 0.98 * before:
            return _profile(poly)
    beta = _robust_fit(joint, y_all)
    alpha = float(beta[-1])
    if not 0 < alpha <= 1.5 or _loss(target - joint @ beta) >= 0.98 * loss_poly:
        return _profile(poly)
    calibrated = basis @ beta[:-1]
    base_field = _bowl_surface((h, w), calibrated)
    ok, _, stab = _identifiable(remainder, target - centered @ calibrated, base_field)
    if not ok:
        return _profile(poly)
    diag.update(
        alpha_calibrated=alpha,
        source="centrosymmetric_median_increment",
        increment_stability=stab,
        poly_coeffs=calibrated.tolist(),
    )
    return _profile(base_field + np.float32(alpha) * remainder)


def estimate_vignetting(
    tiles: list[np.ndarray] | np.ndarray,
    *,
    mode: str = "auto",
    modality: str = "auto",
    normalization: str = "peak",
    bounds: tuple[float, float] = (0.35, 1.25),
    estimate_dark: bool = True,
    dark_quantile: float = 1.5,
    flat_field: np.ndarray | None = None,
    dark_field: np.ndarray | None = None,
) -> VignettingProfile:
    """阶段 1 主入口：按成像模态与用户输入估计（或加载手动）平场暗角与加性背景碗面。"""
    if mode not in SUPPORTED_VIGNETTING_MODES:
        raise ValueError(f"不支持的平场/暗角模式 vignetting_mode={mode!r}")
    if modality not in SUPPORTED_MODALITIES:
        raise ValueError(f"不支持的成像模态 modality={modality!r}")
    if normalization not in {"peak", "mean"}:
        raise ValueError(f"不支持的归一化方式 normalization={normalization!r}")
    lo_bound, hi_bound = float(bounds[0]), float(bounds[1])
    if not (0.05 <= lo_bound < hi_bound <= 2.5):
        raise ValueError(f"非法的暗角裁剪边界 bounds={bounds}")

    planes = [_project_lateral(t) for t in tiles]
    if not planes:
        raise ValueError("输入图块列表不能为空")
    h, w = planes[0].shape
    if any(p.shape != (h, w) for p in planes):
        raise ValueError("所有输入视野必须具有相同的横向尺寸 (Y, X)")

    detected_modality, mod_stats = detect_imaging_modality(planes) if modality == "auto" else (modality, {})
    policy = get_modality_policy(detected_modality)
    # mode="auto" 时直接查询当前模态的显式策略表，避免隐式分支散落
    resolved_mode = policy.default_vignetting_mode if mode == "auto" else mode

    ones = np.ones((h, w), dtype=np.float32)
    zeros = np.zeros((h, w), dtype=np.float32)

    # 手动模式：用户直接提供仪器采集的空场参考帧（flat_field / dark_field）
    if flat_field is not None:
        ff = _project_lateral(flat_field)
        if ff.shape != (h, w):
            ff = cv2.resize(ff, (w, h), interpolation=cv2.INTER_LINEAR)
        df = _project_lateral(dark_field) if dark_field is not None else zeros.copy()
        if df.shape != (h, w):
            df = cv2.resize(df, (w, h), interpolation=cv2.INTER_LINEAR)

        if detected_modality == MODALITY_QUANTITATIVE_PHASE or resolved_mode == "additive_polynomial":
            bowl = (ff - float(np.mean(ff))).astype(np.float32)
            return VignettingProfile(
                shading=ones,
                dark_offset=zeros,
                additive_background=bowl,
                correction_kind="additive",
                mode="manual_additive",
                modality=detected_modality,
                normalization=normalization,
                peak_to_corner=1.0,
                diagnostics={
                    "source": "manual_flat_field",
                    "bowl_ptp": float(bowl.max() - bowl.min()),
                    "modality_stats": mod_stats,
                },
            )
        net_ff = np.maximum(ff - df, 1e-5)
        ref = max(float(np.max(net_ff) if normalization == "peak" else np.mean(net_ff)), 1e-6)
        shading = np.clip(net_ff / ref, lo_bound, hi_bound).astype(np.float32)
        return VignettingProfile(
            shading=shading,
            dark_offset=df.astype(np.float32),
            additive_background=zeros,
            correction_kind="multiplicative",
            mode="manual_multiplicative",
            modality=detected_modality,
            normalization=normalization,
            peak_to_corner=_peak_to_corner(shading),
            diagnostics={
                "source": "manual_flat_field",
                "dark_scalar": float(np.mean(df)),
                "modality_stats": mod_stats,
            },
        )

    if resolved_mode == "none":
        return VignettingProfile(
            shading=ones,
            dark_offset=zeros,
            additive_background=zeros,
            correction_kind="none",
            mode="none",
            modality=detected_modality,
            normalization=normalization,
            peak_to_corner=1.0,
            diagnostics={"active_tiles": len(planes), "dark_scalar": 0.0, "modality_stats": mod_stats},
        )

    stack = np.stack(planes, axis=0)
    n_tiles = stack.shape[0]

    # 无标记定量相位/折射率分支：拟合零均值加性背景碗面
    if resolved_mode == "additive_polynomial":
        bowl, coeffs = _fit_additive_bowl(stack, (h, w))
        return VignettingProfile(
            shading=ones,
            dark_offset=zeros,
            additive_background=bowl,
            correction_kind="additive",
            mode="additive_polynomial",
            modality=detected_modality,
            normalization=normalization,
            peak_to_corner=1.0,
            diagnostics={
                "active_tiles": int(n_tiles),
                "total_tiles": int(n_tiles),
                "dark_scalar": 0.0,
                "bowl_min": float(bowl.min()),
                "bowl_max": float(bowl.max()),
                "bowl_ptp": float(bowl.max() - bowl.min()),
                "bowl_std": float(bowl.std()),
                "poly_coeffs": [float(c) for c in coeffs],
                "modality_stats": mod_stats,
            },
        )

    # 荧光与透射明场乘性照明暗角分支
    is_brightfield = detected_modality == MODALITY_BRIGHTFIELD
    if dark_field is not None:
        df = _project_lateral(dark_field)
        dark_offset = cv2.resize(df, (w, h), interpolation=cv2.INTER_LINEAR) if df.shape != (h, w) else df
        pedestal = float(np.mean(dark_offset))
    elif estimate_dark and not is_brightfield:
        pedestal = _estimate_pedestal_from_radial_floor(
            stack,
            dark_quantile=dark_quantile,
            require_empty_tile_when_flat=(n_tiles >= 12 and detected_modality == MODALITY_FLUORESCENCE),
        )
        dark_offset = np.full((h, w), pedestal, dtype=np.float32)
    else:
        pedestal = 0.0
        dark_offset = zeros.copy()

    net = np.maximum(stack - dark_offset[None, :, :], 0.0) if not is_brightfield else np.maximum(stack, 1e-5)

    # 过滤纯暗无信号视野，防止空白背景格污染平场估计
    cy0, cy1 = int(0.25 * h), max(int(0.75 * h), int(0.25 * h) + 1)
    cx0, cx1 = int(0.25 * w), max(int(0.75 * w), int(0.25 * w) + 1)
    center_crops = net[:, cy0:cy1, cx0:cx1].reshape(n_tiles, -1)
    center_med = np.median(center_crops, axis=1)
    center_p75 = np.percentile(center_crops, 75.0, axis=1)
    scales = np.where(center_med > 1e-5, center_med, center_p75)

    noise_floor = max(float(np.percentile(scales, 90.0)) * 0.04, 1e-6)
    active_idx = np.where(scales > noise_floor)[0]
    if active_idx.size == 0:
        return VignettingProfile(
            shading=ones,
            dark_offset=dark_offset,
            additive_background=zeros,
            correction_kind="multiplicative",
            mode=resolved_mode,
            modality=detected_modality,
            normalization=normalization,
            peak_to_corner=1.0,
            diagnostics={"active_tiles": 0, "dark_scalar": float(pedestal), "modality_stats": mod_stats},
        )

    active_net = net[active_idx]

    ds_h = min(h, 72)
    ds_w = min(w, 72)
    bg_stack = np.empty((active_idx.size, ds_h, ds_w), dtype=np.float32)
    sheet_ratios = np.zeros(active_idx.size, dtype=np.float32)
    floor_ratios = np.zeros(active_idx.size, dtype=np.float32)
    open_win = max(7, int(round(min(ds_h, ds_w) * 0.16)) | 1)

    for k, tile_2d in enumerate(active_net):
        resized = cv2.resize(tile_2d, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
        smoothed = gaussian_filter(resized, sigma=1.1, mode="reflect")
        if is_brightfield:
            # 透射明场中暗吸收细胞位于亮照明穹顶之下 -> 灰度闭运算提取亮背景包络
            local_bg = grey_closing(smoothed, size=(open_win, open_win), mode="reflect")
        else:
            # 宽场荧光中亮荧光细胞位于漫反射背景之上 -> 灰度开运算剥离前景突起
            local_bg = grey_opening(smoothed, size=(open_win, open_win), mode="reflect")
        local_bg = gaussian_filter(local_bg, sigma=open_win / 3.5, mode="reflect")
        c_bg = float(np.median(local_bg[ds_h // 4 : 3 * ds_h // 4, ds_w // 4 : 3 * ds_w // 4]))
        p95_sm = max(float(np.percentile(smoothed, 95.0)), 1e-6)
        p10_raw = float(np.percentile(tile_2d, 10.0))
        p95_raw = max(float(np.percentile(tile_2d, 95.0)), 1e-6)
        sheet_ratios[k] = float(c_bg / p95_sm)
        floor_ratios[k] = float(p10_raw / p95_raw)
        bg_stack[k] = local_bg / max(c_bg, 1e-6)

    sparse_dark_bg = False
    sparse_info: dict[str, Any] = {}
    if is_brightfield:
        bg_env = (
            np.percentile(bg_stack, 70.0, axis=0).astype(np.float32)
            if active_idx.size >= 5
            else np.median(bg_stack, axis=0).astype(np.float32)
        )
        envelope_ds = bg_env
        weight_ds = np.ones((ds_h, ds_w), dtype=np.float32)
        asym_sign = -1
        sheet_level = float(np.median(bg_env))
    else:
        bg_med = (
            np.percentile(bg_stack, 30.0, axis=0).astype(np.float32)
            if active_idx.size >= 5
            else np.median(bg_stack, axis=0).astype(np.float32)
        )
        c_slice = (
            slice(ds_h // 4, max(3 * ds_h // 4, ds_h // 4 + 1)),
            slice(ds_w // 4, max(3 * ds_w // 4, ds_w // 4 + 1)),
        )
        raw_sheet_ratio = float(np.median(sheet_ratios))
        raw_floor_ratio = float(np.median(floor_ratios))
        sheet_level = min(raw_sheet_ratio, raw_floor_ratio)
        # 具备连续漫反射背景（宽场荧光）时直接拟合背景包络；否则判定为暗背景稀疏荧光（共聚焦/STED）
        if raw_sheet_ratio >= 0.08 and raw_floor_ratio >= 0.06 and float(np.median(bg_med[c_slice])) > 0.20:
            envelope_ds = bg_med
            weight_ds = np.ones((ds_h, ds_w), dtype=np.float32)
            asym_sign = 1
        else:
            sparse_dark_bg = True
            shading, coeffs, sparse_info = _estimate_sparse_fg_shading(
                active_net,
                (h, w),
                basis=resolved_mode,
                normalization=normalization,
                bounds=(lo_bound, hi_bound),
            )
            return VignettingProfile(
                shading=shading,
                dark_offset=dark_offset.astype(np.float32),
                additive_background=zeros,
                correction_kind="multiplicative",
                mode=resolved_mode,
                modality=detected_modality,
                normalization=normalization,
                peak_to_corner=_peak_to_corner(shading),
                diagnostics={
                    "active_tiles": int(active_idx.size),
                    "total_tiles": int(n_tiles),
                    "dark_scalar": float(pedestal),
                    "sheet_level": float(sheet_level),
                    "sparse_dark_bg": True,
                    "poly_coeffs": [float(c) for c in coeffs],
                    "modality_stats": mod_stats,
                    **sparse_info,
                },
            )

    if resolved_mode in {"circular", "ellipsoidal", "polynomial"}:
        raw_shading, coeffs = _fit_multiplicative_polynomial(
            envelope_ds, weight_ds, (h, w), basis=resolved_mode, asymmetric_sign=asym_sign
        )
    else:
        poly_shading, coeffs = _fit_multiplicative_polynomial(
            envelope_ds, weight_ds, (h, w), basis="polynomial", asymmetric_sign=asym_sign
        )
        lp_shading = _fit_log_polar_surface(envelope_ds, weight_ds, (h, w))
        raw_shading = 0.5 * lp_shading + 0.5 * poly_shading

    ref = max(float(np.max(raw_shading) if normalization == "peak" else np.mean(raw_shading)), 1e-6)
    shading = np.clip(raw_shading / ref, lo_bound, hi_bound).astype(np.float32)
    if normalization == "mean":
        shading = np.clip(shading / max(float(np.mean(shading)), 1e-6), lo_bound, hi_bound).astype(np.float32)

    return VignettingProfile(
        shading=shading,
        dark_offset=dark_offset.astype(np.float32),
        additive_background=zeros,
        correction_kind="multiplicative",
        mode=resolved_mode,
        modality=detected_modality,
        normalization=normalization,
        peak_to_corner=_peak_to_corner(shading),
        diagnostics={
            "active_tiles": int(active_idx.size),
            "total_tiles": int(n_tiles),
            "dark_scalar": float(pedestal),
            "sheet_level": float(sheet_level),
            "sparse_dark_bg": bool(sparse_dark_bg),
            "poly_coeffs": [float(c) for c in coeffs],
            "modality_stats": mod_stats,
        },
    )


def compute_vignetting_factor(profile: VignettingProfile, eps: float = 1e-4) -> np.ndarray:
    """计算乘性照明场的倒数补偿因子 1 / S(y, x)。"""
    return (1.0 / np.maximum(profile.shading, eps)).astype(np.float32)


def apply_vignetting_correction(
    tile: np.ndarray, profile: VignettingProfile, *, inplace: bool = False
) -> np.ndarray:
    """将估计得到的乘性平场或加性背景碗面校正应用到 2D `(Y, X)` 或 3D `(Z, Y, X)` 视野。

    当 `inplace=True` 且 `tile` 为调用方独占的可写 `float32` 数组时，直接就地修改以省去整卷内存拷贝。
    """
    can_inplace = bool(
        inplace and isinstance(tile, np.ndarray) and tile.dtype == np.float32 and tile.flags.writeable
    )
    arr = tile if can_inplace else np.asarray(tile, dtype=np.float32)
    if profile.correction_kind == "none":
        return arr if can_inplace else arr.copy()
    if profile.correction_kind == "additive":
        bg = np.asarray(profile.additive_background, dtype=np.float32)
        if arr.ndim == 2:
            if can_inplace:
                if bool(np.any(bg != 0.0)):
                    arr -= bg
                return arr
            return (arr - bg).astype(np.float32)
        if arr.ndim == 3:
            if can_inplace:
                if bool(np.any(bg != 0.0)):
                    arr -= bg[None, :, :]
                return arr
            return (arr - bg[None, :, :]).astype(np.float32)
        raise ValueError(f"输入视野维度必须为 2D 或 3D，当前为 {arr.shape}")

    inv_s = compute_vignetting_factor(profile)
    if profile.modality == MODALITY_BRIGHTFIELD and float(np.max(np.abs(profile.dark_offset))) < 1e-6:
        if arr.ndim == 2:
            return (arr * inv_s).astype(np.float32)
        if arr.ndim == 3:
            return (arr * inv_s[None, :, :]).astype(np.float32)
        raise ValueError(f"输入视野维度必须为 2D 或 3D，当前为 {arr.shape}")

    if arr.ndim == 2:
        return (np.maximum(arr - profile.dark_offset, 0.0) * inv_s).astype(np.float32)
    if arr.ndim == 3:
        return (np.maximum(arr - profile.dark_offset[None, :, :], 0.0) * inv_s[None, :, :]).astype(np.float32)
    raise ValueError(f"输入视野维度必须为 2D 或 3D，当前为 {arr.shape}")
