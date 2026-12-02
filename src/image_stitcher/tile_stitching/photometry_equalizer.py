"""阶段 4：多模态全局光度与定量基线均衡模块。

根据成像物理机理自动匹配两种无偏图拉普拉斯全局均衡策略：
1. 荧光与透射明场（`multiplicative`）：对重叠区截尾均值比值求解零和对数乘性曝光增益 g_i，
   自动补偿激光功率漂移与光漂白造成的视野明暗跳变，并跳过纯黑空白视野；
2. 无标记定量相位/折射率（`additive` / `additive_per_slice`）：对重叠区逐层中位差求解
   零均值加性偏置 b_i(z)，并对三维体施加温和轴向 Z 二阶平滑正则，消除层间闪烁同时严格保持全局 RI 标尺。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from .modality import get_modality_policy
from .registration_3d import PairRegistration

SUPPORTED_PHOTOMETRY_MODES = ("auto", "multiplicative", "additive", "additive_per_slice", "none")


@dataclass(frozen=True)
class PhotometryResult:
    """全局光度/基线均衡求解结果：乘性增益向量 `gains` 与加性偏置 `offsets`（标量或逐层矩阵）。"""

    gains: np.ndarray
    offsets: np.ndarray
    mode: str
    residual_rms: float
    diagnostics: dict[str, Any]


def _lateral_mean_plane(tile: np.ndarray) -> np.ndarray:
    """提取视野的横向二维均值平面。"""
    arr = np.asarray(tile, dtype=np.float32)
    return arr.mean(axis=0, dtype=np.float32) if arr.ndim == 3 else arr


def _extract_xy_positions(positions: np.ndarray) -> np.ndarray:
    """从 `(N, 2)` 或 `(N, 3)` 坐标矩阵中统一取出横向 `(y, x)` 坐标。"""
    pos = np.asarray(positions, dtype=np.float64)
    return pos[:, 1:3] if pos.shape[1] == 3 else pos


def _solve_multiplicative_gains(
    planes: list[np.ndarray],
    pos_xy: np.ndarray,
    links: list[PairRegistration],
    *,
    reg_lambda: float = 1e-3,
    max_gain_factor: float = 2.2,
) -> PhotometryResult:
    """荧光/明场乘性对数增益全局图拉普拉斯求解器。"""
    n_tiles = len(planes)
    zeros = np.zeros(n_tiles, dtype=np.float32)
    if n_tiles <= 1:
        return PhotometryResult(
            gains=np.ones(n_tiles, dtype=np.float32),
            offsets=zeros,
            mode="multiplicative",
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    h, w = planes[0].shape
    tile_means = np.array([float(np.mean(p)) for p in planes], dtype=np.float64)
    signal_floor = max(float(np.percentile(tile_means, 85.0)) * 0.05, 1e-6)
    sat_ceiling = max(float(np.max([np.max(p) for p in planes])) * 0.995, 1e-5)

    lap = np.diag(np.full(n_tiles, reg_lambda, dtype=np.float64))
    rhs = np.zeros(n_tiles, dtype=np.float64)
    pair_records: list[tuple[int, int, float, float]] = []

    active_tile_floor = max(float(np.median(tile_means)) * 0.18, signal_floor * 2.0)
    candidate_pairs = [
        (lk.i, lk.j, max(lk.rbncc, 0.25))
        for lk in links
        if lk.valid and tile_means[lk.i] > active_tile_floor and tile_means[lk.j] > active_tile_floor
    ]

    for i, j, conf in candidate_pairs:
        rel_dy = float(pos_xy[j, 0] - pos_xy[i, 0])
        rel_dx = float(pos_xy[j, 1] - pos_xy[i, 1])

        w0_y = max(0.0, rel_dy)
        w0_x = max(0.0, rel_dx)
        w1_y = min(float(h), float(h) + rel_dy)
        w1_x = min(float(w), float(w) + rel_dx)
        ov_h = int(np.floor(w1_y - w0_y)) - 4
        ov_w = int(np.floor(w1_x - w0_x)) - 4
        if ov_h < 6 or ov_w < 6:
            continue

        stride_y = max(1, ov_h // 192)
        stride_x = max(1, ov_w // 192)
        ys = np.arange(0, ov_h, stride_y, dtype=np.float32) + (w0_y + 2.0)
        xs = np.arange(0, ov_w, stride_x, dtype=np.float32) + (w0_x + 2.0)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        vi = map_coordinates(planes[i], [yy, xx], order=1, mode="nearest")
        vj = map_coordinates(planes[j], [yy - rel_dy, xx - rel_dx], order=1, mode="nearest")

        # 剔除暗背景与过饱和像素，并对重叠强度取 10%~90% 截尾均值抵御离群亮点
        valid_px = (vi > signal_floor) & (vj > signal_floor) & (vi < sat_ceiling) & (vj < sat_ceiling)
        if int(np.sum(valid_px)) < 24:
            continue

        vi_sel = vi[valid_px].astype(np.float64)
        vj_sel = vj[valid_px].astype(np.float64)
        q_lo_i, q_hi_i = np.percentile(vi_sel, [10.0, 90.0])
        q_lo_j, q_hi_j = np.percentile(vj_sel, [10.0, 90.0])
        trim = (vi_sel >= q_lo_i) & (vi_sel <= q_hi_i) & (vj_sel >= q_lo_j) & (vj_sel <= q_hi_j)
        if int(np.sum(trim)) >= 16:
            mean_i = float(np.mean(vi_sel[trim]))
            mean_j = float(np.mean(vj_sel[trim]))
        else:
            mean_i = float(np.mean(vi_sel))
            mean_j = float(np.mean(vj_sel))

        if mean_i <= signal_floor or mean_j <= signal_floor:
            continue

        log_ratio = float(np.clip(np.log(mean_j / mean_i), -1.2, 1.2))
        frac = float(np.sum(valid_px)) / float(vi.size)
        weight = float(conf) * (0.25 + 0.75 * frac)

        lap[i, i] += weight
        lap[j, j] += weight
        lap[i, j] -= weight
        lap[j, i] -= weight
        rhs[i] += weight * log_ratio
        rhs[j] -= weight * log_ratio
        pair_records.append((i, j, log_ratio, weight))

    if not pair_records:
        return PhotometryResult(
            gains=np.ones(n_tiles, dtype=np.float32),
            offsets=zeros,
            mode="multiplicative",
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    alpha = np.linalg.solve(lap, rhs)
    # 约束有效视野的对数增益均值为 0，确保整体几何亮度标尺恒定
    active_tiles = np.unique([idx for rec in pair_records for idx in (rec[0], rec[1])])
    if active_tiles.size > 0:
        alpha[active_tiles] -= float(np.mean(alpha[active_tiles]))

    log_cap = float(np.log(max(max_gain_factor, 1.05)))
    alpha = np.clip(alpha, -log_cap, log_cap)
    gains = np.exp(alpha).astype(np.float32)
    residuals = [alpha[i] - alpha[j] - r for (i, j, r, _) in pair_records]
    rms = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.0

    return PhotometryResult(
        gains=gains,
        offsets=zeros,
        mode="multiplicative",
        residual_rms=rms,
        diagnostics={
            "active_photometric_pairs": len(pair_records),
            "min_gain": float(np.min(gains)),
            "max_gain": float(np.max(gains)),
        },
    )


def _solve_additive_offsets(
    tiles: list[np.ndarray],
    pos_xy: np.ndarray,
    links: list[PairRegistration],
    *,
    per_slice: bool = False,
    reg_lambda: float = 1e-3,
    z_smooth_lambda: float = 0.25,
) -> PhotometryResult:
    """无标记定量相位/折射率加性基线均衡器：求解 b_i - b_j = median(T_j - T_i) 并沿 Z 轴平滑。"""
    n_tiles = len(tiles)
    ones = np.ones(n_tiles, dtype=np.float32)
    first = np.asarray(tiles[0], dtype=np.float32)
    is_3d = first.ndim == 3
    z_dim = first.shape[0] if is_3d else 1
    h, w = first.shape[-2], first.shape[-1]
    use_per_slice = bool(per_slice and is_3d and z_dim > 1)
    mode_name = "additive_per_slice" if use_per_slice else "additive"

    if n_tiles <= 1:
        off = np.zeros((n_tiles, z_dim), dtype=np.float32) if use_per_slice else np.zeros(n_tiles, dtype=np.float32)
        return PhotometryResult(
            gains=ones,
            offsets=off,
            mode=mode_name,
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    valid_links = [lk for lk in links if lk.valid]
    if not valid_links:
        off = np.zeros((n_tiles, z_dim), dtype=np.float32) if use_per_slice else np.zeros(n_tiles, dtype=np.float32)
        return PhotometryResult(
            gains=ones,
            offsets=off,
            mode=mode_name,
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    # 在每对已配准重叠区内计算逐层或全局中位差 delta_ij = median(T_j - T_i)
    pair_deltas: list[tuple[int, int, np.ndarray, float]] = []
    for lk in valid_links:
        i, j = lk.i, lk.j
        rel_dy = float(pos_xy[j, 0] - pos_xy[i, 0])
        rel_dx = float(pos_xy[j, 1] - pos_xy[i, 1])

        w0_y = max(0.0, rel_dy)
        w0_x = max(0.0, rel_dx)
        w1_y = min(float(h), float(h) + rel_dy)
        w1_x = min(float(w), float(w) + rel_dx)
        ov_h = int(np.floor(w1_y - w0_y)) - 4
        ov_w = int(np.floor(w1_x - w0_x)) - 4
        if ov_h < 6 or ov_w < 6:
            continue

        stride_y = max(1, ov_h // 160)
        stride_x = max(1, ov_w // 160)
        ys = np.arange(0, ov_h, stride_y, dtype=np.int64) + int(round(w0_y + 2.0))
        xs = np.arange(0, ov_w, stride_x, dtype=np.int64) + int(round(w0_x + 2.0))
        yi = np.clip(ys, 0, h - 1)
        xi = np.clip(xs, 0, w - 1)
        yj = np.clip(np.rint(ys - rel_dy).astype(np.int64), 0, h - 1)
        xj = np.clip(np.rint(xs - rel_dx).astype(np.int64), 0, w - 1)

        ti = np.asarray(tiles[i], dtype=np.float32)
        tj = np.asarray(tiles[j], dtype=np.float32)
        if use_per_slice:
            vi = ti[:, yi[:, None], xi[None, :]]
            vj = tj[:, yj[:, None], xj[None, :]]
            diff = (vj - vi).reshape(z_dim, -1)
            deltas_z = np.median(diff, axis=1).astype(np.float64)
            pair_deltas.append((i, j, deltas_z, max(float(lk.rbncc), 0.2)))
        else:
            pi = _lateral_mean_plane(ti)
            pj = _lateral_mean_plane(tj)
            vi = pi[yi[:, None], xi[None, :]]
            vj = pj[yj[:, None], xj[None, :]]
            delta_scalar = float(np.median(vj - vi))
            pair_deltas.append((i, j, np.array([delta_scalar], dtype=np.float64), max(float(lk.rbncc), 0.2)))

    if not pair_deltas:
        off = np.zeros((n_tiles, z_dim), dtype=np.float32) if use_per_slice else np.zeros(n_tiles, dtype=np.float32)
        return PhotometryResult(
            gains=ones,
            offsets=off,
            mode=mode_name,
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    n_z_solve = z_dim if use_per_slice else 1
    lap = np.diag(np.full(n_tiles, reg_lambda, dtype=np.float64))
    rhs_all = np.zeros((n_tiles, n_z_solve), dtype=np.float64)
    for i, j, deltas, weight in pair_deltas:
        lap[i, i] += weight
        lap[j, j] += weight
        lap[i, j] -= weight
        lap[j, i] -= weight
        rhs_all[i] += weight * deltas
        rhs_all[j] -= weight * deltas

    raw_b = np.linalg.solve(lap, rhs_all)
    active_tiles = np.unique([idx for rec in pair_deltas for idx in (rec[0], rec[1])])
    if active_tiles.size > 0:
        raw_b[active_tiles] -= np.mean(raw_b[active_tiles], axis=0, keepdims=True)

    # 沿 Z 轴施加三对角 Tikhonov 平滑正则，杜绝相邻焦面间的背景跳闪
    if use_per_slice and z_smooth_lambda > 0.0 and z_dim >= 3:
        tri = np.eye(z_dim, dtype=np.float64)
        for z in range(z_dim - 1):
            tri[z, z] += z_smooth_lambda
            tri[z + 1, z + 1] += z_smooth_lambda
            tri[z, z + 1] -= z_smooth_lambda
            tri[z + 1, z] -= z_smooth_lambda
        b_smooth = np.linalg.solve(tri, raw_b.T).T
        if active_tiles.size > 0:
            b_smooth[active_tiles] -= np.mean(b_smooth[active_tiles], axis=0, keepdims=True)
        offsets_mat = b_smooth
    else:
        offsets_mat = raw_b

    res_list = [offsets_mat[i] - offsets_mat[j] - d for (i, j, d, _) in pair_deltas]
    rms = float(np.sqrt(np.mean(np.square(np.concatenate(res_list))))) if res_list else 0.0
    out_offsets = offsets_mat.astype(np.float32) if use_per_slice else offsets_mat[:, 0].astype(np.float32)

    return PhotometryResult(
        gains=ones,
        offsets=out_offsets,
        mode=mode_name,
        residual_rms=rms,
        diagnostics={
            "active_photometric_pairs": len(pair_deltas),
            "min_offset": float(np.min(out_offsets)),
            "max_offset": float(np.max(out_offsets)),
        },
    )


def equalize_photometry(
    tiles: list[np.ndarray] | np.ndarray,
    positions: np.ndarray,
    links: list[PairRegistration],
    *,
    mode: str = "auto",
    modality: str = "fluorescence",
    reg_lambda: float = 1e-3,
    max_gain_factor: float = 2.2,
) -> PhotometryResult:
    """阶段 4 主入口：按模态自动选择乘性对数增益或零均值加性逐层基线均衡。"""
    if mode not in SUPPORTED_PHOTOMETRY_MODES:
        raise ValueError(f"不支持的光度均衡模式 photometry_mode={mode!r}")

    tile_list = [np.asarray(t, dtype=np.float32) for t in tiles]
    n_tiles = len(tile_list)
    is_3d = tile_list[0].ndim == 3

    resolved = mode
    if mode == "auto":
        # 按显式模态策略表选择 2D 或 3D 默认光度/基线模型
        policy = get_modality_policy(modality)
        resolved = (
            policy.default_photometry_3d if (is_3d and tile_list[0].shape[0] > 1) else policy.default_photometry_2d
        )

    if resolved == "none":
        return PhotometryResult(
            gains=np.ones(n_tiles, dtype=np.float32),
            offsets=np.zeros(n_tiles, dtype=np.float32),
            mode="none",
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    pos_xy = _extract_xy_positions(positions)
    if resolved == "multiplicative":
        planes = [_lateral_mean_plane(t) for t in tile_list]
        return _solve_multiplicative_gains(
            planes, pos_xy, links, reg_lambda=reg_lambda, max_gain_factor=max_gain_factor
        )
    return _solve_additive_offsets(
        tile_list, pos_xy, links, per_slice=(resolved == "additive_per_slice"), reg_lambda=reg_lambda
    )


def apply_photometry(
    tiles: list[np.ndarray] | np.ndarray,
    photometry: PhotometryResult,
    *,
    inplace: bool = False,
) -> list[np.ndarray]:
    """将求解出的每视野乘性增益 g_i 或加性偏置 b_i 应用到视野集合。

    当 `inplace=True` 且输入元素已经是内部生成的 float32 数组时，直接就地修改，
    避免为大体积三维栈（如 4×65×1920×1920）额外拷贝数 GB 主内存。
    """
    out: list[np.ndarray] = []
    for k, tile in enumerate(tiles):
        if inplace and isinstance(tile, np.ndarray) and tile.dtype == np.float32 and tile.flags.writeable:
            arr = tile
            if photometry.mode == "multiplicative":
                arr *= float(photometry.gains[k])
            elif photometry.mode == "additive_per_slice" and arr.ndim == 3:
                arr += photometry.offsets[k][:, None, None]
            elif photometry.mode != "none":
                off_val = (
                    float(np.mean(photometry.offsets[k]))
                    if photometry.offsets.ndim > 1
                    else float(photometry.offsets[k])
                )
                arr += off_val
            out.append(arr)
            continue

        arr = np.asarray(tile, dtype=np.float32)
        if photometry.mode == "none":
            out.append(arr)
        elif photometry.mode == "multiplicative":
            out.append((arr * float(photometry.gains[k])).astype(np.float32))
        elif photometry.mode == "additive_per_slice" and arr.ndim == 3:
            out.append((arr + photometry.offsets[k][:, None, None]).astype(np.float32))
        else:
            off_val = (
                float(np.mean(photometry.offsets[k])) if photometry.offsets.ndim > 1 else float(photometry.offsets[k])
            )
            out.append((arr + off_val).astype(np.float32))
    return out
