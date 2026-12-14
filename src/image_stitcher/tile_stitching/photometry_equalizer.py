"""阶段 4：多模态全局光度与定量基线均衡模块。

根据成像物理机理自动匹配两种无偏图拉普拉斯全局均衡策略：
1. 荧光与透射明场（`multiplicative`）：对重叠区截尾均值比值求解零和对数乘性曝光增益 g_i，
   自动补偿激光功率漂移与光漂白造成的视野明暗跳变，并跳过纯黑空白视野；
2. 无标记定量相位/折射率（`additive` / `additive_per_slice`）：对重叠区逐层中位差求解
   零均值加性偏置 b_i(z)，并对三维体施加温和轴向 Z 二阶平滑正则，消除层间闪烁同时严格保持全局 RI 标尺。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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


def _estimate_hf_noise_sigma(planes: list[np.ndarray]) -> float:
    """Robust orthonormal Haar HH noise scale. Retain zeros (sparse counts)."""
    sigs: list[float] = []
    step = max(1, len(planes) // 16)
    for plane in planes[::step]:
        h, w = plane.shape
        sub = np.asarray(plane[: h - h % 2, : w - w % 2], dtype=np.float32)
        with np.errstate(invalid="ignore"):
            dh = sub[::2, ::2] - sub[1::2, ::2] - (sub[::2, 1::2] - sub[1::2, 1::2])
        fin = np.abs(dh[np.isfinite(dh)])
        if fin.size >= 64:
            # A median alone is quantized to half-count steps. Winsorize the
            # HH second moment to reject edges without discarding zero counts.
            median = float(np.median(fin))
            cap = 4.0 * 1.4826 * median if median else 2.0 * float(np.percentile(fin, 90))
            if cap > 0.0:
                clipped = np.minimum(fin, cap)
                sigs.append(0.5 * float(np.sqrt(np.mean(clipped**2, dtype=np.float64))))
            elif float(np.max(fin)) > 0.0:
                # 极低光子稀疏计数（如 0.003–0.02 photons/px，且允许任意数字增益 g 与常值暗偏置 D）：
                # 对 Y = D + g * Poisson(lam)，Haar HH 差分消去 D；2x2 块零差分率 P(dh==0) ≈ exp(-4*lam)，
                # 非零 Haar 差分中位数直接估计单光子数字增益 g，进而 sigma = g * sqrt(-ln P(dh==0) / 4)。
                p_zero_dh = float(np.mean(fin == 0.0))
                nz = fin[fin > 0.0]
                if 0.0 < p_zero_dh < 1.0 and nz.size > 0:
                    gain_est = float(np.median(nz))
                    lam_est = max(-float(np.log(p_zero_dh)) / 4.0, 0.0)
                    sigs.append(gain_est * float(np.sqrt(lam_est)))
                else:
                    sigs.append(0.5 * float(np.sqrt(np.mean(fin.astype(np.float64) ** 2))))
            else:
                sigs.append(0.0)
    return float(np.median(sigs)) if sigs else 0.0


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
    finite = [p[np.isfinite(p)] if not np.isfinite(p).all() else p for p in planes]
    tile_means = np.array([float(np.mean(p)) if p.size else 0.0 for p in finite], dtype=np.float64)
    base_floor = max(float(np.percentile(tile_means, 85.0)) * 0.05, 1e-6)
    sat_ceiling = max(max((float(p.max()) for p in finite if p.size), default=0.0) * 0.995, 1e-5)
    sigma_noise = _estimate_hf_noise_sigma(planes)
    noise_floor = 5.0 * sigma_noise if (5.0 * sigma_noise < 0.25 * sat_ceiling) else 0.0
    signal_floor = max(base_floor, noise_floor, 1e-6)

    lap = np.diag(np.full(n_tiles, reg_lambda, dtype=np.float64))
    rhs = np.zeros(n_tiles, dtype=np.float64)
    pair_records: list[tuple[int, int, float, float]] = []

    active_tile_floor = max(float(np.median(tile_means)) * 0.18, base_floor * 2.0)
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
    reg_lambda: float = 1e-3,
) -> PhotometryResult:
    """对已对齐的单层或公共采样区投影求解 b_i - b_j = median(T_j - T_i)。"""
    n_tiles = len(tiles)
    ones = np.ones(n_tiles, dtype=np.float32)
    h, w = tiles[0].shape[-2:]
    valid_links = [lk for lk in links if lk.valid]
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
        vi = _lateral_mean_plane(ti)[yi[:, None], xi[None, :]]
        vj = _lateral_mean_plane(tj)[yj[:, None], xj[None, :]]
        fin = np.isfinite(vi) & np.isfinite(vj)
        if np.count_nonzero(fin) >= 16:
            delta = np.median(vj[fin] - vi[fin])
            pair_deltas.append((i, j, np.array([delta], dtype=np.float64), max(float(lk.rbncc), 0.2)))

    if not pair_deltas:
        return PhotometryResult(
            gains=ones,
            offsets=np.zeros(n_tiles, dtype=np.float32),
            mode="additive",
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )

    lap = np.diag(np.full(n_tiles, reg_lambda, dtype=np.float64))
    rhs_all = np.zeros((n_tiles, 1), dtype=np.float64)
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

    res_list = [raw_b[i] - raw_b[j] - d for i, j, d, _ in pair_deltas]
    rms = float(np.sqrt(np.mean(np.square(res_list))))
    out_offsets = raw_b[:, 0].astype(np.float32)

    return PhotometryResult(
        gains=ones,
        offsets=out_offsets,
        mode="additive",
        residual_rms=rms,
        diagnostics={
            "active_photometric_pairs": len(pair_deltas),
            "min_offset": float(np.min(out_offsets)),
            "max_offset": float(np.max(out_offsets)),
        },
    )


def smooth_offsets(z: int, valid: np.ndarray, get) -> np.ndarray:
    """两个引擎共用相同的三点平滑。只在连续真实观测上归一化。"""
    depth = len(valid)
    if depth < 3:
        return get(z).offsets
    total = np.zeros(valid.shape[1], dtype=np.float32)
    weights = np.zeros_like(total)
    for j in range(max(0, z - 1), min(depth, z + 2)):
        w = valid[j] * (1 if j != z else (3 if z in (0, depth - 1) else 4))
        total += get(j).offsets * w
        weights += w
    return np.where(valid[z], total / np.maximum(weights, 1), 0.0)


def equalize_photometry(
    tiles: list[np.ndarray] | np.ndarray,
    positions: np.ndarray,
    links: list[PairRegistration],
    *,
    mode: str = "auto",
    modality: str = "fluorescence",
    reg_lambda: float = 1e-3,
    max_gain_factor: float = 2.2,
    valid_tiles: np.ndarray | None = None,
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
    if is_3d:
        depth = len(tile_list[0])
        valid = (
            np.ones((depth, n_tiles), dtype=bool)
            if valid_tiles is None
            else np.broadcast_to(valid_tiles, (depth, n_tiles))
        )
        if resolved == "additive_per_slice":
            raw = [
                equalize_photometry(
                    [t[z] for t in tile_list],
                    pos_xy,
                    links,
                    mode="additive",
                    modality=modality,
                    valid_tiles=valid[z],
                    reg_lambda=reg_lambda,
                )
                for z in range(depth)
            ]
            offsets = np.stack([smooth_offsets(z, valid, raw.__getitem__) for z in range(depth)], axis=1)
            return PhotometryResult(
                np.ones(n_tiles, dtype=np.float32),
                offsets,
                resolved,
                float(np.mean([p.residual_rms for p in raw])),
                {"active_photometric_pairs": max(p.diagnostics["active_photometric_pairs"] for p in raw)},
            )
        common = valid.all(axis=1)
        valid_tiles = valid.any(axis=0)
        if not valid.all():
            tile_list = [
                t[common if common.any() else valid[:, k]] if valid_tiles[k] else t[:1] for k, t in enumerate(tile_list)
            ]
    if valid_tiles is not None and not np.all(valid_tiles):
        ids = np.flatnonzero(valid_tiles)
        gains, offsets = np.ones(n_tiles, dtype=np.float32), np.zeros(n_tiles, dtype=np.float32)
        if len(ids) < 2:
            return PhotometryResult(gains, offsets, resolved, 0.0, {"active_photometric_pairs": 0})
        idx = {k: j for j, k in enumerate(ids)}
        edges = [replace(lk, i=idx[lk.i], j=idx[lk.j]) for lk in links if lk.i in idx and lk.j in idx]
        part = equalize_photometry(
            [tile_list[k] for k in ids],
            pos_xy[ids],
            edges,
            mode=resolved,
            modality=modality,
            reg_lambda=reg_lambda,
            max_gain_factor=max_gain_factor,
        )
        gains[ids], offsets[ids] = part.gains, part.offsets
        return replace(part, gains=gains, offsets=offsets)
    if resolved == "multiplicative":
        planes = [_lateral_mean_plane(t) for t in tile_list]
        return _solve_multiplicative_gains(
            planes, pos_xy, links, reg_lambda=reg_lambda, max_gain_factor=max_gain_factor
        )
    return _solve_additive_offsets(tile_list, pos_xy, links, reg_lambda=reg_lambda)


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
