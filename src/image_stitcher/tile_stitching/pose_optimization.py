"""阶段 3：2D/3D 各向异性多尺度 Huber IRLS 弹簧网络全局位姿图平差模块。

将两两相邻视野的相对位移观测与载物台标称坐标先验弹簧联立为图拉普拉斯线性系统，
在横向 `(Y, X)` 与轴向 `Z` 上分别按由松到紧的四级 Huber 截断阈值（3.0 -> 1.8 -> 1.0 -> 1.0）
迭代重加权求解，既能消除全局闭环累积误差，又能保证纯暗空白视野被弹簧稳固拉住不发生漂移。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .registration_3d import PairRegistration


@dataclass(frozen=True)
class PoseGraphResult:
    """全局位姿平差结果：包含最优亚像素坐标 `(N, 2)` 或 `(N, 3)` 及闭环残差统计。"""

    positions: np.ndarray
    anchor_index: int
    loop_residual_rms: float
    loop_residual_rms_xy: float
    loop_residual_rms_z: float
    clipped_links: int
    diagnostics: dict[str, Any]


def compute_penalty_and_clip(residuals: np.ndarray, huber_clip: float) -> tuple[np.ndarray, int]:
    """计算 Huber 鲁棒迭代重加权系数，超过截断阈值的离群配准边按反比降权并计数。"""
    norms = np.abs(residuals) if residuals.ndim == 1 else np.linalg.norm(residuals, axis=1)
    weights = np.where(norms <= huber_clip, 1.0, huber_clip / np.maximum(norms, 1e-8))
    clipped = int(np.sum(norms > huber_clip))
    return weights, clipped


def _solve_axis_group(
    nom: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    nom_d: np.ndarray,
    meas_d: np.ndarray,
    base_meas_w: np.ndarray,
    valid_mask: np.ndarray,
    *,
    stage_prior_weight: float,
    huber_clip: float,
    anchor_index: int,
) -> tuple[np.ndarray, float, int]:
    """在单一尺度分组（横向 XY 或轴向 Z）上求解四级多尺度 Huber IRLS 弹簧网络。"""
    n_tiles, n_dims = nom.shape
    clip_schedule = (huber_clip * 3.0, huber_clip * 1.8, huber_clip, huber_clip)
    irls_mult = np.ones(len(idx_i), dtype=np.float64)
    positions = nom.copy()
    clipped_count = 0
    anchor_weight = 1e6

    for clip_thresh in clip_schedule:
        eff_meas_w = base_meas_w * irls_mult
        lap = np.zeros((n_tiles, n_tiles), dtype=np.float64)
        rhs = np.zeros((n_tiles, n_dims), dtype=np.float64)

        # 叠加所有相邻边的观测弹簧与载物台先验弱弹簧（空白视野无观测边时自动由弱弹簧保持原位）
        for k in range(len(idx_i)):
            i = int(idx_i[k])
            j = int(idx_j[k])
            w_m = float(eff_meas_w[k])
            w_s = float(stage_prior_weight)
            w_tot = w_m + w_s
            target_d = (w_m * meas_d[k] + w_s * nom_d[k]) / max(w_tot, 1e-12)

            lap[i, i] += w_tot
            lap[j, j] += w_tot
            lap[i, j] -= w_tot
            lap[j, i] -= w_tot
            rhs[i] -= w_tot * target_d
            rhs[j] += w_tot * target_d

        # 极小全局正则与锚点固定，保证非连通分量下系数矩阵严格正定可逆
        for i in range(n_tiles):
            lap[i, i] += 1e-7
            rhs[i] += 1e-7 * nom[i]
        lap[anchor_index, anchor_index] += anchor_weight
        rhs[anchor_index] += anchor_weight * nom[anchor_index]

        positions = np.linalg.solve(lap, rhs)
        pred_d = positions[idx_j] - positions[idx_i]
        residuals = pred_d - meas_d
        irls_mult, clipped_count = compute_penalty_and_clip(residuals, clip_thresh)
        irls_mult = np.where(valid_mask, irls_mult, 0.0)

    # 精确对齐锚点视野坐标，避免大权重数值截断误差
    positions = positions - (positions[anchor_index] - nom[anchor_index])
    if np.any(valid_mask):
        valid_res = (positions[idx_j[valid_mask]] - positions[idx_i[valid_mask]]) - meas_d[valid_mask]
        rms = float(np.sqrt(np.mean(np.sum(valid_res * valid_res, axis=1))))
    else:
        rms = 0.0
    return positions, rms, clipped_count


def optimize_pose_graph(
    nominal_positions: np.ndarray,
    links: list[PairRegistration],
    *,
    stage_prior_weight: float = 1e-3,
    huber_clip_px: float = 2.5,
    huber_clip_z: float = 1.0,
    anchor_index: int = 0,
) -> PoseGraphResult:
    """执行 2D `(y, x)` 或 3D `(z, y, x)` 全局弹簧网络位姿平差。"""
    nom = np.asarray(nominal_positions, dtype=np.float64)
    if nom.ndim != 2 or nom.shape[1] not in (2, 3):
        raise ValueError(f"nominal_positions 形状必须为 (N, 2) 或 (N, 3)，当前为 {nom.shape}")
    n_tiles, n_dims = nom.shape
    is_3d = n_dims == 3

    if n_tiles <= 1 or not links:
        return PoseGraphResult(
            positions=nom.copy(),
            anchor_index=min(anchor_index, max(0, n_tiles - 1)),
            loop_residual_rms=0.0,
            loop_residual_rms_xy=0.0,
            loop_residual_rms_z=0.0,
            clipped_links=0,
            diagnostics={"num_links": len(links), "valid_links": 0},
        )

    idx_i = np.array([lk.i for lk in links], dtype=np.int64)
    idx_j = np.array([lk.j for lk in links], dtype=np.int64)
    valid_mask = np.array([lk.valid for lk in links], dtype=bool)
    rbncc = np.array([lk.rbncc for lk in links], dtype=np.float64)
    # 边权重取 RBNCC 的平方，高相关纹理边主导全局坐标求解
    reliability = np.array([0.05 if lk.ambiguous else 1.0 for lk in links])
    base_meas_w = np.where(valid_mask, reliability * np.maximum(rbncc, 0.05) ** 2, 0.0)

    nom_xy = nom[:, 1:3] if is_3d else nom
    nom_d_xy = np.array([[lk.nominal_dy, lk.nominal_dx] for lk in links], dtype=np.float64)
    meas_d_xy = np.array([[lk.measured_dy, lk.measured_dx] for lk in links], dtype=np.float64)
    pos_xy, rms_xy, clipped_xy = _solve_axis_group(
        nom_xy,
        idx_i,
        idx_j,
        nom_d_xy,
        meas_d_xy,
        base_meas_w,
        valid_mask,
        stage_prior_weight=stage_prior_weight,
        huber_clip=huber_clip_px,
        anchor_index=anchor_index,
    )

    if is_3d:
        nom_z = nom[:, 0:1]
        nom_d_z = np.array([[lk.nominal_dz] for lk in links], dtype=np.float64)
        meas_d_z = np.array([[lk.measured_dz] for lk in links], dtype=np.float64)
        pos_z, rms_z, clipped_z = _solve_axis_group(
            nom_z,
            idx_i,
            idx_j,
            nom_d_z,
            meas_d_z,
            base_meas_w,
            valid_mask,
            stage_prior_weight=stage_prior_weight,
            huber_clip=huber_clip_z,
            anchor_index=anchor_index,
        )
        positions = np.concatenate([pos_z, pos_xy], axis=1)
        clipped_total = max(clipped_xy, clipped_z)
        rms_total = float(np.hypot(rms_xy, rms_z))
    else:
        positions = pos_xy
        rms_z = 0.0
        clipped_total = clipped_xy
        rms_total = rms_xy

    edge_residuals = []
    for lk in links:
        if is_3d:
            dy_res = float((positions[lk.j, 1] - positions[lk.i, 1]) - lk.measured_dy)
            dx_res = float((positions[lk.j, 2] - positions[lk.i, 2]) - lk.measured_dx)
            dz_res = float((positions[lk.j, 0] - positions[lk.i, 0]) - lk.measured_dz)
        else:
            dy_res = float((positions[lk.j, 0] - positions[lk.i, 0]) - lk.measured_dy)
            dx_res = float((positions[lk.j, 1] - positions[lk.i, 1]) - lk.measured_dx)
            dz_res = 0.0
        edge_residuals.append(
            {
                "i": lk.i,
                "j": lk.j,
                "res_dz": dz_res,
                "res_dy": dy_res,
                "res_dx": dx_res,
                "res_xy_norm": float(np.hypot(dy_res, dx_res)),
                "valid": lk.valid,
            }
        )

    return PoseGraphResult(
        positions=positions,
        anchor_index=anchor_index,
        loop_residual_rms=rms_total,
        loop_residual_rms_xy=rms_xy,
        loop_residual_rms_z=rms_z,
        clipped_links=int(clipped_total),
        diagnostics={
            "num_links": len(links),
            "valid_links": int(np.sum(valid_mask)),
            "mean_valid_rbncc": float(np.mean(rbncc[valid_mask])) if np.any(valid_mask) else 0.0,
            "edge_residuals": edge_residuals,
        },
    )
