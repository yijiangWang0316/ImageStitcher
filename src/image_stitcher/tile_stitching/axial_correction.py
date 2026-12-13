"""内存和流式引擎共享的物理 Z 坐标、观测支持与稀疏背景模型。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.linalg import solve_banded

from .flatfield_correction import VignettingProfile, _bowl_surface, _fit_overlap_bowl
from .periodic_dewrap import PeriodicRieszDewrapPlan, evaluate_slice_periodic_riesz


def axial_geometry(positions: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    shift = np.zeros(len(positions), dtype=np.float64)
    if positions.shape[1] == 3:
        shift = positions[:, 0] - np.median(positions[:, 0])
    source = np.arange(depth)[:, None] - shift
    return source, (source >= -0.5) & (source <= depth - 0.5)


def pose_radius_px(register: bool, rms: float, links) -> float:
    """显式坐标采用四分之一像素。用闭环误差和弱峰证据放大不确定度。"""
    if not register:
        return 0.25
    psr = [0.0 if link.ambiguous else link.psr for link in links if link.valid]
    if not psr or np.median(psr) < 3.5:
        return 1.0
    return float(np.clip(2 * rms, 0.25, 1.0))


def phase_planes(
    raw: list[np.ndarray],
    positions: np.ndarray,
    valid: np.ndarray,
    crop: int,
    plan: PeriodicRieszDewrapPlan | None,
) -> tuple[list[np.ndarray], dict]:
    """返回只读语义的校正/原始裁边平面，调用方写入前必须取得独占副本。"""
    diag = {"enabled": False, "reason": "tile_too_small"}
    if plan is not None:
        _, _, cleaned, diag = evaluate_slice_periodic_riesz(
            raw, positions, border_crop_px=crop, plan=plan, valid_tiles=valid
        )
        if cleaned is not None:
            return cleaned, diag
    return [p[crop:-crop, crop:-crop] if crop else p for p in raw], diag


@dataclass
class AxialBowl:
    indices: np.ndarray
    coefficients: np.ndarray
    residuals: dict[int, np.ndarray]
    hw: tuple[int, int]

    def at(self, z: int) -> np.ndarray:
        hi = min(int(np.searchsorted(self.indices, z)), len(self.indices) - 1)
        lo = max(0, hi - 1)
        t = (z - self.indices[lo]) / max(1, self.indices[hi] - self.indices[lo])
        field = _bowl_surface(self.hw, (1 - t) * self.coefficients[lo] + t * self.coefficients[hi])
        for k, weight in ((lo, 1 - t), (hi, t)):
            if k in self.residuals and weight:
                field += np.float32(weight) * cv2.resize(
                    self.residuals[k], self.hw[::-1], interpolation=cv2.INTER_CUBIC
                )
        field -= field.mean(dtype=np.float64)
        return field


def anchor_indices(depth: int, focus: int) -> np.ndarray:
    anchors = np.rint(np.linspace(0, depth - 1, min(7, depth))).astype(int)
    if focus not in anchors:
        anchors[1 + np.argmin(np.abs(anchors[1:-1] - focus))] = focus
        anchors.sort()
    return anchors


def photometry_indices(indices: np.ndarray, valid_z: np.ndarray) -> np.ndarray:
    """Use common planes. With no common support compare only simultaneous views."""
    counts = valid_z[indices].sum(axis=1)
    if counts.max() < valid_z.shape[1]:
        return indices[[counts.argmax()]]
    return indices[counts == valid_z.shape[1]]


def estimate_axial_bowl(
    read: Callable[[int], list[np.ndarray]],
    positions: np.ndarray,
    valid_z: np.ndarray,
    focus: int,
    pose_radius: float,
    normalization: str,
) -> tuple[AxialBowl, VignettingProfile]:
    """最多读七个锚点。只保留四个曲率系数及通过独立边验证的紧凑增量。"""
    anchors = anchor_indices(len(valid_z), focus)
    coef = np.zeros((len(anchors), 4))
    residuals = {}
    summaries = []
    for k, z in enumerate(anchors):
        profile = _fit_overlap_bowl(
            read(int(z)), positions, valid_tiles=valid_z[z], pose_radius=pose_radius, normalization=normalization
        )
        info = profile.diagnostics
        h, w = profile.additive_background.shape
        if info["bowl_ptp"] > 0:
            coef[k] = info["poly_coeffs"]
            if "alpha_calibrated" in info:
                residuals[k] = cv2.resize(
                    profile.additive_background - _bowl_surface((h, w), coef[k]),
                    (min(128, w), min(128, h)),
                    interpolation=cv2.INTER_AREA,
                )
        summaries.append({"z": int(z), "valid_tiles": int(valid_z[z].sum()), **info})
        if z == focus:
            reference = profile

    # 分段一阶正则。四个系数共享一个三对角矩阵，不向零证据锚点或不同秩的子空间借值。
    accepted = np.any(coef != 0, axis=1)
    same = np.all(valid_z[anchors[1:]] == valid_z[anchors[:-1]], axis=1)
    rank = np.array([s.get("rank", 0) for s in summaries])
    connect = accepted[1:] & accepted[:-1] & same & (rank[1:] == rank[:-1])
    off = 0.25 * connect / np.diff(anchors)
    band = np.zeros((3, len(anchors)))
    band[0, 1:] = band[2, :-1] = -off
    band[1] = 1 + np.r_[off, 0.0] + np.r_[0.0, off]
    model = AxialBowl(anchors, solve_banded((1, 1), band, coef), residuals, (h, w))
    field = model.at(focus)
    diag = dict(
        reference.diagnostics,
        z_anchors=summaries,
        focus_z=focus,
        bowl_ptp=float(np.ptp(field)),
        bowl_std=float(np.std(field)),
    )
    return model, replace(reference, additive_background=field, diagnostics=diag)
