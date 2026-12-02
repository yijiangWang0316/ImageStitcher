"""单图周期性拼接暗角块逆补偿与十字接缝盲消除主流程编排器。"""

from __future__ import annotations

from typing import Any

import numpy as np

from .grid_detector import detect_mosaic_grid
from .shading_solver import (
    eliminate_seam_discontinuities,
    equalize_virtual_tile_gains,
    estimate_periodic_tile_shading,
    measure_seam_jump_energy,
)


def _cast_output(arr: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    """将 float32 恢复结果安全量化回原始输入位深。"""
    if orig_dtype == np.uint8:
        return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)
    if orig_dtype == np.uint16:
        return np.clip(np.rint(arr), 0.0, 65535.0).astype(np.uint16)
    return arr.astype(orig_dtype)


def run_mosaic_seam_removal(
    image: np.ndarray,
    *,
    tile_height: int = 0,
    tile_width: int = 0,
    offset_y: int = -1,
    offset_x: int = -1,
    min_pitch: int = 24,
    shading_strength: float = 1.0,
    equalize_tiles: bool = True,
    seam_healing: bool = True,
    seam_half_width: int = 0,
    baseline_mode: str = "preserve",
    return_shading_field: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """对已合并但残留周期性暗角块与十字接缝的单张大图执行全自动网格检测、平场补偿与调和消缝。"""
    if baseline_mode not in {"preserve", "zero"}:
        raise ValueError(f"不支持的暗底基线模式 baseline_mode={baseline_mode!r}")

    src = np.asarray(image)
    if src.ndim not in (2, 3):
        raise ValueError(f"输入图像维度必须为 2D (Y, X) 或 3D (Y, X, C)，当前为 {src.shape}")

    orig_dtype = src.dtype
    is_color = src.ndim == 3
    gray = src.mean(axis=-1, dtype=np.float32) if is_color else src.astype(np.float32)

    # 步骤 1：自动剥离黑边并检测周期网格节距与内部接缝坐标
    grid = detect_mosaic_grid(
        gray,
        tile_height=tile_height,
        tile_width=tile_width,
        offset_y=offset_y,
        offset_x=offset_x,
        min_pitch=min_pitch,
    )

    ay0, ay1 = grid.active_y0, grid.active_y1
    ax0, ax1 = grid.active_x0, grid.active_x1
    active_gray = gray[ay0:ay1, ax0:ax1]

    # 步骤 2：在有效画布内稳健估计相机暗底基座并量化修复前跨缝阶跃能量
    pedestal = float(max(np.percentile(active_gray, 1.5), 0.0))
    p50 = float(np.percentile(active_gray, 50.0))
    if p50 > 0.0 and pedestal > 0.8 * p50:
        pedestal *= 0.5

    raw_seam_energy = measure_seam_jump_energy(gray, grid)

    # 步骤 3：估计共享各向异性周期暗角场 S_active(y, x)
    net_gray = np.maximum(active_gray - pedestal, 0.0)
    s_active, canonical_s = estimate_periodic_tile_shading(
        net_gray,
        grid,
        shading_strength=shading_strength,
    )

    def _process_single_channel(chan_2d: np.ndarray) -> np.ndarray:
        out_full = chan_2d.astype(np.float32).copy()
        act = np.maximum(out_full[ay0:ay1, ax0:ax1] - pedestal, 0.0)
        flat = act / np.maximum(s_active, 1e-4)
        if equalize_tiles:
            eq, _ = equalize_virtual_tile_gains(flat, grid)
        else:
            eq = flat
        if seam_healing:
            healed = eliminate_seam_discontinuities(eq, grid, seam_half_width=seam_half_width, device=device)
        else:
            healed = eq
        if baseline_mode == "preserve":
            healed = healed + pedestal
        out_full[ay0:ay1, ax0:ax1] = healed
        return out_full

    if is_color:
        # 若 3 通道图像实为灰度图（如三通道 JPEG 截图），按单通道处理后复制回 3 通道以提速 3 倍
        ch_diff = float(np.max(np.abs(src[..., 0].astype(np.float32) - src[..., 1].astype(np.float32))))
        if ch_diff <= 2.0 and src.shape[-1] == 3:
            healed_gray = _process_single_channel(gray)
            restored_float = np.repeat(healed_gray[:, :, None], 3, axis=-1)
            eval_gray = healed_gray
        else:
            channels = [_process_single_channel(src[..., c]) for c in range(src.shape[-1])]
            restored_float = np.stack(channels, axis=-1)
            eval_gray = restored_float.mean(axis=-1)
    else:
        restored_float = _process_single_channel(gray)
        eval_gray = restored_float

    post_seam_energy = measure_seam_jump_energy(eval_gray, grid)
    if raw_seam_energy > 1e-6:
        reduction = float(np.clip(1.0 - (post_seam_energy / raw_seam_energy), 0.0, 1.0))
    else:
        reduction = 0.0

    shading_canvas = np.ones(gray.shape, dtype=np.float32)
    shading_canvas[ay0:ay1, ax0:ax1] = s_active

    outputs: dict[str, np.ndarray] = {
        "image": _cast_output(restored_float, orig_dtype),
    }
    if return_shading_field:
        outputs["shading_field"] = shading_canvas

    return {
        "outputs": outputs,
        "scalars": {
            "detected_pitch_y": float(np.clip(grid.pitch_y, 1.0, 16384.0)),
            "detected_pitch_x": float(np.clip(grid.pitch_x, 1.0, 16384.0)),
            "seam_reduction_ratio": reduction,
        },
        "diagnostics": {
            "version": "1.0.0",
            "device": device,
            "active_bbox": [int(ay0), int(ay1), int(ax0), int(ax1)],
            "pitch_yx": [float(grid.pitch_y), float(grid.pitch_x)],
            "offset_yx": [float(grid.offset_y), float(grid.offset_x)],
            "seam_sigma_yx": [float(grid.seam_sigma_y), float(grid.seam_sigma_x)],
            "seams_y": (grid.seams_y + ay0).tolist(),
            "seams_x": (grid.seams_x + ax0).tolist(),
            "pedestal": float(pedestal),
            "raw_seam_energy": float(raw_seam_energy),
            "post_seam_energy": float(post_seam_energy),
            "seam_reduction_ratio": reduction,
            "canonical_shading": canonical_s.copy(),
        },
    }
