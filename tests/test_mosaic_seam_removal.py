"""单张已拼接大图周期性暗角块与十字接缝盲消除（mosaic_seam_removal）单元测试。"""

from __future__ import annotations

import numpy as np

from image_stitcher import remove_mosaic_seams


def test_mosaic_seam_removal_auto_pitch_offset_letterbox_and_seam_reduction() -> None:
    """验证黑边自动剥离、亚像素节距与非零裁切相位检测，以及跨缝阶跃能量 >= 65% 降幅。"""
    rng = np.random.default_rng(2025)
    py_true, px_true = 64, 76
    n_rows, n_cols = 4, 5
    full_h, full_w = n_rows * py_true, n_cols * px_true

    yy, xx = np.mgrid[0:full_h, 0:full_w].astype(np.float32)
    bio = 55.0 + 95.0 * (xx / float(full_w))
    ring_r = np.hypot(yy - 2.0 * py_true, xx - 3.0 * px_true)
    bio += 140.0 * np.exp(-0.5 * ((ring_r - 34.0) / 6.5) ** 2)

    # 非对称偏心暗角与随机分块曝光跳变
    uy = ((yy % py_true) / float(py_true)) - 0.68
    ux = ((xx % px_true) / float(px_true)) - 0.38
    tile_s = np.clip(1.08 - 0.58 * (uy * uy + ux * ux), 0.62, 1.12)

    gain_grid = np.repeat(np.repeat(rng.uniform(0.90, 1.12, size=(n_rows, n_cols)), py_true, axis=0), px_true, axis=1)
    mosaic = 18.0 + bio * tile_s * gain_grid + rng.normal(0.0, 0.7, size=(full_h, full_w))

    # 构造非零裁切相位（上裁 19 px、左裁 27 px）并上下拼接 8 px 纯黑查看器信箱边框
    cropped = mosaic[19:, 27:]
    padded = np.zeros((cropped.shape[0] + 16, cropped.shape[1]), dtype=np.uint16)
    padded[8:-8, :] = np.clip(np.rint(cropped), 0, 65535).astype(np.uint16)

    res = remove_mosaic_seams(padded, return_shading_field=True, device="cpu")
    restored = res["outputs"]["image"]
    shading = res["outputs"]["shading_field"]
    scalars = res["scalars"]

    assert restored.shape == padded.shape and restored.dtype == np.uint16
    assert shading.shape == padded.shape and shading.dtype == np.float32
    assert np.all(restored[:8, :] == 0) and np.all(restored[-8:, :] == 0)

    assert abs(scalars["detected_pitch_y"] - py_true) <= 1.2
    assert abs(scalars["detected_pitch_x"] - px_true) <= 1.2
    assert scalars["seam_reduction_ratio"] >= 0.65
