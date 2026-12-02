"""tile_stitching 算法契约运行时适配器。"""

from __future__ import annotations

from typing import Any

import numpy as np

from .pipeline import run_tile_stitching


class Runner:
    """请求级运行时适配器：接收 `(N, Y, X)` 多视野图像栈并输出拼接大图。"""

    version = "1.0.0"

    def __init__(self) -> None:
        self.device = "cpu"

    def init(self, *, device: str = "cpu", model_path: str | None = None) -> None:
        if model_path is not None:
            raise ValueError("tile_stitching 为纯物理拼接算法，不使用外部模型权重")
        self.device = device

    def run(self, image: np.ndarray, parameters: dict[str, Any]) -> dict[str, Any]:
        opts = dict(parameters)
        return run_tile_stitching(
            image,
            grid_cols=opts.pop("grid_cols", 0),
            overlap=opts.pop("overlap", 0.15),
            scan_order=opts.pop("scan_order", "auto"),
            modality=opts.pop("modality", "auto"),
            border_crop_px=opts.pop("border_crop_px", 0),
            vignetting_mode=opts.pop("vignetting_mode", "auto"),
            register=opts.pop("register", True),
            max_shift_px=opts.pop("max_shift_px", 24.0),
            min_rbncc=opts.pop("min_rbncc", 0.25),
            equalize_exposure=opts.pop("equalize_exposure", True),
            photometry_mode=opts.pop("photometry_mode", "auto"),
            blend_mode=opts.pop("blend_mode", "feather"),
            feather_fraction=opts.pop("feather_fraction", 0.20),
            baseline_mode=opts.pop("baseline_mode", "preserve"),
            fill_mode=opts.pop("fill_mode", "auto"),
            crop_to_valid=opts.pop("crop_to_valid", False),
            device=self.device,
        )

    def release(self) -> None:
        self.device = "cpu"
