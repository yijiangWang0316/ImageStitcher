"""mosaic_seam_removal 算法契约运行时适配器。"""

from __future__ import annotations

from typing import Any

import numpy as np

from .pipeline import run_mosaic_seam_removal


class Runner:
    """请求级运行时适配器：接收单张 `YX` 拼接大图并消除周期性暗角块与十字接缝。"""

    version = "1.0.0"

    def __init__(self) -> None:
        self.device = "cpu"

    def init(self, *, device: str = "cpu", model_path: str | None = None) -> None:
        if model_path is not None:
            raise ValueError("mosaic_seam_removal 为纯物理去缝算法，不使用外部模型权重")
        self.device = device

    def run(self, image: np.ndarray, parameters: dict[str, Any]) -> dict[str, Any]:
        opts = dict(parameters)
        return run_mosaic_seam_removal(
            image,
            tile_height=opts.pop("tile_height", 0),
            tile_width=opts.pop("tile_width", 0),
            offset_y=opts.pop("offset_y", -1),
            offset_x=opts.pop("offset_x", -1),
            shading_strength=opts.pop("shading_strength", 1.0),
            equalize_tiles=opts.pop("equalize_tiles", True),
            seam_healing=opts.pop("seam_healing", True),
            seam_half_width=opts.pop("seam_half_width", 0),
            baseline_mode=opts.pop("baseline_mode", "preserve"),
            return_shading_field=opts.pop("return_shading_field", False),
            device=self.device,
        )

    def release(self) -> None:
        self.device = "cpu"
