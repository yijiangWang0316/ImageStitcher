"""单张已拼接大图的周期性暗角块逆补偿与十字接缝盲消除子包。"""

from .grid_detector import MosaicGridGeometry, detect_active_canvas, detect_mosaic_grid
from .pipeline import run_mosaic_seam_removal
from .shading_solver import (
    eliminate_seam_discontinuities,
    equalize_virtual_tile_gains,
    estimate_periodic_tile_shading,
    measure_seam_jump_energy,
)

__all__ = [
    "MosaicGridGeometry",
    "detect_active_canvas",
    "detect_mosaic_grid",
    "eliminate_seam_discontinuities",
    "equalize_virtual_tile_gains",
    "estimate_periodic_tile_shading",
    "measure_seam_jump_energy",
    "run_mosaic_seam_removal",
]
