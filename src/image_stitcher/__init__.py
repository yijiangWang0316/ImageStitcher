"""ImageStitcher：物理驱动的 2D/3D 全模态显微图像拼接与单图接缝消除工具包。

提供两套零权重纯物理核心算法：
1. `tile_stitching`：多视野 2D/3D 显微图像拼接（支持荧光、无标记定量相位/折射率、透射明场）；
2. `mosaic_seam_removal`：面向已拼接单图的周期性暗角块逆补偿与十字接缝盲消除。
"""

from .catalog import (
    Algorithm,
    AlgorithmEntry,
    StitcherCatalog,
    create,
    describe,
    list_algorithm_entries,
    list_algorithms,
    remove_mosaic_seams,
    stitch_tiles,
)
from .cli import stitch_tiff_folder
from .manifest import AlgorithmError

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "Algorithm",
    "AlgorithmEntry",
    "AlgorithmError",
    "StitcherCatalog",
    "create",
    "describe",
    "list_algorithm_entries",
    "list_algorithms",
    "remove_mosaic_seams",
    "stitch_tiff_folder",
    "stitch_tiles",
]
