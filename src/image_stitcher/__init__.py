"""ImageStitcher：物理驱动的 2D/3D 全模态显微图像拼接与单图接缝消除工具包。

提供两套零权重纯物理核心算法与一套目录级自适应推理封装：
1. `tile_stitching`（`stitch_tiles` / `stitch_directory`）：多视野 2D/3D 显微图像拼接
   （支持荧光、无标记定量相位/折射率、透射明场，自动按数据规模切换内存高速或低内存磁盘流式 3D 引擎）；
2. `mosaic_seam_removal`（`remove_mosaic_seams`）：面向已拼接单图的周期性暗角块逆补偿与十字接缝盲消除。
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
from .dataset_io import (
    StitchContext,
    inspect_directory_plan,
    list_channel_directories,
    load_positions_from_report,
    load_stitch_context,
    stitch_directory,
    stitch_tiff_folder,
)
from .manifest import AlgorithmError

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "Algorithm",
    "AlgorithmEntry",
    "AlgorithmError",
    "StitchContext",
    "StitcherCatalog",
    "create",
    "describe",
    "inspect_directory_plan",
    "list_algorithm_entries",
    "list_algorithms",
    "list_channel_directories",
    "load_positions_from_report",
    "load_stitch_context",
    "remove_mosaic_seams",
    "stitch_directory",
    "stitch_tiff_folder",
    "stitch_tiles",
]
