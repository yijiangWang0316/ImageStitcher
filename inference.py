"""ImageStitcher 顶层命令行入口。

无需预先 pip 安装包，直接在仓库根目录执行即可调用：
- 多视野 2D/3D 显微图像块物理拼接（默认模式）；
- 单张已拼接大图的周期性暗角块与十字接缝盲消除（`--mode remove-seams`）；
- 运行环境与 GPU 可用性自检（`--check`）。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from image_stitcher.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
