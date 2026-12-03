"""支持 `python -m image_stitcher` 直接运行命令行接口。"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
