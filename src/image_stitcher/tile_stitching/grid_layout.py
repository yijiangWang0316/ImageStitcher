"""阶段 0：扫描网格拓扑坐标生成与有效内接矩形裁切模块。

负责将显微镜常见的多视野扫描方式映射为统一的标称坐标矩阵 `(N, 2)`：
- `raster`：逐行同向光栅扫描；
- `snake`：逐行往返蛇形扫描；
- `spiral` / `spiral_ccw`：中心起扫、逆时针外扩螺旋扫描（匹配 Abberior / Huygens 默认螺旋序列）；
- `spiral_cw`：中心起扫、顺时针外扩螺旋扫描。
同时提供图块解包、输出位深回写及全覆盖最大内接矩形求解工具。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SUPPORTED_SCAN_ORDERS = ("auto", "raster", "snake", "spiral", "spiral_ccw", "spiral_cw")


def generate_spiral_grid_order(rows: int, cols: int, *, clockwise: bool = False) -> list[tuple[int, int]]:
    """生成由网格中心向外螺旋扩张的 `(row, col)` 访问顺序。

    - `clockwise=False`（`spiral` / `spiral_ccw`）：从 `(rows // 2, cols // 2)` 起扫，
      方向顺序为 左 -> 下 -> 右 -> 上（在 3x3 网格上对应 `[[8, 7, 6], [1, 0, 5], [2, 3, 4]]`）。
    - `clockwise=True`（`spiral_cw`）：从 `((rows - 1) // 2, (cols - 1) // 2)` 起扫，
      方向顺序为 右 -> 下 -> 左 -> 上（在 3x3 网格上对应 `[[6, 7, 8], [5, 0, 1], [4, 3, 2]]`）。
    """
    r = (rows - 1) // 2 if clockwise else rows // 2
    c = (cols - 1) // 2 if clockwise else cols // 2
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)] if clockwise else [(0, -1), (1, 0), (0, 1), (-1, 0)]
    order: list[tuple[int, int]] = [(r, c)]
    total = rows * cols
    step_len = 1
    dir_idx = 0
    while len(order) < total:
        # 螺旋每转过两个直角方向，当前直行步长加 1
        for _ in range(2):
            dr, dc = dirs[dir_idx % 4]
            for _ in range(step_len):
                r += dr
                c += dc
                if 0 <= r < rows and 0 <= c < cols:
                    order.append((r, c))
                    if len(order) == total:
                        return order
            dir_idx += 1
        step_len += 1
    return order


def infer_grid_shape(n_tiles: int, grid_cols: int = 0) -> tuple[int, int]:
    """根据视野总数自动推断最接近正方形的 `(rows, cols)` 网格尺寸。"""
    if grid_cols > 0:
        if n_tiles % grid_cols != 0:
            raise ValueError(f"视野数量 {n_tiles} 不能被指定列数 grid_cols={grid_cols} 整除")
        return n_tiles // grid_cols, grid_cols
    best_r = int(np.floor(np.sqrt(n_tiles)))
    while best_r > 1 and (n_tiles % best_r) != 0:
        best_r -= 1
    return best_r, n_tiles // best_r


def build_nominal_grid_positions(
    grid_shape: tuple[int, int],
    tile_hw: tuple[int, int],
    *,
    overlap: float | tuple[float, float] = 0.15,
    scan_order: str = "raster",
    step_hw: tuple[float, float] | None = None,
) -> np.ndarray:
    """计算光栅、蛇形或中心外扩螺旋扫描下各视野的标称载物台坐标 `(y0, x0)`。"""
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    h, w = int(tile_hw[0]), int(tile_hw[1])
    if scan_order not in {"raster", "snake", "spiral", "spiral_ccw", "spiral_cw"}:
        raise ValueError(f"不支持的扫描顺序 scan_order={scan_order!r}")

    if step_hw is not None:
        step_y, step_x = float(step_hw[0]), float(step_hw[1])
    else:
        if isinstance(overlap, (tuple, list)):
            ov_y, ov_x = float(overlap[0]), float(overlap[1])
        else:
            ov_y = ov_x = float(overlap)
        if not (0.0 <= ov_y < 0.9 and 0.0 <= ov_x < 0.9):
            raise ValueError(f"重叠比例 overlap 必须位于 [0, 0.9) 内，当前为 {overlap}")
        step_y = h * (1.0 - ov_y)
        step_x = w * (1.0 - ov_x)

    coords = np.zeros((rows * cols, 2), dtype=np.float64)
    if scan_order in {"spiral", "spiral_ccw", "spiral_cw"}:
        visit = generate_spiral_grid_order(rows, cols, clockwise=(scan_order == "spiral_cw"))
        for idx, (r, c) in enumerate(visit):
            coords[idx, 0] = r * step_y
            coords[idx, 1] = c * step_x
        return coords

    idx = 0
    for r in range(rows):
        col_iter = range(cols) if (scan_order == "raster" or r % 2 == 0) else range(cols - 1, -1, -1)
        for c in col_iter:
            coords[idx, 0] = r * step_y
            coords[idx, 1] = c * step_x
            idx += 1
    return coords


def unpack_tiles(tiles: Sequence[np.ndarray] | np.ndarray) -> tuple[list[np.ndarray], np.dtype]:
    """将 `(N, Y, X)` / `(N, Z, Y, X)` 栈数组或图块列表统一解包为同形列表，并返回原始位深。"""
    if isinstance(tiles, np.ndarray):
        if tiles.ndim not in (3, 4):
            raise ValueError(f"堆叠图块数组的维度必须为 (N, Y, X) 或 (N, Z, Y, X)，当前为 {tiles.shape}")
        tile_list = [tiles[i] for i in range(tiles.shape[0])]
        return tile_list, tiles.dtype

    tile_list = [np.asarray(t) for t in tiles]
    if not tile_list:
        raise ValueError("输入图块集合不能为空")
    shape0 = tile_list[0].shape
    if any(t.shape != shape0 for t in tile_list):
        raise ValueError("所有输入视野必须具有完全一致的尺寸 (Y, X) 或 (Z, Y, X)")
    return tile_list, tile_list[0].dtype


def cast_to_target_dtype(canvas: np.ndarray, orig_dtype: np.dtype, output_dtype: str | None) -> np.ndarray:
    """将 float32 融合画布安全截断并四舍五入回目标位深（uint8 / uint16 / float32 等）。"""
    target = np.dtype(orig_dtype if output_dtype is None else output_dtype)
    if target == np.uint8:
        return np.clip(np.rint(canvas), 0.0, 255.0).astype(np.uint8)
    if target == np.uint16:
        return np.clip(np.rint(canvas), 0.0, 65535.0).astype(np.uint16)
    return canvas.astype(target)


def interpolate_finite(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Interpolate only observed Z samples without spreading missing values."""
    va, vb = np.isfinite(a), np.isfinite(b)
    if va.all() and vb.all():
        return (1 - t) * a + t * b
    left, right = np.where(va, a, 0.0), np.where(vb, b, 0.0)
    out = (1 - t) * left + t * right
    out[va & ~vb] = a[va & ~vb]
    out[vb & ~va] = b[vb & ~va]
    out[~(va | vb)] = np.nan
    return out


def interpolate_volume_slice(vol: np.ndarray, z_src: float) -> np.ndarray:
    """Sample one Z-aligned plane, keeping the visibility decision separate."""
    u = float(np.clip(z_src, 0.0, len(vol) - 1))
    j = int(u)
    a = np.asarray(vol[j], dtype=np.float32)
    if u - j < 1e-4:
        return a
    return interpolate_finite(a, np.asarray(vol[j + 1], dtype=np.float32), u - j)


def geometric_coverage(
    pos_xy: np.ndarray,
    ht: int,
    wt: int,
    out_h: int,
    out_w: int,
    masks: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Bilinear footprint on the shifted canvas, independent of blend/Z weights."""
    cov = np.zeros((out_h, out_w), dtype=np.float32)
    for k, (y, x) in enumerate(pos_xy):
        iy, ix = int(np.floor(y)), int(np.floor(x))
        fy, fx = y - iy, x - ix
        valid = 1.0 if masks is None else masks[k]
        if max(fy, fx) < 1e-6:
            cov[iy : iy + ht, ix : ix + wt] += valid
            continue
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                if wy * wx:
                    target = cov[iy + dy : iy + dy + ht, ix + dx : ix + dx + wt]
                    block = valid if masks is None else valid[: target.shape[0], : target.shape[1]]
                    target += np.float32(wy * wx) * block
    return cov


def largest_inscribed_valid_bbox(covered_2d: np.ndarray) -> tuple[int, int, int, int]:
    """Largest all-covered half-open rectangle. Equal areas keep the first match."""
    covered_2d = np.asarray(covered_2d, dtype=bool)
    h, w = covered_2d.shape
    if covered_2d.all():
        return 0, h, 0, w
    heights = np.zeros(w, dtype=np.int32)
    area, best = 0, (0, 0, 0, 0)
    for bottom, row in enumerate(covered_2d, start=1):
        heights += 1
        heights[~row] = 0
        stack: list[tuple[int, int]] = []
        # A run of equal heights needs only its first column. Each bar is
        # pushed and popped at most once, even for a mask full of holes.
        changes = np.flatnonzero(heights[1:] != heights[:-1]) + 1
        for x in [0, *changes.tolist(), w]:
            start, bar = x, int(heights[x]) if x < w else 0
            while stack and stack[-1][1] > bar:
                start, height = stack.pop()
                if (x - start) * height > area:
                    area = (x - start) * height
                    best = bottom - height, bottom, start, x
            if bar and (not stack or stack[-1][1] < bar):
                stack.append((start, bar))
    return best
