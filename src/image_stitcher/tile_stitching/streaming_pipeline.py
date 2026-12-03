"""大体积 3D 显微多视野低内存磁盘流式拼接引擎。

为什么需要这一套流式流水线？
对于小尺寸 2D 或 3D 拼图（如 2×2、3×3、总未压缩体积 < 1.5 GB），直接全部读进内存交给
`run_tile_stitching()` 最快；但当数据达到 48 个视野 × 46 层 × 1920×1920（原始未压缩约 30 GB）
甚至更大时，一次性把所有视野载入内存会直接触发 OOM 或磁盘疯狂换页。

本模块严格复用 `tile_stitching` 的同一套核心物理算法（阶段 0 ~ 阶段 5 零重复实现），仅改变数据流调度：
1. **自适应在焦块选层**：快速抽样扫描全栈清晰度，自动定位包含最丰富样本结构的连续 Z 块（默认 11 层），
   无需任何写死的层号；
2. **在焦块高精度标定**：仅把该 11 层在焦块载入内存，完整运行阶段 0（模态识别与扫描拓扑判别）、
   阶段 1（初平场/初碗面）、阶段 2/3（3D RBNCC 配准与 Huber 弹簧网络位姿平差）和阶段 3.5（Z 对齐重叠区精修）；
3. **单遍磁盘 Z 流式融合写盘**：释放配准块后，使用 2 层滑动缓存惰性逐层读取原始 TIFF、按三维 Z 坐标线性重采样、
   执行阶段 4 光度/基线均衡与阶段 5 GPU/CPU 接缝融合，逐层直接写入 ImageJ 兼容 TIFF / BigTIFF，
   将主内存长期压在数 GB 内。
"""

from __future__ import annotations

import gc
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
import torch

from .flatfield_correction import (
    apply_vignetting_correction,
    estimate_additive_bowl_from_overlaps,
    estimate_vignetting,
    estimate_vignetting_from_overlaps,
)
from .grid_layout import (
    SUPPORTED_SCAN_ORDERS,
    build_nominal_grid_positions,
    cast_to_target_dtype,
    infer_grid_shape,
    largest_inscribed_valid_bbox,
)
from .modality import (
    MODALITY_FLUORESCENCE,
    MODALITY_QUANTITATIVE_PHASE,
    detect_imaging_modality,
    get_modality_policy,
    resolve_blend_mode,
)
from .photometry_equalizer import PhotometryResult, apply_photometry, equalize_photometry
from .pose_optimization import optimize_pose_graph
from .registration_3d import PairRegistration, register_overlapping_tiles, score_scan_topology
from .seam_blending import assemble_tiles_stitch

# 超过 3.0 GB 的输出自动启用 BigTIFF（标准 TIFF 协议上限为 4 GB）
BIGTIFF_THRESHOLD_BYTES = int(3.0 * (1024**3))


@dataclass(frozen=True)
class TileStackInfo:
    """一组输入视野文件的轻量化元信息（仅读文件头，不加载像素进内存）。"""

    n_tiles: int
    is_3d: bool
    z_dim: int
    raw_h: int
    raw_w: int
    orig_dtype: np.dtype
    estimated_float32_bytes: int
    all_tiff: bool


def _normalize_tiff_series_shape(shape: tuple[int, ...], path: Path) -> tuple[bool, int, int, int]:
    """将常见单通道 2D/3D TIFF 形状规整为 `(is_3d, z_dim, h, w)`。"""
    dims = tuple(int(d) for d in shape)
    if len(dims) == 2:
        return False, 1, dims[0], dims[1]
    if len(dims) == 3:
        if dims[0] == 1:
            return False, 1, dims[1], dims[2]
        # 2D 彩色相机导出的 (H, W, 3) / (H, W, 4) 明场 TIFF，交由 2D 内存模式规整为灰度后拼接
        if dims[2] in (3, 4) and dims[0] > 16 and dims[1] > 16:
            return False, 1, dims[0], dims[1]
        return True, dims[0], dims[1], dims[2]
    if len(dims) == 4:
        # 兼容仪器导出的单通道 (Z, 1, H, W) 或 (1, Z, H, W)
        squeezed = tuple(d for d in dims if d != 1)
        if len(squeezed) == 2:
            return False, 1, squeezed[0], squeezed[1]
        if len(squeezed) == 3:
            return True, squeezed[0], squeezed[1], squeezed[2]
    raise ValueError(
        f"仅支持单通道 2D (Y, X) 或 3D (Z, Y, X) 显微视野，文件 {path.name} 的形状为 {dims}。"
        "如为多通道数据，请先拆分为单通道目录或通过 --channel 指定通道。"
    )


def inspect_tiff_stack(tile_paths: Sequence[str | Path]) -> TileStackInfo:
    """只读 TIFF 文件头，校验全部视野尺寸一致并估算展开为 float32 后的内存体积。"""
    paths = [Path(p) for p in tile_paths]
    if not paths:
        raise ValueError("输入图块路径列表不能为空")

    first_info: tuple[bool, int, int, int] | None = None
    first_dtype: np.dtype | None = None
    for p in paths:
        with tifffile.TiffFile(str(p)) as tf:
            series = tf.series[0]
            info = _normalize_tiff_series_shape(tuple(series.shape), p)
            dtype = np.dtype(series.dtype)
        if first_info is None:
            first_info = info
            first_dtype = dtype
        elif info != first_info:
            raise ValueError(
                f"所有输入视野尺寸必须一致：首块为 {first_info[1:]}，但 {p.name} 为 {info[1:]}"
            )

    assert first_info is not None and first_dtype is not None
    is_3d, z_dim, raw_h, raw_w = first_info
    est_bytes = int(len(paths)) * int(z_dim) * int(raw_h) * int(raw_w) * 4
    return TileStackInfo(
        n_tiles=len(paths),
        is_3d=is_3d,
        z_dim=z_dim,
        raw_h=raw_h,
        raw_w=raw_w,
        orig_dtype=first_dtype,
        estimated_float32_bytes=est_bytes,
        all_tiff=True,
    )


def _read_tiff_plane(tf: tifffile.TiffFile, z_idx: int, z_dim: int) -> np.ndarray:
    """从已打开的 `TiffFile` 中读取指定 Z 层二维平面，兼容多 IFD 与单页三维序列。"""
    if len(tf.pages) >= z_dim:
        arr = tf.pages[z_idx].asarray()
    else:
        vol = tf.series[0].asarray()
        vol = np.squeeze(vol)
        arr = vol[z_idx] if vol.ndim == 3 else vol
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"读取到的 Z 切片不是二维灰度平面，实际形状为 {arr.shape}")
    return arr


class LazyZTileReader:
    """带受控滑动缓存的 3D TIFF 惰性切片读取器。

    每个视野最多只缓存最近 `cache_slices`（默认 2）层 float32 切片，
    保证单遍顺次流式扫描全栈时只需读取磁盘一次，同时把缓存内存锁在安全上限内。
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        z_dim: int,
        border_crop_px: int = 0,
        cache_slices: int = 2,
    ) -> None:
        self._paths = [Path(p) for p in paths]
        self._z_dim = int(z_dim)
        self._crop = int(border_crop_px)
        self._cache_slices = max(1, int(cache_slices))
        self._tfs: list[tifffile.TiffFile] = []
        self._cache: list[dict[int, np.ndarray]] = [{} for _ in self._paths]
        try:
            for p in self._paths:
                self._tfs.append(tifffile.TiffFile(str(p)))
        except Exception:
            self.close()
            raise

    def __enter__(self) -> LazyZTileReader:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def get_slice(self, tile_idx: int, z_idx: int) -> np.ndarray:
        """读取单个视野在整数层 `z_idx` 的 float32 平面（已按需裁边）。"""
        z_clamped = int(np.clip(z_idx, 0, self._z_dim - 1))
        cache = self._cache[tile_idx]
        if z_clamped in cache:
            return cache[z_clamped]

        arr = _read_tiff_plane(self._tfs[tile_idx], z_clamped, self._z_dim)
        c = self._crop
        if c > 0:
            arr = arr[c:-c, c:-c]
        arr_f = np.ascontiguousarray(arr, dtype=np.float32)

        while len(cache) >= self._cache_slices:
            oldest = min(cache.keys())
            del cache[oldest]
        cache[z_clamped] = arr_f
        return arr_f

    def get_interpolated_slice(self, tile_idx: int, z_src: float) -> np.ndarray:
        """按连续实数层坐标 `z_src` 线性插值读取当前视野切片，实现三维轴向无阶跃对齐。"""
        z_clamped = float(np.clip(z_src, 0.0, float(self._z_dim - 1)))
        z0 = int(np.floor(z_clamped))
        z1 = min(z0 + 1, self._z_dim - 1)
        wz = z_clamped - float(z0)
        s0 = self.get_slice(tile_idx, z0)
        if wz < 1e-4 or z1 == z0:
            return s0
        s1 = self.get_slice(tile_idx, z1)
        return ((1.0 - wz) * s0 + wz * s1).astype(np.float32)

    def close(self) -> None:
        """立即释放所有打开的文件句柄与内存切片缓存。"""
        for tf in self._tfs:
            try:
                tf.close()
            except Exception:
                pass
        self._tfs.clear()
        self._cache.clear()


def select_focus_z_slab(
    tile_paths: Sequence[str | Path],
    *,
    z_dim: int,
    border_crop_px: int = 0,
    max_reg_slices: int = 11,
) -> tuple[int, int]:
    """自适应检测 3D 体栈中纹理最清晰、信息最丰富的连续 Z 块 `[z_start, z_end)`。

    - 若总层数 `z_dim <= max_reg_slices`，直接使用全部层；
    - 否则从最多 6 个均匀分布的代表视野中抽样扫描约 16 个 Z 层，用降采样梯度能量寻找峰值焦带；
    - 若整栈清晰度几乎均匀（无显著单峰），确定性回退到正中间窗口，避免受随机噪声偏置。
    """
    win = max(1, min(int(max_reg_slices), int(z_dim)))
    if z_dim <= win:
        return 0, int(z_dim)

    paths = [Path(p) for p in tile_paths]
    n_tiles = len(paths)
    # 避开最外侧首尾两角，优先抽样网格内部代表视野
    if n_tiles <= 6:
        sample_tile_ids = list(range(n_tiles))
    else:
        sample_tile_ids = sorted(
            {int(round(x)) for x in np.linspace(n_tiles * 0.12, n_tiles * 0.88, 6)}
        )

    n_sample_z = min(int(z_dim), 16)
    sample_zs = np.unique(np.linspace(0, z_dim - 1, n_sample_z).round().astype(int))
    tile_curves: list[np.ndarray] = []

    for tid in sample_tile_ids:
        curve = np.zeros(len(sample_zs), dtype=np.float64)
        with tifffile.TiffFile(str(paths[tid])) as tf:
            for idx, z in enumerate(sample_zs):
                plane = _read_tiff_plane(tf, int(z), z_dim)
                if border_crop_px > 0:
                    plane = plane[border_crop_px:-border_crop_px, border_crop_px:-border_crop_px]
                step_y = max(1, plane.shape[0] // 256)
                step_x = max(1, plane.shape[1] // 256)
                sub = np.asarray(plane[::step_y, ::step_x], dtype=np.float32)
                if sub.shape[0] >= 2 and sub.shape[1] >= 2:
                    gy = float(np.mean(np.abs(np.diff(sub, axis=0))))
                    gx = float(np.mean(np.abs(np.diff(sub, axis=1))))
                    curve[idx] = gy + gx
        med = float(np.median(curve))
        if med > 1e-9:
            curve = curve / med
        tile_curves.append(curve)

    agg_sample = np.median(np.stack(tile_curves, axis=0), axis=0)
    full_scores = np.interp(np.arange(z_dim, dtype=np.float64), sample_zs.astype(np.float64), agg_sample)

    s_min = float(np.min(full_scores))
    s_max = float(np.max(full_scores))
    if s_max <= 1.05 * max(s_min, 1e-9):
        mid_start = (z_dim - win) // 2
        return int(mid_start), int(mid_start + win)

    cumsum = np.concatenate([[0.0], np.cumsum(full_scores)])
    window_sums = cumsum[win:] - cumsum[:-win]
    best_start = int(np.argmax(window_sums))
    return best_start, best_start + win


def connected_component_sizes(n_nodes: int, links: Sequence[PairRegistration]) -> list[int]:
    """统计有效配准边构成的位姿图连通分量大小（从大到小排序）。"""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for lk in links:
        if lk.valid:
            adj[lk.i].append(lk.j)
            adj[lk.j].append(lk.i)
    visited = [False] * n_nodes
    sizes: list[int] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        cnt = 0
        while q:
            u = q.popleft()
            cnt += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        sizes.append(cnt)
    return sorted(sizes, reverse=True)


def _compute_conservative_valid_bbox(
    pos_xy_shifted: np.ndarray,
    ht: int,
    wt: int,
    out_h: int,
    out_w: int,
) -> tuple[int, int, int, int]:
    """在逐层写盘前，根据求解后的二维坐标预计算 100% 满覆盖的最大内接矩形。"""
    cov = np.zeros((out_h, out_w), dtype=bool)
    for k in range(pos_xy_shifted.shape[0]):
        py = float(pos_xy_shifted[k, 0])
        px = float(pos_xy_shifted[k, 1])
        # 保守取向上取整起点、向下取整终点，确保亚像素插值边缘也绝不出现未覆盖黑线
        iy0 = max(0, int(np.ceil(py)))
        ix0 = max(0, int(np.ceil(px)))
        iy1 = min(out_h, int(np.floor(py)) + ht)
        ix1 = min(out_w, int(np.floor(px)) + wt)
        if iy1 > iy0 and ix1 > ix0:
            cov[iy0:iy1, ix0:ix1] = True
    return largest_inscribed_valid_bbox(cov)


def _downsample_for_preview(plane_2d: np.ndarray, max_side: int = 2048) -> np.ndarray:
    """将单张 2D 切片按需等比缩小到 `max_side` 以内，便于低内存生成快速预览图。"""
    h, w = plane_2d.shape
    longest = max(h, w)
    if longest <= max_side:
        return plane_2d.copy()
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(plane_2d.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA)


def _format_imagej_description(z_dim: int, z_step_um: float | None = None) -> str:
    """生成 Fiji / ImageJ 可直接识别三维 Z-stack 与物理层间距的 TIFF 描述头。"""
    lines = [
        "ImageJ=1.53c",
        f"images={z_dim}",
        "channels=1",
        f"slices={z_dim}",
        "frames=1",
        "hyperstack=true",
    ]
    if z_step_um is not None and z_step_um > 0.0:
        lines.extend(["unit=um", f"spacing={float(z_step_um):.6g}"])
    return "\n".join(lines) + "\n"


def _resolve_streaming_max_shift(
    max_shift_px: float | None,
    tile_hw: tuple[int, int],
    step_hw: tuple[float, float],
) -> float:
    """未显式指定搜索半径时，按裁边后的真实重叠带宽度自适应缩放（24~64 px）。"""
    if max_shift_px is not None:
        return float(max_shift_px)
    ov_y = max(float(tile_hw[0]) - float(step_hw[0]), 0.0)
    ov_x = max(float(tile_hw[1]) - float(step_hw[1]), 0.0)
    min_ov = min(ov_y, ov_x)
    return float(np.clip(0.30 * min_ov, 24.0, 64.0))


def _cast_slice_for_write(
    slice_float: np.ndarray,
    orig_dtype: np.dtype,
    output_dtype: str | None,
    *,
    ri_to_uint16: bool,
) -> np.ndarray:
    """将 float32 单层画布转换为目标磁盘位深；可选按 `(RI - 1.0) * 65535` 线性编码。"""
    if ri_to_uint16:
        return np.clip(np.rint((slice_float - 1.0) * 65535.0), 0.0, 65535.0).astype(np.uint16)
    return cast_to_target_dtype(slice_float, orig_dtype, output_dtype)


def run_streaming_3d_stitching(
    tile_paths: Sequence[str | Path],
    output_tif: str | Path,
    *,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    grid_shape: tuple[int, int] | None = None,
    grid_cols: int = 0,
    overlap: float | tuple[float, float] = 0.15,
    step_hw: tuple[float, float] | None = None,
    scan_order: str = "auto",
    modality: str = "auto",
    border_crop_px: int = 0,
    vignetting_mode: str = "auto",
    shading_normalization: str = "peak",
    shading_bounds: tuple[float, float] = (0.35, 1.25),
    estimate_dark: bool = True,
    flat_field: np.ndarray | None = None,
    dark_field: np.ndarray | None = None,
    register: bool = True,
    align_z: bool = True,
    max_shift_px: float | None = None,
    max_shift_z: int = 6,
    min_overlap_px: int = 10,
    min_rbncc: float = 0.25,
    min_psr: float = 6.0,
    stage_prior_weight: float = 1e-3,
    huber_clip_px: float = 2.5,
    huber_clip_z: float = 1.0,
    equalize_exposure: bool = True,
    photometry_mode: str = "auto",
    blend_mode: str = "auto",
    feather_fraction: float = 0.20,
    pyramid_levels: int = 5,
    baseline_mode: str = "preserve",
    fill_mode: str = "auto",
    crop_to_valid: bool = True,
    output_dtype: str | None = None,
    ri_to_uint16: bool = False,
    z_step_um: float | None = None,
    max_reg_slices: int = 11,
    device: str = "cpu",
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """执行大体积 3D TIFF 的低内存磁盘流式物理拼接，并直接写出 ImageJ 兼容 TIFF / BigTIFF。"""
    if baseline_mode not in {"preserve", "zero"}:
        raise ValueError(f"不支持的暗底基线模式 baseline_mode={baseline_mode!r}")
    if fill_mode not in {"auto", "zero", "median"}:
        raise ValueError(f"不支持的边角填充模式 fill_mode={fill_mode!r}")
    if scan_order not in SUPPORTED_SCAN_ORDERS:
        raise ValueError(f"不支持的扫描顺序 scan_order={scan_order!r}")

    def _emit(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    t_total_0 = time.perf_counter()
    paths = [Path(p) for p in tile_paths]
    stack_info = inspect_tiff_stack(paths)
    if not stack_info.is_3d:
        raise ValueError("流式 3D 拼接引擎仅面向三维 (Z, Y, X) TIFF 视野；二维图像请直接使用内存模式")

    n_tiles = stack_info.n_tiles
    z_dim = stack_info.z_dim
    raw_h, raw_w = stack_info.raw_h, stack_info.raw_w
    orig_dtype = stack_info.orig_dtype

    crop = int(border_crop_px)
    if crop < 0 or 2 * crop >= min(raw_h, raw_w) - 16:
        raise ValueError(f"裁边宽度 border_crop_px={crop} 超出单视野尺寸 ({raw_h}, {raw_w}) 合法范围")
    ht, wt = raw_h - 2 * crop, raw_w - 2 * crop
    tile_hw = (ht, wt)

    # 步骤 1：自适应定位最清晰在焦 Z 块，仅将该块载入内存做高精度标定
    reg_z_start, reg_z_end = select_focus_z_slab(
        paths, z_dim=z_dim, border_crop_px=crop, max_reg_slices=max_reg_slices
    )
    slab_depth = reg_z_end - reg_z_start
    _emit(f"正在加载在焦配准块 z={reg_z_start}..{reg_z_end - 1}（共 {slab_depth}/{z_dim} 层，{n_tiles} 个视野）...")

    t_load0 = time.perf_counter()
    slab_tiles: list[np.ndarray] = []
    for p in paths:
        with tifffile.TiffFile(str(p)) as tf:
            pages = []
            for z in range(reg_z_start, reg_z_end):
                plane = _read_tiff_plane(tf, z, z_dim)
                if crop > 0:
                    plane = plane[crop:-crop, crop:-crop]
                pages.append(plane)
        slab_tiles.append(np.stack(pages, axis=0).astype(orig_dtype, copy=False))
    t_load_slab = time.perf_counter() - t_load0

    # 阶段 0b：自动判别成像模态并取出显式策略配置
    resolved_modality, mod_stats = (
        detect_imaging_modality(slab_tiles) if modality == "auto" else (modality, {})
    )
    modality_policy = get_modality_policy(resolved_modality)

    # 阶段 0c：解析扫描网格、物理步距与扫描拓扑顺序
    topology_check: dict[str, Any] = {"requested_scan_order": scan_order}
    resolved_scan_order = scan_order
    if positions is None:
        resolved_grid = grid_shape if grid_shape is not None else infer_grid_shape(n_tiles, grid_cols=grid_cols)
        if resolved_grid[0] * resolved_grid[1] != n_tiles:
            raise ValueError(f"网格尺寸 grid_shape={resolved_grid} 与输入视野数 {n_tiles} 不匹配")

        if isinstance(overlap, (tuple, list)):
            ov_y, ov_x = float(overlap[0]), float(overlap[1])
        else:
            ov_y = ov_x = float(overlap)
        eff_step_hw = step_hw if step_hw is not None else (raw_h * (1.0 - ov_y), raw_w * (1.0 - ov_x))
        resolved_max_shift = _resolve_streaming_max_shift(max_shift_px, tile_hw, eff_step_hw)

        if scan_order == "auto" and resolved_grid[0] >= 2 and resolved_grid[1] >= 2:
            candidates = (
                ("raster", "snake", "spiral_ccw", "spiral_cw")
                if (resolved_grid[0] >= 3 or resolved_grid[1] >= 3)
                else ("raster", "snake")
            )
            best_order = "raster"
            best_score = -1.0
            best_xy: np.ndarray | None = None
            cand_scores: dict[str, float] = {}
            for cand in candidates:
                pos_c = build_nominal_grid_positions(
                    resolved_grid, tile_hw, overlap=overlap, scan_order=cand, step_hw=eff_step_hw
                )
                sc_c = score_scan_topology(
                    slab_tiles, pos_c, modality=resolved_modality, max_shift_px=resolved_max_shift, device=device
                )
                cand_scores[cand] = sc_c
                if sc_c > best_score:
                    best_score = sc_c
                    best_order = cand
                    best_xy = pos_c
            resolved_scan_order = best_order
            assert best_xy is not None
            nominal_xy = best_xy
            topology_check.update(
                {
                    "resolved_scan_order": resolved_scan_order,
                    "raster_score": cand_scores.get("raster", 0.0),
                    "snake_score": cand_scores.get("snake", 0.0),
                    "candidate_scores": cand_scores,
                }
            )
        else:
            resolved_scan_order = "raster" if scan_order == "auto" else scan_order
            nominal_xy = build_nominal_grid_positions(
                resolved_grid, tile_hw, overlap=overlap, scan_order=resolved_scan_order, step_hw=eff_step_hw
            )
            topology_check["resolved_scan_order"] = resolved_scan_order
        nominal_pos = (
            np.column_stack([np.zeros(n_tiles, dtype=np.float64), nominal_xy]) if align_z else nominal_xy
        )
    else:
        pos_in = np.asarray(positions, dtype=np.float64)
        if pos_in.ndim != 2 or pos_in.shape[0] != n_tiles or pos_in.shape[1] not in (2, 3):
            raise ValueError(f"positions 形状必须为 ({n_tiles}, 2) 或 ({n_tiles}, 3)，当前为 {pos_in.shape}")
        if align_z and pos_in.shape[1] == 2:
            nominal_pos = np.column_stack([np.zeros(n_tiles, dtype=np.float64), pos_in])
        elif (not align_z) and pos_in.shape[1] == 3:
            nominal_pos = pos_in[:, 1:3]
        else:
            nominal_pos = pos_in
        resolved_max_shift = float(32.0 if max_shift_px is None else max_shift_px)
        topology_check["resolved_scan_order"] = "explicit_positions"

    # 阶段 1：在焦块均值初平场/初碗面校正
    t_reg0 = time.perf_counter()
    slab_means = [np.mean(t, axis=0, dtype=np.float32) for t in slab_tiles]
    vig_profile = estimate_vignetting(
        slab_means,
        mode=vignetting_mode,
        modality=resolved_modality,
        normalization=shading_normalization,
        bounds=shading_bounds,
        estimate_dark=estimate_dark,
        flat_field=flat_field,
        dark_field=dark_field,
    )
    del slab_means
    corr_slab = [apply_vignetting_correction(t, vig_profile) for t in slab_tiles]

    # 阶段 2 & 3：3D RBNCC 相邻配准与多尺度 Huber 位姿图全局平差
    _emit(f"正在执行 3D 亚像素配准与全局位姿平差（模态：{modality_policy.label}，顺序：{resolved_scan_order}）...")
    if register and n_tiles > 1:
        links = register_overlapping_tiles(
            corr_slab,
            nominal_pos,
            modality=resolved_modality,
            align_z=align_z,
            max_shift_px=resolved_max_shift,
            max_shift_z=max_shift_z,
            min_overlap_px=min_overlap_px,
            min_rbncc=min_rbncc,
            min_psr=min_psr,
            device=device,
        )
        pose = optimize_pose_graph(
            nominal_pos,
            links,
            stage_prior_weight=stage_prior_weight,
            huber_clip_px=huber_clip_px,
            huber_clip_z=huber_clip_z,
        )
        opt_positions = pose.positions
        loop_rms = pose.loop_residual_rms
        loop_rms_xy = pose.loop_residual_rms_xy
        loop_rms_z = pose.loop_residual_rms_z
        clipped_links = pose.clipped_links
        pose_diag = pose.diagnostics
    else:
        links = (
            register_overlapping_tiles(
                corr_slab,
                nominal_pos,
                modality=resolved_modality,
                align_z=False,
                max_shift_px=resolved_max_shift,
                min_overlap_px=min_overlap_px,
                min_rbncc=min_rbncc,
                min_psr=min_psr,
                device=device,
            )
            if (equalize_exposure and n_tiles > 1)
            else []
        )
        opt_positions = nominal_pos.copy()
        loop_rms = loop_rms_xy = loop_rms_z = 0.0
        clipped_links = 0
        pose_diag = {"num_links": len(links), "valid_links": sum(1 for lk in links if lk.valid)}

    del corr_slab
    t_reg = time.perf_counter() - t_reg0

    valid_links = [lk for lk in links if lk.valid]
    comp_sizes = connected_component_sizes(n_tiles, links)

    if align_z and opt_positions.shape[1] == 3:
        pos_z_centered = opt_positions[:, 0] - float(np.median(opt_positions[:, 0]))
        pos_xy_raw = opt_positions[:, 1:3]
    else:
        pos_z_centered = np.zeros(n_tiles, dtype=np.float64)
        pos_xy_raw = opt_positions[:, 1:3] if opt_positions.shape[1] == 3 else opt_positions

    pos_xy_shifted = pos_xy_raw - np.min(pos_xy_raw, axis=0)
    out_h = int(np.ceil(np.max(pos_xy_shifted[:, 0]) + ht))
    out_w = int(np.ceil(np.max(pos_xy_shifted[:, 1]) + wt))
    if crop_to_valid:
        y0, y1, x0, x1 = _compute_conservative_valid_bbox(pos_xy_shifted, ht, wt, out_h, out_w)
    else:
        y0, y1, x0, x1 = 0, out_h, 0, out_w
    valid_bbox = (int(y0), int(y1), int(x0), int(x1))
    out_crop_h, out_crop_w = int(y1 - y0), int(x1 - x0)

    # 阶段 3.5：在轴向 Z 对齐后的中央在焦块均值上做样本无关重叠区平场 / 碗面精修
    n_avg = min(5, slab_depth)
    mid_start = reg_z_start + (slab_depth - n_avg) // 2
    z_aligned_means: list[np.ndarray] = []
    for k in range(n_tiles):
        acc = np.zeros((ht, wt), dtype=np.float32)
        for z_out in range(mid_start, mid_start + n_avg):
            z_shift = float(pos_z_centered[k]) if align_z else 0.0
            z_local = float(np.clip(z_out - z_shift - reg_z_start, 0.0, float(slab_depth - 1)))
            zi0 = int(np.floor(z_local))
            zi1 = min(zi0 + 1, slab_depth - 1)
            wz = z_local - float(zi0)
            s0 = slab_tiles[k][zi0].astype(np.float32, copy=False)
            if wz < 1e-4 or zi1 == zi0:
                acc += s0
            else:
                s1 = slab_tiles[k][zi1].astype(np.float32, copy=False)
                acc += (1.0 - wz) * s0 + wz * s1
        z_aligned_means.append((acc / float(n_avg)).astype(np.float32))
    del slab_tiles
    gc.collect()

    is_sparse_bg = bool(vig_profile.diagnostics.get("sparse_dark_bg", False))
    if register and flat_field is None and vignetting_mode != "none" and len(valid_links) >= 2:
        if resolved_modality == MODALITY_FLUORESCENCE:
            vig_profile = estimate_vignetting_from_overlaps(
                z_aligned_means,
                opt_positions,
                dark_offset=vig_profile.dark_offset,
                mode=vig_profile.mode,
                modality=resolved_modality,
                normalization=shading_normalization,
                bounds=shading_bounds,
                include_linear_tilt=(not is_sparse_bg),
            )
        elif resolved_modality == MODALITY_QUANTITATIVE_PHASE and vig_profile.correction_kind == "additive":
            vig_profile = estimate_additive_bowl_from_overlaps(
                z_aligned_means,
                opt_positions,
                modality=resolved_modality,
                normalization=shading_normalization,
            )

    resolved_blend_mode = resolve_blend_mode(
        blend_mode,
        resolved_modality,
        n_tiles=n_tiles,
        is_sparse_bg=is_sparse_bg,
    )

    # 预先在在焦均值上求解基准光度均衡（用于稀疏共聚焦全栈复用，以及空/暗层回退兜底）
    resolved_phot_mode = photometry_mode
    if resolved_phot_mode == "auto":
        resolved_phot_mode = (
            modality_policy.default_photometry_3d if z_dim > 1 else modality_policy.default_photometry_2d
        )
    if (not equalize_exposure) or n_tiles <= 1 or resolved_phot_mode == "none":
        resolved_phot_mode = "none"

    slab_phot: PhotometryResult
    if resolved_phot_mode != "none":
        z_aligned_corr = [apply_vignetting_correction(m, vig_profile) for m in z_aligned_means]
        slab_mode = "additive" if resolved_phot_mode == "additive_per_slice" else resolved_phot_mode
        slab_phot = equalize_photometry(
            z_aligned_corr,
            pos_xy_shifted,
            links=links,
            mode=slab_mode,
            modality=resolved_modality,
        )
        del z_aligned_corr
    else:
        slab_phot = PhotometryResult(
            gains=np.ones(n_tiles, dtype=np.float32),
            offsets=np.zeros(n_tiles, dtype=np.float32),
            mode="none",
            residual_rms=0.0,
            diagnostics={"active_photometric_pairs": 0},
        )
    del z_aligned_means
    gc.collect()

    # 步骤 2：逐层流式执行阶段 4 光度均衡 + 阶段 5 接缝融合并直接写入 TIFF / BigTIFF
    out_path = Path(output_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 仅对浮点型无标记定量折射率启用 (RI - 1.0) * 65535 编码，避免双模态批处理误伤荧光 uint16 通道
    apply_ri_u16 = bool(
        ri_to_uint16 and resolved_modality == MODALITY_QUANTITATIVE_PHASE and orig_dtype.kind == "f"
    )
    target_dtype = np.dtype(np.uint16 if apply_ri_u16 else (orig_dtype if output_dtype is None else output_dtype))
    est_out_bytes = int(z_dim) * int(out_crop_h) * int(out_crop_w) * int(target_dtype.itemsize)
    use_bigtiff = est_out_bytes >= BIGTIFF_THRESHOLD_BYTES
    desc_first = _format_imagej_description(z_dim, z_step_um=z_step_um)

    pedestal_scalar = (
        float(np.mean(vig_profile.dark_offset))
        if (
            baseline_mode == "preserve"
            and vig_profile.correction_kind == "multiplicative"
            and float(np.max(np.abs(vig_profile.dark_offset))) > 0.0
        )
        else 0.0
    )
    use_median_fill = (fill_mode == "median") or (
        fill_mode == "auto" and modality_policy.default_fill_mode == "median"
    )
    min_active_pairs_for_slice = max(2, len(valid_links) // 4)
    preview_z = int(np.clip((reg_z_start + reg_z_end) // 2, 0, z_dim - 1))
    preview_slice_2d: np.ndarray | None = None

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    _emit(
        f"开始逐层流式融合与写盘（{z_dim} 层 × {out_crop_h}×{out_crop_w} {target_dtype}，"
        f"融合={resolved_blend_mode}，BigTIFF={'是' if use_bigtiff else '否'}）..."
    )

    t_stream0 = time.perf_counter()
    phot_rms_list: list[float] = []
    per_slice_offsets: list[np.ndarray] = []
    with LazyZTileReader(paths, z_dim=z_dim, border_crop_px=crop, cache_slices=2) as reader:
        with tifffile.TiffWriter(str(out_path), bigtiff=use_bigtiff) as tw:
            for z_out in range(z_dim):
                if align_z:
                    raw_z = [
                        reader.get_interpolated_slice(k, float(z_out) - float(pos_z_centered[k]))
                        for k in range(n_tiles)
                    ]
                else:
                    raw_z = [reader.get_slice(k, z_out) for k in range(n_tiles)]

                corr_z = [apply_vignetting_correction(t, vig_profile) for t in raw_z]
                del raw_z

                if resolved_phot_mode == "none":
                    eq_z = corr_z
                    phot_rms_list.append(0.0)
                elif resolved_phot_mode == "additive_per_slice":
                    phot_z = equalize_photometry(
                        corr_z, pos_xy_shifted, links=links, mode="additive", modality=resolved_modality
                    )
                    eq_z = apply_photometry(corr_z, phot_z, inplace=True)
                    phot_rms_list.append(float(phot_z.residual_rms))
                    per_slice_offsets.append(phot_z.offsets.copy())
                elif resolved_phot_mode == "additive" or is_sparse_bg:
                    eq_z = apply_photometry(corr_z, slab_phot, inplace=True)
                    phot_rms_list.append(float(slab_phot.residual_rms))
                else:
                    phot_z = equalize_photometry(
                        corr_z, pos_xy_shifted, links=links, mode="multiplicative", modality=resolved_modality
                    )
                    if int(phot_z.diagnostics.get("active_photometric_pairs", 0)) < min_active_pairs_for_slice:
                        phot_z = slab_phot
                    eq_z = apply_photometry(corr_z, phot_z, inplace=True)
                    phot_rms_list.append(float(phot_z.residual_rms))

                canvas_f, weight_map = assemble_tiles_stitch(
                    eq_z,
                    pos_xy_shifted,
                    feather_fraction=feather_fraction,
                    mode=resolved_blend_mode,
                    pyramid_levels=pyramid_levels,
                    device=device,
                )
                del eq_z, corr_z

                covered = weight_map > 1e-6
                if pedestal_scalar > 0.0:
                    canvas_f = np.where(covered, canvas_f + pedestal_scalar, canvas_f)
                if use_median_fill and not bool(covered.all()):
                    bg_fill = float(np.median(canvas_f[covered])) if bool(covered.any()) else 0.0
                    canvas_f = np.where(covered, canvas_f, bg_fill)

                cropped = canvas_f[y0:y1, x0:x1]
                del canvas_f, weight_map, covered

                slice_out = _cast_slice_for_write(cropped, orig_dtype, output_dtype, ri_to_uint16=apply_ri_u16)
                del cropped

                if z_out == preview_z:
                    preview_slice_2d = _downsample_for_preview(slice_out, max_side=2048)

                tw.write(
                    slice_out,
                    photometric="minisblack",
                    description=desc_first if z_out == 0 else None,
                    metadata=None,
                )
                del slice_out

                # 仅在关键里程碑打印进度，避免刷屏
                if z_out == z_dim - 1 or (z_dim >= 12 and (z_out + 1) % max(1, z_dim // 5) == 0):
                    elapsed = time.perf_counter() - t_stream0
                    eta = (elapsed / (z_out + 1)) * (z_dim - 1 - z_out)
                    _emit(
                        f"  进度 {z_out + 1}/{z_dim} 层（已用 {elapsed:.1f}s，预计剩余 {eta:.1f}s）"
                    )

    t_stream = time.perf_counter() - t_stream0
    t_total = time.perf_counter() - t_total_0
    mean_rbncc = float(np.mean([lk.rbncc for lk in valid_links])) if valid_links else 0.0
    mean_psr = float(np.mean([lk.psr for lk in valid_links])) if valid_links else 0.0
    phot_rms = float(np.median(phot_rms_list)) if phot_rms_list else 0.0
    offsets_out = (
        np.stack(per_slice_offsets, axis=1).astype(np.float32) if per_slice_offsets else slab_phot.offsets.copy()
    )

    return {
        "outputs": {
            "image": None,
            "preview_slice": preview_slice_2d,
        },
        "scalars": {
            "mean_rbncc": float(np.clip(mean_rbncc, 0.0, 1.0)),
            "registered_pairs": int(len(valid_links)),
            "vignetting_peak_to_corner": float(np.clip(vig_profile.peak_to_corner, 0.5, 10.0)),
            "loop_residual_rms_xy": float(np.clip(loop_rms_xy, 0.0, 1000.0)),
            "loop_residual_rms_z": float(np.clip(loop_rms_z, 0.0, 1000.0)),
        },
        "diagnostics": {
            "version": "1.0.0",
            "engine": "streaming_3d",
            "device": device,
            "modality": resolved_modality,
            "modality_label": modality_policy.label,
            "modality_stats": mod_stats,
            "border_crop_px": crop,
            "topology_check": topology_check,
            "nominal_positions": nominal_pos.copy(),
            "positions": opt_positions.copy(),
            "gains": slab_phot.gains.copy(),
            "offsets": offsets_out,
            "photometry_mode": resolved_phot_mode,
            "blend_mode": resolved_blend_mode,
            "requested_blend_mode": blend_mode,
            "vignetting_mode": vig_profile.mode,
            "vignetting_kind": vig_profile.correction_kind,
            "shading": vig_profile.shading.copy(),
            "dark_offset": vig_profile.dark_offset.copy(),
            "additive_background": vig_profile.additive_background.copy(),
            "loop_residual_rms": float(loop_rms),
            "loop_residual_rms_xy": float(loop_rms_xy),
            "loop_residual_rms_z": float(loop_rms_z),
            "clipped_links": int(clipped_links),
            "photometric_rms": phot_rms,
            "mean_psr": float(mean_psr),
            "num_candidate_links": int(len(links)),
            "registered_pairs": int(len(valid_links)),
            "connected_components": comp_sizes,
            "valid_bbox": valid_bbox,
            "output_shape": [int(z_dim), int(out_crop_h), int(out_crop_w)],
            "output_dtype": str(target_dtype),
            "bigtiff": bool(use_bigtiff),
            "ri_to_uint16": bool(apply_ri_u16),
            "focus_z_slab": [int(reg_z_start), int(reg_z_end)],
            "preview_z_index": int(preview_z),
            "max_shift_px_used": float(resolved_max_shift),
            "timing_seconds": {
                "load_slab": round(t_load_slab, 3),
                "register_and_pose": round(t_reg, 3),
                "stream_blend_write": round(t_stream, 3),
                "total": round(t_total, 3),
            },
            "vignetting": vig_profile.diagnostics,
            "pose_graph": pose_diag,
            "links": [
                {
                    "i": lk.i,
                    "j": lk.j,
                    "shift_dz": lk.shift_dz,
                    "shift_dy": lk.shift_dy,
                    "shift_dx": lk.shift_dx,
                    "rbncc": lk.rbncc,
                    "psr": lk.psr,
                    "valid": lk.valid,
                }
                for lk in links
            ],
        },
    }
