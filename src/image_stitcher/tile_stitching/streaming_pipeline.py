"""大体积 3D 显微多视野低内存磁盘流式拼接引擎。

为什么需要这一套流式流水线？
对于小尺寸 2D 或 3D 拼图（如 2×2、3×3、总未压缩体积 < 1.5 GB），直接全部读进内存交给
`run_tile_stitching()` 最快；但当数据达到 48 个视野 × 46 层 × 1920×1920（原始未压缩约 30 GB）
甚至更大时，一次性把所有视野载入内存会直接触发 OOM 或磁盘疯狂换页。

本模块严格复用 `tile_stitching` 的同一套核心物理算法（阶段 0 ~ 阶段 5 零重复实现），仅改变数据流调度：
1. **自适应在焦块选层**：先交错抽样各视野的 Z 清晰度。粗扫无峰时只为一个代表视野补齐其余 Z 层。
2. **单副本在焦块高精度标定**：仅把该在焦块载入内存（并就地替换平场副本省去双倍内存），
   运行阶段 0（模态识别与带全分辨率兜底的扫描拓扑判别）、阶段 1~3（3D RBNCC 配准与 Huber 位姿平差）
   和阶段 3.5（Z 对齐重叠区精修）；
3. **单遍磁盘 Z 流式融合 + 原子写盘**：使用受控滑动缓存读取每层（兼容多 IFD 与单 IFD 内存映射/单次解码）、
   施加与内存路径一致的越界 Z 权重（`1e-3`）及 3 层滑动 Tikhonov Z 平滑、
   先写同目录临时文件并校验完整页数后再原子替换目标 TIFF / BigTIFF，失败绝不破坏旧文件。
"""

from __future__ import annotations

import gc
import os
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
import torch

from .axial_correction import (
    anchor_indices,
    axial_geometry,
    estimate_axial_bowl,
    phase_planes,
    photometry_indices,
    pose_radius_px,
)
from .flatfield_correction import (
    _project_lateral,
    apply_vignetting_correction,
    estimate_vignetting,
    estimate_vignetting_from_overlaps,
)
from .grid_layout import (
    SUPPORTED_SCAN_ORDERS,
    build_nominal_grid_positions,
    cast_to_target_dtype,
    geometric_coverage,
    infer_grid_shape,
    interpolate_finite,
    interpolate_volume_slice,
    largest_inscribed_valid_bbox,
)
from .modality import (
    MODALITY_FLUORESCENCE,
    MODALITY_QUANTITATIVE_PHASE,
    detect_imaging_modality,
    get_modality_policy,
    resolve_blend_mode,
    resolve_uncertain_modality,
    should_enforce_nonnegative_poisson,
)
from .periodic_dewrap import (
    PeriodicRieszDewrapPlan,
    aggregate_per_slice_riesz_diagnostics,
)
from .photometry_equalizer import PhotometryResult, apply_photometry, equalize_photometry, smooth_offsets
from .pose_optimization import optimize_pose_graph
from .registration_3d import (
    PairRegistration,
    nominal_overlap_links,
    register_overlapping_tiles,
    resolve_auto_scan_order,
)
from .seam_blending import assemble_tiles_stitch

# 超过 3.0 GB 的输出自动启用 BigTIFF（标准 TIFF 协议上限为 4 GB）
BIGTIFF_THRESHOLD_BYTES = int(3.0 * (1024**3))
TIFF_SUFFIXES = (".tif", ".tiff")


@dataclass(frozen=True)
class TiffSeriesLayout:
    """单个 TIFF 文件主序列的维度、色彩布局与读盘方式描述。"""

    is_3d: bool
    z_dim: int
    raw_h: int
    raw_w: int
    dtype: np.dtype
    is_rgb: bool
    rgb_layout: str  # "none" | "interleaved" | "planar"
    axes: str
    multi_ifd: bool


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
    is_rgb: bool = False


def classify_tiff_file(path: str | Path) -> TiffSeriesLayout:
    """依据 `series.axes` 与光度标签精确解析 TIFF 是 2D 灰度、2D 彩色 RGB、单通道 3D 还是多通道图像。"""
    p = Path(path)
    with tifffile.TiffFile(str(p)) as tf:
        series = tf.series[0]
        axes = str(series.axes).upper()
        shape = tuple(int(d) for d in series.shape)
        dtype = np.dtype(series.dtype)
        photometric = tf.pages[0].photometric if len(tf.pages) > 0 else None
        n_pages = len(tf.pages)

    # 1. 显式识别 2D 彩色 RGB/RGBA（含常规交错 YXS 与平面分储 SYX），绝不把 3 个颜色平面误当成 3 层 Z
    is_rgb_phot = photometric == tifffile.PHOTOMETRIC.RGB
    if axes == "YXS" or (is_rgb_phot and len(shape) == 3 and shape[2] in (3, 4) and shape[0] > 16 and shape[1] > 16):
        if len(shape) != 3 or shape[2] not in (3, 4):
            raise ValueError(f"不支持的彩色 TIFF 形状 {shape}（axes={axes!r}）：{p.name}")
        return TiffSeriesLayout(
            is_3d=False,
            z_dim=1,
            raw_h=shape[0],
            raw_w=shape[1],
            dtype=dtype,
            is_rgb=True,
            rgb_layout="interleaved",
            axes=axes,
            multi_ifd=False,
        )
    if axes == "SYX" or (is_rgb_phot and len(shape) == 3 and shape[0] in (3, 4) and shape[1] > 16 and shape[2] > 16):
        if len(shape) != 3 or shape[0] not in (3, 4):
            raise ValueError(f"不支持的平面分储彩色 TIFF 形状 {shape}（axes={axes!r}）：{p.name}")
        return TiffSeriesLayout(
            is_3d=False,
            z_dim=1,
            raw_h=shape[1],
            raw_w=shape[2],
            dtype=dtype,
            is_rgb=True,
            rgb_layout="planar",
            axes=axes,
            multi_ifd=False,
        )

    # 2. 拒绝非 RGB 的多通道或多时间帧体栈，给出清晰指引而不静默拼错轴
    if "S" in axes:
        raise ValueError(
            f"不支持高维彩色样本 TIFF（axes={axes!r}, shape={shape}）：{p.name}。"
            "目前仅支持单通道 2D/3D 或 2D RGB 显微图像。"
        )
    if "C" in axes and shape[axes.index("C")] > 1:
        raise ValueError(
            f"检测到多通道 TIFF（axes={axes!r}, shape={shape}）：{p.name}。"
            "当前拼接流程面向单通道 2D/3D 视野，请先拆分为单通道文件再拼接。"
        )
    if "T" in axes and shape[axes.index("T")] > 1 and any(a in axes for a in ("Z", "I", "Q")):
        z_ax = next(a for a in ("Z", "I", "Q") if a in axes)
        if shape[axes.index(z_ax)] > 1:
            raise ValueError(
                f"检测到多时间帧三维 TIFF（axes={axes!r}, shape={shape}）：{p.name}，请先按时间帧拆分后再拼接。"
            )

    # 3. 规整单通道 2D (Y, X) 或 3D (Z, Y, X)，自动压缩多余的长度为 1 的轴
    kept = [(ax, dim) for ax, dim in zip(axes, shape, strict=False) if dim != 1 or ax in ("Y", "X")]
    kept_dims = tuple(dim for _, dim in kept)
    if len(kept_dims) == 2:
        return TiffSeriesLayout(
            is_3d=False,
            z_dim=1,
            raw_h=kept_dims[0],
            raw_w=kept_dims[1],
            dtype=dtype,
            is_rgb=False,
            rgb_layout="none",
            axes=axes,
            multi_ifd=False,
        )
    if len(kept_dims) == 3:
        z_dim, raw_h, raw_w = kept_dims
        if z_dim <= 1:
            return TiffSeriesLayout(
                is_3d=False,
                z_dim=1,
                raw_h=raw_h,
                raw_w=raw_w,
                dtype=dtype,
                is_rgb=False,
                rgb_layout="none",
                axes=axes,
                multi_ifd=False,
            )
        return TiffSeriesLayout(
            is_3d=True,
            z_dim=z_dim,
            raw_h=raw_h,
            raw_w=raw_w,
            dtype=dtype,
            is_rgb=False,
            rgb_layout="none",
            axes=axes,
            multi_ifd=(n_pages >= z_dim),
        )

    raise ValueError(
        f"仅支持单通道 2D (Y, X) 或 3D (Z, Y, X) 显微视野，文件 {p.name} 的布局为 axes={axes!r}, shape={shape}。"
    )


def inspect_tiff_stack(tile_paths: Sequence[str | Path]) -> TileStackInfo:
    """只读 TIFF 文件头，校验全部视野尺寸与布局一致，并估算展开为 float32 后的内存体积。"""
    paths = [Path(p) for p in tile_paths]
    if not paths:
        raise ValueError("输入图块路径列表不能为空")

    first_layout: TiffSeriesLayout | None = None
    for p in paths:
        layout = classify_tiff_file(p)
        if first_layout is not None and layout.dtype != first_layout.dtype:
            raise ValueError(f"视野数据类型不一致，首块为 {first_layout.dtype}，但 {p.name} 为 {layout.dtype}")
        if first_layout is None:
            first_layout = layout
        elif (layout.is_3d, layout.z_dim, layout.raw_h, layout.raw_w, layout.is_rgb) != (
            first_layout.is_3d,
            first_layout.z_dim,
            first_layout.raw_h,
            first_layout.raw_w,
            first_layout.is_rgb,
        ):
            raise ValueError(
                "所有输入视野尺寸与维度必须一致："
                f"首块为 ({first_layout.z_dim}, {first_layout.raw_h}, {first_layout.raw_w})，"
                f"但 {p.name} 为 ({layout.z_dim}, {layout.raw_h}, {layout.raw_w})"
            )

    assert first_layout is not None
    est_bytes = int(len(paths)) * int(first_layout.z_dim) * int(first_layout.raw_h) * int(first_layout.raw_w) * 4
    return TileStackInfo(
        n_tiles=len(paths),
        is_3d=first_layout.is_3d,
        z_dim=first_layout.z_dim,
        raw_h=first_layout.raw_h,
        raw_w=first_layout.raw_w,
        orig_dtype=first_layout.dtype,
        estimated_float32_bytes=est_bytes,
        all_tiff=True,
        is_rgb=first_layout.is_rgb,
    )


class _SingleTileZAccessor:
    """单个 3D TIFF 的最优切片访问器：多 IFD 逐页直读；单 IFD 优先零拷贝 memmap，压缩单 IFD 仅解码一次。"""

    def __init__(self, path: Path, z_dim: int) -> None:
        self.path = path
        self.z_dim = int(z_dim)
        self._tf: tifffile.TiffFile | None = tifffile.TiffFile(str(path))
        self._multi_ifd = len(self._tf.pages) >= self.z_dim
        self._memmap: np.ndarray | None = None
        self._decoded_vol: np.ndarray | None = None

        if not self._multi_ifd:
            try:
                mm = tifffile.memmap(str(path), mode="r")
                mm_sq = np.squeeze(mm)
                if mm_sq.ndim == 3 and mm_sq.shape[0] == self.z_dim:
                    self._memmap = mm_sq
            except Exception:
                self._memmap = None

    def read_plane_raw(self, z_idx: int) -> np.ndarray:
        """读取指定 Z 层二维平面（原始位深，返回独立拷贝或切片视图由上层安全复制）。"""
        z_clamped = int(np.clip(z_idx, 0, self.z_dim - 1))
        if self._multi_ifd:
            assert self._tf is not None
            arr = self._tf.pages[z_clamped].asarray()
        elif self._memmap is not None:
            arr = self._memmap[z_clamped]
        else:
            if self._decoded_vol is None:
                assert self._tf is not None
                vol = np.squeeze(self._tf.series[0].asarray())
                self._decoded_vol = vol
            arr = self._decoded_vol[z_clamped] if self._decoded_vol.ndim == 3 else self._decoded_vol

        if arr.ndim > 2:
            arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"读取到的 Z 切片不是二维灰度平面（{self.path.name}）：形状为 {arr.shape}")
        return arr

    def close(self) -> None:
        self._memmap = None
        self._decoded_vol = None
        if self._tf is not None:
            try:
                self._tf.close()
            except Exception:
                pass
            self._tf = None


_DEFAULT_RESIDENT_BUDGET_BYTES = 2 * (1024**3)


class SingleIfdBudgetCache:
    """跨标定与流式融合全流程共享的单一有界 LRU 解码整卷预算管理器。

    - 整个 `run_streaming_3d_stitching` 生命周期仅持有一份全局预算（默认 2 GiB），
      彻底避免标定与融合各自维护独立缓存导致合计超预算；
    - 单卷字节数超过 `budget_bytes` 时拒绝长期常驻（严格遵守 `total_bytes <= budget_bytes`）。
    """

    def __init__(self, budget_bytes: int = _DEFAULT_RESIDENT_BUDGET_BYTES) -> None:
        self.budget_bytes = max(0, int(budget_bytes))
        self._items: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._total_bytes = 0
        self._sequential = False

    def begin_sequential_scan(self) -> None:
        """逐 Z 循环访问全部视野时固定常驻子集，避免每次缺页淘汰下一个要读的卷。"""
        self._sequential = True

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __contains__(self, path: object) -> bool:
        return path in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, path: Path) -> np.ndarray:
        self._items.move_to_end(path)
        return self._items[path]

    def store(self, path: Path, vol: np.ndarray) -> bool:
        nbytes = int(vol.nbytes)
        if self._sequential and path not in self._items and self._total_bytes + nbytes > self.budget_bytes:
            return False
        if path in self._items:
            old = self._items.pop(path)
            self._total_bytes -= int(old.nbytes)
        if nbytes > self.budget_bytes:
            return False
        while self._items and (self._total_bytes + nbytes > self.budget_bytes):
            _, evicted = self._items.popitem(last=False)
            self._total_bytes -= int(evicted.nbytes)
        self._items[path] = vol
        self._total_bytes += nbytes
        return True

    def clear(self) -> None:
        self._items.clear()
        self._total_bytes = 0
        self._sequential = False


def _store_resident_bounded(
    resident: SingleIfdBudgetCache | dict[Path, np.ndarray],
    path: Path,
    vol: np.ndarray,
    *,
    budget_bytes: int = _DEFAULT_RESIDENT_BUDGET_BYTES,
) -> bool:
    """将单 IFD 压缩整卷写入全局有界 LRU 常驻缓存，严格满足总字节数不超过预算上限。"""
    if isinstance(resident, SingleIfdBudgetCache):
        return resident.store(path, vol)
    nbytes = int(vol.nbytes)
    if nbytes > budget_bytes:
        return False
    cur_bytes = sum(int(v.nbytes) for k, v in resident.items() if k != path)
    if path in resident:
        resident.pop(path, None)
    while resident and (cur_bytes + nbytes > budget_bytes):
        first_key = next(iter(resident))
        evicted = resident.pop(first_key)
        cur_bytes -= int(evicted.nbytes)
    resident[path] = vol
    return True


@contextmanager
def _calibration_reader(
    path: Path,
    depth: int,
    resident: SingleIfdBudgetCache | dict[Path, np.ndarray],
    *,
    budget_bytes: int = _DEFAULT_RESIDENT_BUDGET_BYTES,
):
    """Retain only volumes which tifffile cannot decode one Z plane at a time (within global RAM budget)."""
    if path in resident:
        yield resident[path].__getitem__
        return
    acc = _SingleTileZAccessor(path, depth)
    try:
        yield acc.read_plane_raw
        if acc._decoded_vol is not None:
            vol = acc._decoded_vol
            acc._decoded_vol = None
            _store_resident_bounded(resident, path, vol, budget_bytes=budget_bytes)
    finally:
        acc.close()


class LazyZTileReader:
    """带受控滑动缓存与全局单 IFD 内存预算的 3D TIFF 惰性切片读取器。

    - 多 IFD TIFF 逐页读取；单 IFD 无压缩 TIFF 走 OS 内存映射；
    - 压缩单 IFD TIFF 接入全局 `SingleIfdBudgetCache`，单卷超预算绝不常驻，预算内复用不重复解码；
    - 写入缓存前始终创建独立的 float32 拷贝，绝不通过数组视图锁死整卷内存；
    - 默认保留最近 `cache_slices`（2~3）层，单遍流式扫描全栈时每个磁盘页仅读取一次。
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        z_dim: int,
        border_crop_px: int = 0,
        cache_slices: int = 2,
        plane_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        resident_budget_bytes: int = _DEFAULT_RESIDENT_BUDGET_BYTES,
        shared_resident: SingleIfdBudgetCache | None = None,
    ) -> None:
        self._paths = [Path(p) for p in paths]
        self._z_dim = int(z_dim)
        self._crop = int(border_crop_px)
        self._cache_slices = max(1, int(cache_slices))
        self._plane_transform = plane_transform
        self._owns_resident = shared_resident is None
        self._shared_resident = (
            shared_resident
            if shared_resident is not None
            else SingleIfdBudgetCache(budget_bytes=resident_budget_bytes)
        )
        self._accessors: list[_SingleTileZAccessor] = []
        self._cache: list[dict[int, np.ndarray]] = [{} for _ in self._paths]
        try:
            for p in self._paths:
                self._accessors.append(_SingleTileZAccessor(p, self._z_dim))
        except Exception:
            self.close()
            raise

    def __enter__(self) -> LazyZTileReader:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def get_slice(self, tile_idx: int, z_idx: int) -> np.ndarray:
        """读取单个视野在整数层 `z_idx` 的独立 float32 平面（已按需裁边）。"""
        z_clamped = int(np.clip(z_idx, 0, self._z_dim - 1))
        cache = self._cache[tile_idx]
        if z_clamped in cache:
            return cache[z_clamped]

        path = self._paths[tile_idx]
        if path in self._shared_resident:
            vol = self._shared_resident[path]
            arr = vol[z_clamped] if vol.ndim == 3 else vol
        else:
            acc = self._accessors[tile_idx]
            arr = acc.read_plane_raw(z_clamped)
            if acc._decoded_vol is not None:
                # 立即接管解码整卷到统一全局有界预算管理器；单卷超预算则仅取当前切片后立即释放整卷
                vol = acc._decoded_vol
                acc._decoded_vol = None
                self._shared_resident.store(path, vol)
        if self._plane_transform is not None:
            # 线性裁边前预处理（如周期 FFT Riesz 边界去卷绕）：每张磁盘页仅变换一次，随后立即裁边缓存
            arr = self._plane_transform(arr)
        c = self._crop
        if c > 0:
            arr = arr[c:-c, c:-c]
        # 强制独立拷贝，防止单 IFD float32 视图长期钉住整卷大数组内存
        arr_f = np.array(arr, dtype=np.float32, copy=True, order="C")

        while len(cache) >= self._cache_slices:
            oldest = min(cache.keys())
            del cache[oldest]
        cache[z_clamped] = arr_f
        return arr_f

    def get_interpolated_slice(self, tile_idx: int, z_src: float) -> tuple[np.ndarray, bool]:
        """按连续实数层坐标 `z_src` 线性插值读取当前视野切片，并返回是否在有效层范围内。"""
        in_bounds = (-0.5 <= float(z_src)) and (float(z_src) <= float(self._z_dim - 1) + 0.5)
        z_clamped = float(np.clip(z_src, 0.0, float(self._z_dim - 1)))
        z0 = int(np.floor(z_clamped))
        z1 = min(z0 + 1, self._z_dim - 1)
        wz = z_clamped - float(z0)
        s0 = self.get_slice(tile_idx, z0)
        if wz < 1e-4 or z1 == z0:
            return s0, in_bounds
        s1 = self.get_slice(tile_idx, z1)
        return interpolate_finite(s0, s1, wz), in_bounds

    def close(self) -> None:
        """立即释放所有文件句柄、内存映射与切片缓存。"""
        for acc in self._accessors:
            acc.close()
        self._accessors.clear()
        self._cache.clear()
        if self._owns_resident:
            self._shared_resident.clear()


def _focus_sample(plane: np.ndarray, border_crop_px: int, target_dim: int) -> np.ndarray:
    if border_crop_px > 0:
        plane = plane[border_crop_px:-border_crop_px, border_crop_px:-border_crop_px]
    step_y = max(1, plane.shape[0] // target_dim)
    step_x = max(1, plane.shape[1] // target_dim)
    return np.asarray(plane[::step_y, ::step_x], dtype=np.float32)


def _plane_focus_score(plane: np.ndarray, border_crop_px: int, target_dim: int = 256) -> float:
    """计算单层二维切片的降采样梯度清晰度得分（对直流偏置、单点热噪声与非有限值均稳健）。"""
    sub = _focus_sample(plane, border_crop_px, target_dim)
    if sub.shape[0] < 2 or sub.shape[1] < 2:
        return 0.0
    dy = np.abs(np.diff(sub, axis=0))
    dx = np.abs(np.diff(sub, axis=1))
    if bool(np.all(np.isfinite(sub))):
        return float(np.mean(dy) + np.mean(dx))
    fin_y = dy[np.isfinite(dy)]
    fin_x = dx[np.isfinite(dx)]
    gy = float(np.mean(fin_y)) if fin_y.size > 0 else 0.0
    gx = float(np.mean(fin_x)) if fin_x.size > 0 else 0.0
    return gy + gx


def focus_anchor_in_slab(slabs: Sequence[np.ndarray]) -> int:
    """Find the sharp plane inside the loaded registration slab, without any I/O."""
    depth = len(slabs[0])
    scores = np.median(
        [[_plane_focus_score(plane, 0) for plane in tile] for tile in slabs],
        axis=0,
    )
    if scores.max() <= 1.05 * np.median(scores):
        return depth // 2
    return int(np.argmax(scores))


def _score_focus_batch(
    read: Callable[[int], np.ndarray], zs: Sequence[int], crop: int, target_dim: int
) -> tuple[np.ndarray, bool]:
    """复用首个探针判断是否存在空间相关结构，不增加读盘。"""
    scores = np.empty(len(zs), dtype=np.float64)
    structured = False
    for i, z in enumerate(zs):
        plane = read(int(z))
        scores[i] = _plane_focus_score(plane, crop, target_dim)
        if i == 0 and scores[i] > 1e-9:
            sample = _focus_sample(plane, crop, target_dim)
            if not np.all(np.isfinite(sample)):
                continue
            # 独立噪声的邻差均方约为 2 var(I)。只对相邻像素强相关的平稳内容缩减补扫。
            sample = sample.astype(np.float64)
            variance = np.var(sample)
            dy, dx = np.diff(sample, axis=0), np.diff(sample, axis=1)
            structured = bool(np.mean(dy * dy) + np.mean(dx * dx) < 2 * variance)
    return scores, structured


def _select_focus_slab_generic(
    n_tiles: int,
    z_dim: int,
    read_score_batch: Callable[[int, Sequence[int], int], np.ndarray | tuple[np.ndarray, bool]],
    *,
    max_reg_slices: int = 11,
) -> tuple[int, int, bool]:
    """统一的自适应在焦连续 Z 块定位核心（内存与磁盘流式引擎共用同一采样与加密策略）。"""
    win = max(1, min(int(max_reg_slices), int(z_dim)))
    if z_dim <= win or n_tiles <= 0:
        return 0, int(z_dim), False

    if n_tiles <= 6:
        sample_tile_ids = list(range(n_tiles))
    else:
        sample_tile_ids = sorted({int(round(x)) for x in np.linspace(n_tiles * 0.12, n_tiles * 0.88, 6)})

    n_sample_z = min(int(z_dim), 16)
    sample_zs = [int(z) for z in np.unique(np.linspace(0, z_dim - 1, n_sample_z).round().astype(int))]
    # 保留居中代表视野与锚点视野（t_pos==1）在原始粗网格上以保证既有命中零回归，其余视野交错偏移提升覆盖
    rep_pos = len(sample_tile_ids) // 2
    anchor_pos = 1 if len(sample_tile_ids) >= 3 and rep_pos != 1 else rep_pos
    sampled_zs_per_tile: list[list[int]] = []
    sampled_scores_per_tile: list[np.ndarray] = []
    curves = []
    all_structured = True
    for t_pos, tid in enumerate(sample_tile_ids):
        if t_pos in (rep_pos, anchor_pos):
            zs = np.asarray(sample_zs)
        else:
            shift = round((rep_pos - t_pos) * z_dim / (len(sample_tile_ids) * n_sample_z))
            if shift == 0:
                shift = 1 if t_pos < rep_pos else -1
            zs = np.clip(np.asarray(sample_zs) + shift, 0, z_dim - 1)
        zs_list = zs.tolist()
        batch = read_score_batch(tid, zs_list, 256)
        scores, structured = batch if isinstance(batch, tuple) else (batch, False)
        all_structured &= structured
        sampled_zs_per_tile.append(zs_list)
        sampled_scores_per_tile.append(scores)
        curves.append(np.interp(np.arange(z_dim), zs, scores))

    def _aggregate_and_check(curves: np.ndarray) -> tuple[np.ndarray, bool]:
        levels = np.median(curves, axis=1, keepdims=True)
        normed = curves / np.where(levels > 1e-9, levels, 1.0)
        # 先移除各视野沿 Z 的基线。否则非零固定图案在中位数聚合时可能削平孤峰。
        medians = np.median(normed, axis=1)
        agg = np.median(normed - medians[:, None], axis=0)
        if len(normed) > 1 and float(np.max(agg)) > 0.05 * max(float(np.median(medians)), 1e-9):
            return agg, True

        # 多数视野平坦时单独检验各代表视野。孤峰须显著高于读噪起伏。
        mad = np.median(np.abs(normed - medians[:, None]), axis=1)
        peaks = np.max(normed, axis=1)
        valid = (peaks > 1.05 * np.maximum(medians, 1e-9)) & (peaks > medians + 5 * 1.4826 * mad)
        if np.any(valid):
            best = int(np.argmax(np.where(valid, peaks - medians, -np.inf)))
            return normed[best], True
        return agg, False

    full_scores, has_coarse_peak = _aggregate_and_check(np.stack(curves))
    if not has_coarse_peak:
        # 只有各代表视野均有空间相关结构且轴向稳定时，才将补扫限制为单个视野。
        # 固定图案或读噪可产生平坦的非零梯度，单凭正基线无法排除空白视野。
        probes = np.stack(sampled_scores_per_tile)
        spread = np.ptp(probes, axis=1)
        candidate_order = np.argsort(-spread, kind="stable")
        if all_structured and np.all(spread <= 0.05 * np.median(probes, axis=1)):
            candidate_order = candidate_order[:1]
        found_dense = False
        for cand_pos in candidate_order:
            cand_tid = sample_tile_ids[cand_pos]
            cand_zs = sampled_zs_per_tile[cand_pos]
            cand_scores = sampled_scores_per_tile[cand_pos]
            cand_set = set(cand_zs)
            extra = [z for z in range(int(z_dim)) if z not in cand_set]
            full_cand = np.empty(int(z_dim), dtype=np.float64)
            for z_i, val in zip(cand_zs, cand_scores, strict=True):
                full_cand[z_i] = val
            if extra:
                # 与粗采样使用同一空间步长，避免把分辨率变化当作 Z 向峰值。
                batch = read_score_batch(cand_tid, extra, 256)
                extra_scores = batch[0] if isinstance(batch, tuple) else batch
                for z_i, val in zip(extra, extra_scores, strict=True):
                    full_cand[z_i] = val
            agg_dense, has_dense_peak = _aggregate_and_check(full_cand[None, :])
            if has_dense_peak:
                full_scores = agg_dense
                found_dense = True
                break
        if not found_dense:
            mid_start = (z_dim - win) // 2
            return mid_start, mid_start + win, True

    cumsum = np.concatenate([[0.0], np.cumsum(full_scores)])
    window_sums = cumsum[win:] - cumsum[:-win]
    best_start = int(np.argmax(window_sums))
    return best_start, best_start + win, False


def calibration_indices(start: int, end: int, valid_z: np.ndarray) -> np.ndarray:
    """Same central, Z-aligned photometry sample for resident and disk volumes."""
    count = min(5, end - start)
    first = start + (end - start - count) // 2
    return photometry_indices(np.arange(first, first + count), valid_z)


def select_focus_z_slab_from_volumes(
    volumes: Sequence[np.ndarray],
    *,
    border_crop_px: int = 0,
    max_reg_slices: int = 11,
) -> tuple[int, int, bool]:
    """对内存中的 3D 体栈列表定位最在焦连续 Z 块，返回 `(z_start, z_end, used_uniform_fallback)`。"""
    if not volumes:
        return 0, 0, False
    z_dim = int(volumes[0].shape[0])

    def _score_mem(tid: int, zs: Sequence[int], target_dim: int) -> tuple[np.ndarray, bool]:
        return _score_focus_batch(volumes[tid].__getitem__, zs, border_crop_px, target_dim)

    return _select_focus_slab_generic(len(volumes), z_dim, _score_mem, max_reg_slices=max_reg_slices)


def _select_focus_z_slab_with_info(
    tile_paths: Sequence[str | Path],
    *,
    z_dim: int,
    border_crop_px: int = 0,
    max_reg_slices: int = 11,
    resident: SingleIfdBudgetCache | dict[Path, np.ndarray] | None = None,
) -> tuple[int, int, bool]:
    """自适应定位最在焦连续 Z 块，返回 `(z_start, z_end, used_uniform_fallback)`。"""
    paths = [Path(p) for p in tile_paths]
    if resident is None:
        resident = SingleIfdBudgetCache()

    def _score_disk(tid: int, zs: Sequence[int], target_dim: int) -> tuple[np.ndarray, bool]:
        with _calibration_reader(paths[tid], z_dim, resident) as read:
            return _score_focus_batch(read, zs, border_crop_px, target_dim)

    return _select_focus_slab_generic(len(paths), int(z_dim), _score_disk, max_reg_slices=max_reg_slices)


def select_focus_z_slab(
    tile_paths: Sequence[str | Path],
    *,
    z_dim: int,
    border_crop_px: int = 0,
    max_reg_slices: int = 11,
) -> tuple[int, int]:
    """自适应检测 3D 体栈中纹理最清晰、信息最丰富的连续 Z 块 `[z_start, z_end)`。"""
    z_start, z_end, _ = _select_focus_z_slab_with_info(
        tile_paths,
        z_dim=z_dim,
        border_crop_px=border_crop_px,
        max_reg_slices=max_reg_slices,
    )
    return z_start, z_end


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
    """将 float32 单层画布安全饱和转换为目标磁盘位深；可选按 `(RI - 1.0) * 65535` 线性编码。"""
    if ri_to_uint16:
        return np.clip(np.rint((slice_float - 1.0) * 65535.0), 0.0, 65535.0).astype(np.uint16)
    return cast_to_target_dtype(slice_float, orig_dtype, output_dtype)


def is_valid_refractive_index_scale(modality: str, orig_dtype: np.dtype, median_val: float) -> bool:
    """校验数据是否处于物理折射率标尺（float 浮点、定量相位模态、背景中位数位于 [1.0, 2.0]）。"""
    return (
        modality == MODALITY_QUANTITATIVE_PHASE
        and orig_dtype.kind == "f"
        and 1.0 <= float(median_val) <= 2.0
    )


def check_output_conflicts_with_inputs(
    tile_files: Sequence[str | Path],
    planned_outputs: Sequence[str | Path],
) -> None:
    """严禁任何输出文件（主图、预览图、报告 JSON）覆盖原始输入视野文件（兼容符号链接、硬链接与大小写别名）。"""
    input_paths = [Path(p) for p in tile_files]
    raw_norm: set[str] = set()
    existing_inputs: list[Path] = []
    for p in input_paths:
        raw_norm.add(os.path.normcase(os.path.abspath(str(p))))
        try:
            raw_norm.add(os.path.normcase(str(p.resolve())))
        except OSError:
            pass
        if p.exists():
            existing_inputs.append(p)

    for out_raw in planned_outputs:
        out_p = Path(out_raw)
        candidates = {os.path.normcase(os.path.abspath(str(out_p)))}
        try:
            candidates.add(os.path.normcase(str(out_p.resolve())))
        except OSError:
            pass
        conflict = bool(candidates & raw_norm)
        if not conflict and out_p.exists():
            for inp in existing_inputs:
                try:
                    if os.path.samefile(out_p, inp):
                        conflict = True
                        break
                except OSError:
                    continue
        if conflict:
            raise ValueError(
                f"拒绝执行：输出路径 {out_p} 与原始输入图块文件重合，写入会覆盖原片！"
                "请修改输出文件名（例如 *_stitched.tif）或保存到独立输出目录。"
            )


def _make_sibling_temp_path(target_path: Path) -> Path:
    """在目标同目录生成唯一临时文件路径，用于原子写盘保护既有输出文件。"""
    return target_path.with_name(f".{target_path.stem}.{os.getpid()}.{time.time_ns()}.tmp{target_path.suffix}")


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
    """执行大体积 3D TIFF 的低内存磁盘流式物理拼接，并原子写出 ImageJ 兼容 TIFF / BigTIFF。"""
    if baseline_mode not in {"preserve", "zero"}:
        raise ValueError(f"不支持的暗底基线模式 baseline_mode={baseline_mode!r}")
    if fill_mode not in {"auto", "zero", "median"}:
        raise ValueError(f"不支持的边角填充模式 fill_mode={fill_mode!r}")
    if scan_order not in SUPPORTED_SCAN_ORDERS:
        raise ValueError(f"不支持的扫描顺序 scan_order={scan_order!r}")

    out_path = Path(output_tif)
    if out_path.suffix.lower() not in TIFF_SUFFIXES:
        raise ValueError(
            f"三维流式拼接结果必须保存为 .tif / .tiff 文件，当前目标路径为 {out_path.name!r}"
        )

    def _emit(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    t_total_0 = time.perf_counter()
    paths = [Path(p) for p in tile_paths]
    check_output_conflicts_with_inputs(paths, [out_path])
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

    # 步骤 1：自适应定位最清晰在焦 Z 块（粗扫无峰时自动加密补扫），仅将该块载入内存
    resident = SingleIfdBudgetCache(budget_bytes=_DEFAULT_RESIDENT_BUDGET_BYTES)
    requested_blend_mode = blend_mode

    def _calibrate_focus():
        """Keep raw slabs, last-page views and registration temporaries off the fusion frame."""
        nonlocal vignetting_mode, equalize_exposure, blend_mode
        reg_z_start, reg_z_end, focus_uniform_fallback = _select_focus_z_slab_with_info(
            paths, z_dim=z_dim, border_crop_px=crop, max_reg_slices=max_reg_slices, resident=resident
        )
        slab_depth = reg_z_end - reg_z_start
        _emit(f"正在加载在焦配准块 z={reg_z_start}..{reg_z_end - 1}（共 {slab_depth}/{z_dim} 层，{n_tiles} 个视野）...")

        t_load0 = time.perf_counter()
        slab_tiles: list[np.ndarray] = []
        # For short stacks every page is already in the registration slab.
        # Reuse those raw samples for the anchors and fusion, including the rim.
        reuse_slab = slab_depth == z_dim
        all_resident = all(p in resident for p in paths)
        for p in paths:
            if p in resident:
                sample = resident[p][reg_z_start:reg_z_end]
                if crop:
                    sample = sample[:, crop:-crop, crop:-crop]
                # 缺页会触发 LRU 淘汰，焦块视图不能在缓存外继续持有已经淘汰的整卷。
                slab_tiles.append(sample if all_resident else sample.copy())
                del sample
                continue
            with _calibration_reader(p, z_dim, resident) as read:
                hw = (raw_h, raw_w) if reuse_slab else tile_hw
                slab = np.empty((slab_depth, *hw), dtype=orig_dtype)
                for index, z in enumerate(range(reg_z_start, reg_z_end)):
                    plane = read(z)
                    slab[index] = plane[crop:-crop, crop:-crop] if crop and not reuse_slab else plane
            if reuse_slab:
                _store_resident_bounded(resident, p, slab)
            slab_tiles.append(slab[:, crop:-crop, crop:-crop] if crop and reuse_slab else slab)
            del slab, plane
        t_load_slab = time.perf_counter() - t_load0

        # 阶段 0b：自动判别成像模态并记录中位数用于 RI 物理标尺校验
        if modality == "auto":
            resolved_modality, mod_stats = detect_imaging_modality(slab_tiles)
        else:
            resolved_modality = modality
            _, mod_stats = detect_imaging_modality(slab_tiles)

        # 阶段 0c：解析扫描网格、物理步距与扫描拓扑顺序（低分/平局自动全分辨率复核）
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
            if not (np.isfinite(ov_y) and np.isfinite(ov_x) and 0.0 <= ov_y < 0.9 and 0.0 <= ov_x < 0.9):
                raise ValueError(f"重叠比例 overlap 必须位于 [0, 0.9) 内，当前为 {overlap}")
            eff_step_hw = step_hw if step_hw is not None else (raw_h * (1.0 - ov_y), raw_w * (1.0 - ov_x))
            resolved_max_shift = _resolve_streaming_max_shift(max_shift_px, tile_hw, eff_step_hw)

            if scan_order == "auto" and resolved_grid[0] >= 2 and resolved_grid[1] >= 2:
                resolved_scan_order, nominal_xy, auto_info = resolve_auto_scan_order(
                    slab_tiles,
                    resolved_grid,
                    tile_hw,
                    overlap=overlap,
                    step_hw=eff_step_hw,
                    modality=resolved_modality,
                    max_shift_px=resolved_max_shift,
                    device=device,
                )
                topology_check.update(auto_info)
            else:
                resolved_scan_order = "raster" if scan_order == "auto" else scan_order
                nominal_xy = build_nominal_grid_positions(
                    resolved_grid, tile_hw, overlap=overlap, scan_order=resolved_scan_order, step_hw=eff_step_hw
                )
                topology_check["resolved_scan_order"] = resolved_scan_order
            nominal_pos = np.column_stack([np.zeros(n_tiles, dtype=np.float64), nominal_xy]) if align_z else nominal_xy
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

        if modality == "auto" and mod_stats.get("confidence") == "low":
            resolved_modality = resolve_uncertain_modality(slab_tiles, nominal_pos, resolved_modality, mod_stats)
            if vignetting_mode == "auto":
                vignetting_mode = "none"
            if photometry_mode == "auto":
                equalize_exposure = False
            if blend_mode == "auto":
                blend_mode = "overlap_cosine"
        modality_policy = get_modality_policy(resolved_modality)

        # 阶段 1：在焦块均值初平场/初碗面校正，并逐视野替换以消除两份配准块同时驻留内存的峰值翻倍
        t_reg0 = time.perf_counter()
        focus = (reg_z_start + reg_z_end) // 2
        if resolved_modality == MODALITY_QUANTITATIVE_PHASE:
            focus = reg_z_start + focus_anchor_in_slab(slab_tiles)
        slab_means = [_project_lateral(t) for t in slab_tiles]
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
        if register:
            for k in range(n_tiles):
                slab_tiles[k] = apply_vignetting_correction(slab_tiles[k], vig_profile)

        # 阶段 2 & 3：3D RBNCC 相邻配准与多尺度 Huber 位姿图全局平差
        _emit(f"正在执行 3D 亚像素配准与全局位姿平差（模态：{modality_policy.label}，顺序：{resolved_scan_order}）...")
        if register and n_tiles > 1:
            links = register_overlapping_tiles(
                slab_tiles,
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
        else:
            links = (
                nominal_overlap_links(nominal_pos, tile_hw, min_overlap_px)
                if (equalize_exposure and n_tiles > 1)
                else []
            )
            pose = None
        return (
            (reg_z_start, reg_z_end, focus_uniform_fallback, t_load_slab, time.perf_counter() - t_reg0, focus),
            (resolved_modality, mod_stats, topology_check, nominal_pos, resolved_max_shift),
            vig_profile,
            links,
            pose,
        )

    (
        (reg_z_start, reg_z_end, focus_uniform_fallback, t_load_slab, t_reg, focus),
        (resolved_modality, mod_stats, topology_check, nominal_pos, resolved_max_shift),
        vig_profile,
        links,
        pose,
    ) = _calibrate_focus()
    modality_policy = get_modality_policy(resolved_modality)
    slab_p50 = float(mod_stats.get("p50", 0.0))
    if pose is not None:
        opt_positions = pose.positions
        loop_rms = pose.loop_residual_rms
        loop_rms_xy = pose.loop_residual_rms_xy
        loop_rms_z = pose.loop_residual_rms_z
        clipped_links = pose.clipped_links
        pose_diag = pose.diagnostics
    else:
        opt_positions = nominal_pos.copy()
        loop_rms = loop_rms_xy = loop_rms_z = 0.0
        clipped_links = 0
        pose_diag = {"num_links": len(links), "valid_links": len(links), "source": "nominal_geometry"}
    gc.collect()

    valid_links = [lk for lk in links if lk.valid]
    comp_sizes = connected_component_sizes(n_tiles, links)

    source_z, valid_z = axial_geometry(opt_positions, z_dim)
    pos_xy_raw = opt_positions[:, -2:]

    pos_xy_shifted = pos_xy_raw - np.min(pos_xy_raw, axis=0)
    out_h = int(np.ceil(np.max(pos_xy_shifted[:, 0]) + ht))
    out_w = int(np.ceil(np.max(pos_xy_shifted[:, 1]) + wt))
    if crop_to_valid:
        covered = geometric_coverage(pos_xy_shifted, ht, wt, out_h, out_w) > 1e-6
        y0, y1, x0, x1 = largest_inscribed_valid_bbox(covered)
        del covered
    else:
        y0, y1, x0, x1 = 0, out_h, 0, out_w
    valid_bbox = (int(y0), int(y1), int(x0), int(x1))
    out_crop_h, out_crop_w = int(y1 - y0), int(x1 - x0)

    # 稀疏采样标定，正式融合按 Z 单遍读取。
    can_refine_phase = bool(
        resolved_modality == MODALITY_QUANTITATIVE_PHASE
        and vig_profile.correction_kind == "additive"
        and flat_field is None
        and vignetting_mode != "none"
        and n_tiles >= 2
        and ((register and len(valid_links) >= min(2, n_tiles - 1)) or (not register and positions is not None))
    )
    shared_riesz_plan: PeriodicRieszDewrapPlan | None = (
        PeriodicRieszDewrapPlan(raw_h, raw_w, device=device) if (can_refine_phase and min(raw_h, raw_w) >= 64) else None
    )
    riesz_diag: dict[str, Any] = (
        {"enabled": False, "scope": "per_z_slice", "active_axes_tb_lr": [False, False], "reason": "tile_too_small"}
        if (can_refine_phase and shared_riesz_plan is None)
        else {"enabled": False, "active_axes_tb_lr": [False, False], "reason": "not_applicable"}
    )

    reader_crop = 0 if can_refine_phase else crop

    def _open_reader():
        if all(p in resident for p in paths):
            return nullcontext(None)
        resident.begin_sequential_scan()
        return LazyZTileReader(
            paths,
            z_dim=z_dim,
            border_crop_px=reader_crop,
            cache_slices=2,
            shared_resident=resident,
        )

    def _aligned_planes(reader: LazyZTileReader | None, z: int) -> tuple[list[np.ndarray], dict]:
        raw = []
        for k, path in enumerate(paths):
            if path in resident:
                plane = interpolate_volume_slice(resident[path], source_z[z, k])
                raw.append(plane[crop:-crop, crop:-crop] if reader_crop else plane)
            else:
                assert reader is not None
                raw.append(reader.get_interpolated_slice(k, source_z[z, k])[0])
        if can_refine_phase:
            return phase_planes(raw, opt_positions, valid_z[z], crop, shared_riesz_plan)
        return raw, {}

    is_sparse_bg = bool(vig_profile.diagnostics.get("sparse_dark_bg", False))
    resolved_blend_mode = resolve_blend_mode(
        blend_mode,
        resolved_modality,
        n_tiles=n_tiles,
        is_sparse_bg=is_sparse_bg,
    )

    resolved_phot_mode = photometry_mode
    if resolved_phot_mode == "auto":
        resolved_phot_mode = (
            modality_policy.default_photometry_3d if z_dim > 1 else modality_policy.default_photometry_2d
        )
    if (not equalize_exposure) or n_tiles <= 1 or resolved_phot_mode == "none":
        resolved_phot_mode = "none"

    def _calibrate_aligned(vig_profile, focus):
        """Only retain the fitted fields, axial model and global photometry."""
        model = None
        refine_fluor = (
            flat_field is None
            and vignetting_mode != "none"
            and n_tiles >= 2
            and ((register and len(valid_links) >= 2) or (not register and positions is not None))
            and resolved_modality == MODALITY_FLUORESCENCE
        )
        global_phot = (
            equalize_exposure
            and photometry_mode != "none"
            and (resolved_modality != MODALITY_QUANTITATIVE_PHASE or photometry_mode in {"additive", "multiplicative"})
        )
        if not can_refine_phase:
            focus = z_dim // 2
        if can_refine_phase or photometry_mode == "additive":
            sample_z = photometry_indices(anchor_indices(z_dim, focus), valid_z)
        else:
            sample_z = calibration_indices(reg_z_start, reg_z_end, valid_z)
        observed = valid_z[sample_z].all(axis=0)
        z_aligned_means = []
        if global_phot or refine_fluor:
            z_aligned_means = [np.zeros(tile_hw, dtype=np.float32) for _ in paths]

        if can_refine_phase or z_aligned_means:
            with _open_reader() as s35_reader:

                def _read_anchor(z: int) -> list[np.ndarray]:
                    planes, _ = _aligned_planes(s35_reader, z)
                    if z_aligned_means and z in sample_z:
                        for k in np.flatnonzero(observed):
                            z_aligned_means[k] += planes[k]
                    return planes

                if can_refine_phase:
                    model, vig_profile = estimate_axial_bowl(
                        _read_anchor,
                        opt_positions,
                        valid_z,
                        focus,
                        pose_radius_px(register, loop_rms_xy, links),
                        shading_normalization,
                    )
                else:
                    for z in sample_z:
                        _read_anchor(int(z))
            for plane in z_aligned_means:
                plane /= len(sample_z)
            if model is not None and z_aligned_means:
                for z in sample_z:
                    background = model.at(int(z)) / len(sample_z)
                    for k in np.flatnonzero(observed):
                        z_aligned_means[k] -= background
            if refine_fluor and np.count_nonzero(observed) >= 2:
                obs_idx = np.flatnonzero(observed)
                vig_profile = estimate_vignetting_from_overlaps(
                    [z_aligned_means[k] for k in obs_idx],
                    opt_positions[obs_idx],
                    dark_offset=vig_profile.dark_offset,
                    mode=vig_profile.mode,
                    modality=resolved_modality,
                    normalization=shading_normalization,
                    bounds=shading_bounds,
                    include_linear_tilt=False,
                    tile_indices=obs_idx,
                    dark_is_calibrated=(dark_field is not None),
                )

        slab_phot: PhotometryResult
        if resolved_phot_mode != "none" and z_aligned_means:
            z_aligned_corr = (
                z_aligned_means
                if model is not None
                else [apply_vignetting_correction(m, vig_profile) for m in z_aligned_means]
            )
            slab_mode = "additive" if resolved_phot_mode == "additive_per_slice" else resolved_phot_mode
            slab_phot = equalize_photometry(
                z_aligned_corr,
                pos_xy_shifted,
                links=links,
                mode=slab_mode,
                modality=resolved_modality,
                valid_tiles=observed,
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
        return vig_profile, model, slab_phot

    vig_profile, model, slab_phot = _calibrate_aligned(vig_profile, focus)
    gc.collect()

    # 步骤 2：逐层流式执行阶段 4 光度均衡（含 3 层滑动 Tikhonov Z 平滑）+ 阶段 5 融合，原子写入临时文件
    out_path.parent.mkdir(parents=True, exist_ok=True)
    apply_ri_u16 = bool(
        ri_to_uint16
        and not mod_stats.get("preserve_scale")
        and is_valid_refractive_index_scale(resolved_modality, orig_dtype, slab_p50)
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
    use_median_fill = (fill_mode == "median") or (fill_mode == "auto" and modality_policy.default_fill_mode == "median")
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
    use_3pt_z_smooth = bool(resolved_phot_mode == "additive_per_slice" and z_dim >= 3)
    # 3 层滑动光度平滑已将 z-1 的偏移缓存在 raw_add_phot_cache 中，reader 只需缓存最近 2 层
    # （满足亚层插值 floor/ceil 与 z+1 复用），可立即为大视野栈节省一整层未裁边原始切片内存。
    is_cuda_dev = bool(str(device).startswith("cuda") and torch.cuda.is_available())
    tmp_path = _make_sibling_temp_path(out_path)

    riesz_slice_records: dict[int, dict[str, Any]] = {}
    try:
        with _open_reader() as reader:

            def _load_corrected_slice(z_idx: int) -> tuple[list[np.ndarray], list[float]]:
                planes, diag = _aligned_planes(reader, z_idx)
                weights = np.where(valid_z[z_idx], 1.0, 1e-3).tolist()
                if model is None:
                    return [apply_vignetting_correction(p, vig_profile) for p in planes], weights
                riesz_slice_records[z_idx] = diag
                background = model.at(z_idx)
                # 未启用去卷绕的平面可能引用读取缓存，不能原地修改。
                if diag["enabled"]:
                    for plane in planes:
                        plane -= background
                    return planes, weights
                return [p - background for p in planes], weights

            # 3 层滑动缓存 + 单层前瞻复用，使 additive_per_slice 既具备对称 Tikhonov Z 平滑，
            # 又避免 z+1 层被重复插值与平场校正两次（结果完全比特一致）。
            raw_add_phot_cache: dict[int, PhotometryResult] = {}
            prefetched_slice: dict[int, tuple[list[np.ndarray], list[float]]] = {}

            def _get_raw_additive_phot(z_idx: int, preloaded_corr: list[np.ndarray] | None = None) -> PhotometryResult:
                if z_idx in raw_add_phot_cache:
                    return raw_add_phot_cache[z_idx]
                if preloaded_corr is not None:
                    corr_src = preloaded_corr
                else:
                    if z_idx not in prefetched_slice:
                        prefetched_slice[z_idx] = _load_corrected_slice(z_idx)
                    corr_src = prefetched_slice[z_idx][0]
                res_p = equalize_photometry(
                    corr_src, pos_xy_shifted, links=links, mode="additive", modality=resolved_modality,
                    valid_tiles=valid_z[z_idx],
                )
                raw_add_phot_cache[z_idx] = res_p
                return res_p

            with tifffile.TiffWriter(str(tmp_path), bigtiff=use_bigtiff) as tw:
                for z_out in range(z_dim):
                    corr_z, tile_weights_z = prefetched_slice.pop(z_out, None) or _load_corrected_slice(z_out)

                    if resolved_phot_mode == "none":
                        eq_z = corr_z
                        phot_rms_list.append(0.0)
                    elif resolved_phot_mode == "additive_per_slice":
                        p_cur = _get_raw_additive_phot(z_out, preloaded_corr=corr_z)
                        if use_3pt_z_smooth:
                            sm_off = smooth_offsets(z_out, valid_z, _get_raw_additive_phot)
                            raw_add_phot_cache.pop(z_out - 2, None)
                            phot_z = PhotometryResult(
                                gains=p_cur.gains,
                                offsets=sm_off,
                                mode="additive",
                                residual_rms=p_cur.residual_rms,
                                diagnostics=p_cur.diagnostics,
                            )
                        else:
                            phot_z = p_cur
                        eq_z = apply_photometry(corr_z, phot_z, inplace=True)
                        phot_rms_list.append(float(phot_z.residual_rms))
                        per_slice_offsets.append(phot_z.offsets.copy())
                    elif resolved_phot_mode == "additive" or is_sparse_bg:
                        eq_z = apply_photometry(corr_z, slab_phot, inplace=True)
                        phot_rms_list.append(float(slab_phot.residual_rms))
                    else:
                        phot_z = equalize_photometry(
                            corr_z, pos_xy_shifted, links=links, mode="multiplicative", modality=resolved_modality,
                            valid_tiles=valid_z[z_out],
                        )
                        if int(phot_z.diagnostics.get("active_photometric_pairs", 0)) < min_active_pairs_for_slice:
                            phot_z = slab_phot
                        eq_z = apply_photometry(corr_z, phot_z, inplace=True)
                        phot_rms_list.append(float(phot_z.residual_rms))

                    enforce_nonneg = should_enforce_nonnegative_poisson(
                        resolved_modality, explicit_modality=modality, mod_stats=mod_stats
                    )
                    canvas_f, weight_map = assemble_tiles_stitch(
                        eq_z,
                        pos_xy_shifted,
                        feather_fraction=feather_fraction,
                        mode=resolved_blend_mode,
                        pyramid_levels=pyramid_levels,
                        tile_weights=tile_weights_z,
                        device=device,
                        nonnegative=enforce_nonneg,
                    )
                    del eq_z, corr_z
                    # Windows WDDM 下大画幅 Poisson 的 PyTorch CUDA 缓存块会占满等价虚拟提交内存；
                    # 释放 >2 GiB 闲置显存缓存可避免下一层 CPU 切片分配触发 ArrayMemoryError。
                    if is_cuda_dev and torch.cuda.memory_reserved() > 2 * (1024**3):
                        torch.cuda.empty_cache()

                    covered = weight_map > 1e-6
                    if pedestal_scalar > 0.0:
                        canvas_f = np.where(covered, canvas_f + pedestal_scalar, canvas_f)
                    if use_median_fill and not bool(covered.all()):
                        bg_fill = float(np.median(canvas_f[covered])) if bool(covered.any()) else 0.0
                        canvas_f = np.where(covered, canvas_f, bg_fill)

                    cropped = canvas_f[y0:y1, x0:x1]
                    del canvas_f, weight_map, covered

                    slice_out = _cast_slice_for_write(
                        cropped, orig_dtype, output_dtype, ri_to_uint16=apply_ri_u16
                    )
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

                    if z_out == z_dim - 1 or (z_dim >= 12 and (z_out + 1) % max(1, z_dim // 5) == 0):
                        elapsed = time.perf_counter() - t_stream0
                        eta = (elapsed / (z_out + 1)) * (z_dim - 1 - z_out)
                        _emit(f"  进度 {z_out + 1}/{z_dim} 层（已用 {elapsed:.1f}s，预计剩余 {eta:.1f}s）")

        # 原子替换前核验临时 TIFF 写入页数完整无截断
        with tifffile.TiffFile(str(tmp_path)) as verify_tf:
            written_pages = len(verify_tf.pages)
            if written_pages != z_dim:
                raise OSError(f"流式写入校验失败：期望 {z_dim} 页，实际写入 {written_pages} 页")
        os.replace(str(tmp_path), str(out_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if shared_riesz_plan is not None:
        riesz_diag = aggregate_per_slice_riesz_diagnostics(
            sorted(riesz_slice_records.items()),
            total_z_slices=z_dim,
            band_px=shared_riesz_plan.band_px,
        )
        if riesz_diag.get("enabled"):
            en_cnt = int(riesz_diag.get("enabled_z_count", 0))
            lf_b = float(riesz_diag.get("overlap_lf_rms_before", 0.0))
            lf_a = float(riesz_diag.get("overlap_lf_rms_after", 0.0))
            _emit(
                f"逐层 2D Riesz 边界层去卷绕完成：启用 {en_cnt}/{z_dim} 层"
                f"（中位重叠低频 RMS：{lf_b:.4g} -> {lf_a:.4g}）"
            )

    resident.clear()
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
            "requested_blend_mode": requested_blend_mode,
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
            "focus_slab_uniform_fallback": bool(focus_uniform_fallback),
            "preview_z_index": int(preview_z),
            "max_shift_px_used": float(resolved_max_shift),
            "timing_seconds": {
                "load_slab": round(t_load_slab, 3),
                "register_and_pose": round(t_reg, 3),
                "stream_blend_write": round(t_stream, 3),
                "total": round(t_total, 3),
            },
            "periodic_riesz_dewrap": riesz_diag,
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
                    "ambiguous": lk.ambiguous,
                    "valid": lk.valid,
                }
                for lk in links
            ],
        },
    }
