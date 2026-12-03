"""目录级显微图像发现、仪器上下文解析与统一自适应推理入口。

本模块负责把底层纯物理算法包装成普通科研用户也能“一条命令 / 三行代码”直接操作的工具：
1. **自动发现图块**：支持 2D/3D TIFF 与 2D PNG/JPG/BMP 目录，按文件名中的数字自然排序，
   自动排除已拼好的输出文件与预览图，并识别多通道目录结构；
2. **可选元数据解析**：若目录（或上级目录）中存在仪器导出的 `stitch_context.json`，
   自动提取网格行列、标称重叠率、预裁边宽度、Z 层间距和通道名；若没有任何元数据文件，
   也能仅靠图像内容自适应推理，且用户显式传入的任何参数都优先于元数据；
3. **小图高速 / 大图流式自动切换**：先读文件头估算未压缩体积——2D 或小体积 3D 直接走内存高速通道
   （`stitch_tiles`），超大 3D 体栈（默认 > 1.5 GB）自动切到低内存磁盘 Z 流式引擎
   （`run_streaming_3d_stitching`），统一输出 ImageJ 兼容 TIFF / BigTIFF、快速预览 PNG
   与可读性良好的诊断报告。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
import torch

from .catalog import stitch_tiles
from .tile_stitching.grid_layout import infer_grid_shape
from .tile_stitching.modality import MODALITY_QUANTITATIVE_PHASE
from .tile_stitching.registration_3d import PairRegistration
from .tile_stitching.streaming_pipeline import (
    BIGTIFF_THRESHOLD_BYTES,
    _format_imagej_description,
    connected_component_sizes,
    inspect_tiff_stack,
    run_streaming_3d_stitching,
)

TIFF_SUFFIXES = (".tif", ".tiff")
IMAGE_2D_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
SUPPORTED_STREAMING_MODES = ("auto", "always", "never")
_OUTPUT_NAME_HINTS = ("stitched", "imagestitcher", "preview", "healed", "stitch_report")
_IGNORED_SUBDIR_PREFIXES = (".", "__", "imagestitcher", "manifest", "tmp", "output", "result", "stitched")


@dataclass(frozen=True)
class StitchContext:
    """从仪器导出的 `stitch_context.json` 解析出的可选拍摄元信息。"""

    context_path: Path | None = None
    grid_shape: tuple[int, int] | None = None
    overlap: float | None = None
    border_crop_px: int | None = None
    is_spiral: bool | None = None
    z_step_um: float | None = None
    channels: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)


def natural_sort_key(path: Path) -> list[Any]:
    """按文件名中的数字自然排序，确保 `tile_2` 排在 `tile_10` 之前。"""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def json_safe(obj: Any) -> Any:
    """递归将 NumPy 标量与小数组转为可 JSON 序列化的 Python 原生类型，并剔除大尺寸二维场。"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        skip_keys = {"shading", "dark_offset", "additive_background", "canonical_shading", "preview_slice"}
        return {str(k): json_safe(v) for k, v in obj.items() if k not in skip_keys}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    return obj


def resolve_device(device: str = "auto") -> str:
    """将 `device="auto"` 解析为当前机器实际可用的计算设备（优先 `cuda:0`，否则 `cpu`）。"""
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


def load_stitch_context(path: str | Path) -> StitchContext:
    """尝试从指定目录或其父目录读取 `stitch_context.json`；不存在时返回空默认值。"""
    base = Path(path)
    if base.is_file():
        context_file: Path | None = base
    else:
        candidates = [base / "stitch_context.json", base.parent / "stitch_context.json"]
        context_file = next((p for p in candidates if p.is_file()), None)

    if context_file is None:
        return StitchContext()

    raw = json.loads(context_file.read_text(encoding="utf-8-sig"))
    sp = raw.get("stitchParams") or {}
    plan = raw.get("samplingPlan") or {}

    rows = sp.get("posRows") or plan.get("requestedRows")
    cols = sp.get("posCols") or plan.get("requestedCols")
    grid_shape = (int(rows), int(cols)) if (rows and cols and int(rows) > 0 and int(cols) > 0) else None

    repeat_rate: float | None = None
    for val in (sp.get("useRepeatRate"), sp.get("noliveRepeatRate"), plan.get("repeatRate")):
        if val is not None:
            fv = float(val)
            if 0.0 < fv < 1.0:
                repeat_rate = fv
                break
    overlap = (1.0 - repeat_rate) if repeat_rate is not None else None

    border_crop_px: int | None = None
    if sp.get("tileCrop") is not None:
        border_crop_px = max(0, int(sp["tileCrop"]))
    elif plan.get("cropRate") is not None and sp.get("tileSize") is not None:
        border_crop_px = max(0, int(round(float(sp["tileSize"]) * float(plan["cropRate"]))))

    is_spiral_raw = sp.get("isSpiral") if ("isSpiral" in sp) else plan.get("isSpiral")
    is_spiral = bool(is_spiral_raw) if is_spiral_raw is not None else None

    z_step_raw = plan.get("zStackStepUm")
    z_step_um = float(z_step_raw) if (z_step_raw is not None and float(z_step_raw) > 0.0) else None

    root_dir = context_file.parent
    raw_names = raw.get("nameList") or []
    channels = tuple(str(n) for n in raw_names if (root_dir / str(n)).is_dir())

    return StitchContext(
        context_path=context_file,
        grid_shape=grid_shape,
        overlap=overlap,
        border_crop_px=border_crop_px,
        is_spiral=is_spiral,
        z_step_um=z_step_um,
        channels=channels,
        raw=raw,
    )


def _list_matching_files(
    directory: Path,
    *,
    pattern: str = "auto",
    exclude_resolved: set[Path] | None = None,
) -> list[Path]:
    """扫描单个目录下的候选图块文件，按自然数字排序并自动剔除历史拼接产物。"""
    excluded = exclude_resolved or set()

    def _collect_by_suffixes(suffixes: tuple[str, ...]) -> list[Path]:
        seen: set[Path] = set()
        found: list[Path] = []
        for entry in directory.iterdir():
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if entry.suffix.lower() not in suffixes:
                continue
            rp = entry.resolve()
            if rp in excluded or rp in seen:
                continue
            seen.add(rp)
            found.append(entry)
        return sorted(found, key=natural_sort_key)

    if pattern == "auto":
        candidates = _collect_by_suffixes(TIFF_SUFFIXES)
        if len(candidates) < 2:
            img2d = _collect_by_suffixes(IMAGE_2D_SUFFIXES)
            if len(img2d) >= 2 or not candidates:
                candidates = img2d
    else:
        seen = set()
        candidates = []
        for entry in directory.glob(pattern):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            rp = entry.resolve()
            if rp in excluded or rp in seen:
                continue
            seen.add(rp)
            candidates.append(entry)
        candidates.sort(key=natural_sort_key)

    # 若目录中混放了之前生成的结果文件（如 *_stitched.tif / *_preview.png），自动排除它们
    if len(candidates) > 2:
        cleaned = [p for p in candidates if not any(h in p.stem.lower() for h in _OUTPUT_NAME_HINTS)]
        if len(cleaned) >= 2:
            candidates = cleaned
    return candidates


def list_channel_directories(input_dir: str | Path, *, pattern: str = "auto") -> list[Path]:
    """列出多通道采集根目录下所有包含至少 2 个视野文件的通道子目录。"""
    in_path = Path(input_dir)
    if not in_path.is_dir():
        return []
    ctx = load_stitch_context(in_path)
    ordered_dirs: list[Path] = []
    seen: set[Path] = set()

    # 优先按 stitch_context.json 中记录的 nameList 顺序排布
    for name in ctx.channels:
        sub = in_path / name
        if sub.is_dir():
            rp = sub.resolve()
            if rp not in seen and len(_list_matching_files(sub, pattern=pattern)) >= 2:
                seen.add(rp)
                ordered_dirs.append(sub)

    for sub in sorted(in_path.iterdir(), key=natural_sort_key):
        if not sub.is_dir():
            continue
        low = sub.name.lower()
        if any(low.startswith(pref) for pref in _IGNORED_SUBDIR_PREFIXES):
            continue
        rp = sub.resolve()
        if rp not in seen and len(_list_matching_files(sub, pattern=pattern)) >= 2:
            seen.add(rp)
            ordered_dirs.append(sub)
    return ordered_dirs


def discover_tile_files(
    input_dir: str | Path,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    exclude_paths: Sequence[str | Path] | None = None,
) -> tuple[Path, list[Path], StitchContext]:
    """定位输入目录中的视野文件列表与可选 `stitch_context.json`。

    支持直接传入单通道图块目录，或传入含多个通道子目录的采集根目录并配合 `channel` 参数指定通道。
    """
    in_path = Path(input_dir)
    if not in_path.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{in_path}")

    exclude_resolved = {Path(p).resolve() for p in (exclude_paths or ())}

    # 若显式指定了通道子目录名，优先精确/忽略大小写匹配
    if channel:
        target = in_path / channel
        if not target.is_dir():
            for sub in in_path.iterdir():
                if sub.is_dir() and sub.name.lower() == channel.lower():
                    target = sub
                    break
        if not target.is_dir():
            avail = [d.name for d in list_channel_directories(in_path, pattern=pattern)]
            raise FileNotFoundError(
                f"在 {in_path} 下未找到通道子目录 {channel!r}；检测到的可用通道：{avail}"
            )
        files = _list_matching_files(target, pattern=pattern, exclude_resolved=exclude_resolved)
        if len(files) < 2:
            raise FileNotFoundError(f"通道目录 {target} 下至少需要 2 个视野文件，实际找到 {len(files)} 个")
        return target, files, load_stitch_context(target)

    # 先直接在当前目录查找图块
    files = _list_matching_files(in_path, pattern=pattern, exclude_resolved=exclude_resolved)
    if len(files) >= 2:
        return in_path, files, load_stitch_context(in_path)

    # 当前目录没有足够图块时，检查是否存在通道子目录
    channel_dirs = list_channel_directories(in_path, pattern=pattern)
    if len(channel_dirs) == 1:
        sub = channel_dirs[0]
        sub_files = _list_matching_files(sub, pattern=pattern, exclude_resolved=exclude_resolved)
        return sub, sub_files, load_stitch_context(sub)
    if len(channel_dirs) > 1:
        names = [d.name for d in channel_dirs]
        raise ValueError(
            f"检测到 {in_path} 下包含多个通道子目录：{names}。"
            f"请直接传入对应子目录，或指定 channel={names[0]!r}"
            f"（命令行可用 --channel \"{names[0]}\" 或 --channel all 逐一拼接）。"
        )

    raise FileNotFoundError(
        f"在 {in_path} 下按模式 {pattern!r} 至少需要 2 个视野图像文件"
        f"（TIFF / PNG / JPG / BMP），实际找到 {len(files)} 个"
    )


def _read_tile_array(path: Path) -> np.ndarray:
    """读取单个 2D/3D 视野图像文件，并将常见 RGB 灰度明场 2D 图安全规整为单通道数组。"""
    if path.suffix.lower() in TIFF_SUFFIXES:
        arr = tifffile.imread(str(path))
    else:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        arr = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"无法读取图像文件：{path}")
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)

    # 处理带多余长度为 1 的通道轴，例如 (1, H, W) 或 (Z, 1, H, W)
    if arr.ndim == 4 and 1 in arr.shape:
        arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    # 兼容保存为 (H, W, 3) / (H, W, 4) 的 2D RGB TIFF（如彩色相机拍出的明场）
    if arr.ndim == 3 and arr.shape[2] in (3, 4) and arr.shape[0] > 16 and arr.shape[1] > 16:
        orig_dtype = arr.dtype
        rgb = arr[:, :, :3].astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        if orig_dtype == np.uint8:
            arr = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
        elif orig_dtype == np.uint16:
            arr = np.clip(np.rint(gray), 0, 65535).astype(np.uint16)
        else:
            arr = gray.astype(orig_dtype)

    if arr.ndim not in (2, 3):
        raise ValueError(f"仅支持单通道 2D (Y, X) 或 3D (Z, Y, X) 显微视野，{path.name} 的形状为 {arr.shape}")
    return arr


def save_quick_preview_png(
    image_2d: np.ndarray,
    preview_path: str | Path,
    *,
    max_side: int = 2048,
) -> Path:
    """将 2D 拼接图或 3D 中央在焦层导出为自动对比度拉伸的轻量级 8 位预览 PNG（支持中文路径）。"""
    out = Path(preview_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plane = np.asarray(image_2d, dtype=np.float32)
    if plane.ndim == 3:
        plane = plane[plane.shape[0] // 2]

    h, w = plane.shape
    longest = max(h, w)
    if longest > max_side:
        scale = float(max_side) / float(longest)
        plane = cv2.resize(
            plane,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    finite = plane[np.isfinite(plane)]
    if finite.size == 0:
        img_u8 = np.zeros(plane.shape, dtype=np.uint8)
    else:
        lo, hi = np.percentile(finite, [1.0, 99.5])
        if hi <= lo + 1e-12:
            lo, hi = float(np.min(finite)), float(np.max(finite))
        if hi <= lo + 1e-12:
            img_u8 = np.zeros(plane.shape, dtype=np.uint8)
        else:
            norm = np.clip((plane - float(lo)) / float(hi - lo), 0.0, 1.0)
            img_u8 = np.rint(norm * 255.0).astype(np.uint8)

    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        raise RuntimeError(f"编码预览图失败：{out}")
    buf.tofile(str(out))
    return out


def _links_from_diagnostics(n_tiles: int, diag: dict[str, Any]) -> list[int]:
    """从 diagnostics 中提取或计算位姿图连通分量大小列表。"""
    if "connected_components" in diag:
        return [int(x) for x in diag["connected_components"]]
    raw_links = diag.get("links") or []
    fake_links = [
        PairRegistration(
            i=int(lk["i"]),
            j=int(lk["j"]),
            nominal_dy=0.0,
            nominal_dx=0.0,
            shift_dy=float(lk.get("shift_dy", 0.0)),
            shift_dx=float(lk.get("shift_dx", 0.0)),
            rbncc=float(lk.get("rbncc", 0.0)),
            overlap_area=1,
            valid=bool(lk.get("valid", False)),
        )
        for lk in raw_links
    ]
    return connected_component_sizes(n_tiles, fake_links)


def _build_quality_assessment(
    n_tiles: int,
    scalars: dict[str, Any],
    diag: dict[str, Any],
    *,
    register: bool,
) -> dict[str, Any]:
    """结合配准边数、连通分量与闭环误差给出人话版质量自检结论与排查建议。"""
    comp_sizes = _links_from_diagnostics(n_tiles, diag)
    reg_pairs = int(scalars.get("registered_pairs", 0))
    cand_links = int(diag.get("num_candidate_links", reg_pairs))
    mean_rbncc = float(scalars.get("mean_rbncc", 0.0))
    rms_xy = float(scalars.get("loop_residual_rms_xy", 0.0))
    warnings: list[str] = []

    topo_warn = (diag.get("topology_check") or {}).get("warning")
    if topo_warn:
        warnings.append(str(topo_warn))

    if register and n_tiles > 1:
        if reg_pairs == 0:
            warnings.append("未能锁定任何有效重叠配准边，已退回标称位置；请核对网格行列、重叠率 --overlap 与扫描顺序。")
        else:
            if len(comp_sizes) > 1 and comp_sizes[1] >= 3:
                warnings.append(
                    f"位姿图存在多个较大连通分量 {comp_sizes}（有效边 {reg_pairs}/{cand_links}），"
                    "可能有局部视野错位或载物台跳变较大，可尝试调大 --max-shift 或核对 --overlap。"
                )
            if mean_rbncc < 0.18:
                warnings.append(f"平均重叠互相关偏低（{mean_rbncc:.3f}），请检查样本是否大面积为空或扫描顺序有误。")
            if rms_xy > 2.5:
                warnings.append(
                    f"平面闭环残差偏高（{rms_xy:.2f} px），可能存在明显镜头旋转畸变或局部错配。"
                )

    return {
        "status": "WARN" if warnings else "OK",
        "connected_components": comp_sizes,
        "valid_edges": reg_pairs,
        "total_edges": cand_links,
        "warnings": warnings,
    }


def _resolve_in_ram_max_shift(
    max_shift_px: float | None,
    raw_hw: tuple[int, int],
    border_crop_px: int,
    overlap: float,
) -> float:
    """为内存通道按视野重叠带宽度自动确定搜索半径（默认 24~64 px）。"""
    if max_shift_px is not None:
        return float(max_shift_px)
    ht = raw_hw[0] - 2 * border_crop_px
    wt = raw_hw[1] - 2 * border_crop_px
    step_y = raw_hw[0] * (1.0 - overlap)
    step_x = raw_hw[1] * (1.0 - overlap)
    min_ov = min(max(ht - step_y, 0.0), max(wt - step_x, 0.0))
    return float(np.clip(0.30 * min_ov, 24.0, 64.0))


def _default_output_path(input_dir: Path, tile_dir: Path) -> Path:
    """当用户省略输出路径时，在输入目录内创建独立的 `ImageStitcher_output` 子目录存放结果。"""
    safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", tile_dir.name).strip(" ._") or "mosaic"
    return input_dir / "ImageStitcher_output" / f"{safe_stem}_stitched.tif"


def format_stitch_summary(summary: dict[str, Any]) -> str:
    """将结构化拼接汇总格式化为简洁清晰、便于人工查阅的中文终端报告。"""
    qa = summary.get("quality_assessment", {})
    scalars = summary.get("scalars", {})
    shape_str = "×".join(str(x) for x in summary.get("output_shape", []))
    tile_shape_str = "×".join(str(x) for x in summary.get("input_tile_shape", []))
    size_mb = float(summary.get("output_size_mb", 0.0))
    size_str = f"{size_mb / 1024.0:.2f} GB" if size_mb >= 1024.0 else f"{size_mb:.1f} MB"
    engine_label = (
        f"低内存磁盘流式 3D（对焦配准块 z={summary['focus_z_slab'][0]}..{summary['focus_z_slab'][1] - 1}）"
        if summary.get("engine") == "streaming_3d" and summary.get("focus_z_slab")
        else "内存高速模式"
    )
    grid_str = (
        f"{summary['grid_shape'][0]}×{summary['grid_shape'][1]}"
        if summary.get("grid_shape")
        else "自定义坐标"
    )
    lines = [
        "=" * 68,
        "ImageStitcher 多视野拼接完成",
        "-" * 68,
        f"输入目录   : {summary['input_dir']}"
        f"（{summary['num_tiles']} 个视野，单片 {tile_shape_str} {summary['input_dtype']}）",
        f"识别模态   : {summary.get('modality_label', summary.get('modality', 'unknown'))}",
        f"运行引擎   : {engine_label} | 设备 {summary.get('device', 'cpu')}",
        (
            f"几何与融合 : 网格 {grid_str} | 顺序 {summary.get('resolved_scan_order', '-')} | "
            f"重叠 {float(summary.get('overlap', 0.0)) * 100.0:.1f}% | 裁边 {summary.get('border_crop_px', 0)} px | "
            f"融合 {summary.get('blend_mode', '-')}"
        ),
        (
            f"配准自检   : [{qa.get('status', 'OK')}] 有效边 {qa.get('valid_edges', 0)}/{qa.get('total_edges', 0)} | "
            f"连通分量 {qa.get('connected_components', [])} | 平均相关 {float(scalars.get('mean_rbncc', 0.0)):.3f} | "
            f"闭环误差 XY={float(scalars.get('loop_residual_rms_xy', 0.0)):.2f}px, "
            f"Z={float(scalars.get('loop_residual_rms_z', 0.0)):.2f}层"
        ),
        f"结果文件   : {summary['output_tif']}（{shape_str} {summary['output_dtype']}，{size_str}）",
    ]
    if summary.get("preview_png"):
        lines.append(f"快速预览   : {summary['preview_png']}")
    if summary.get("report_json"):
        lines.append(f"诊断报告   : {summary['report_json']}")
    lines.append(f"总耗时     : {float(summary.get('total_seconds', summary.get('stitch_seconds', 0.0))):.2f} s")
    for w in qa.get("warnings", []):
        lines.append(f"[注意] {w}")
    lines.append("=" * 68)
    return "\n".join(lines)


def stitch_directory(
    input_dir: str | Path,
    output_tif: str | Path | None = None,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    grid_shape: tuple[int, int] | None = None,
    overlap: float | None = None,
    scan_order: str = "auto",
    modality: str = "auto",
    border_crop_px: int | None = None,
    vignetting_mode: str = "auto",
    photometry_mode: str = "auto",
    blend_mode: str = "auto",
    register: bool = True,
    align_z: bool = True,
    max_shift_px: float | None = None,
    max_shift_z: int = 6,
    crop_to_valid: bool = True,
    output_dtype: str | None = None,
    ri_to_uint16: bool = False,
    z_step_um: float | None = None,
    streaming: str = "auto",
    ram_budget_gb: float = 1.5,
    max_reg_slices: int = 11,
    device: str = "auto",
    save_report_json: bool = True,
    save_preview: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """统一目录级 2D/3D 多模态拼接入口（自动识别元数据与数据规模，无缝切换内存 / 磁盘流式引擎）。

    无论手头是 2×2 的小张 2D 明场/荧光，还是 48 个视野 × 46 层的 30 GB 3D PGT / 3D 荧光，
    都可以直接传入目录路径运行，无需自己写读图、切块或 BigTIFF 写盘脚本。
    """
    if streaming not in SUPPORTED_STREAMING_MODES:
        raise ValueError(f"不支持的流式开关 streaming={streaming!r}，可选：{SUPPORTED_STREAMING_MODES}")

    t_all0 = time.perf_counter()
    in_path = Path(input_dir)
    resolved_dev = resolve_device(device)

    out_path_hint = [output_tif] if output_tif is not None else None
    tile_dir, tile_files, ctx = discover_tile_files(
        in_path, pattern=pattern, channel=channel, exclude_paths=out_path_hint
    )
    out_path = Path(output_tif) if output_tif is not None else _default_output_path(in_path, tile_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 合并可选元数据默认值（显式传入参数始终优先于 stitch_context.json）
    resolved_grid = grid_shape
    if resolved_grid is None and positions is None:
        if ctx.grid_shape is not None and ctx.grid_shape[0] * ctx.grid_shape[1] == len(tile_files):
            resolved_grid = ctx.grid_shape
        else:
            resolved_grid = infer_grid_shape(len(tile_files))

    resolved_crop = int(border_crop_px) if border_crop_px is not None else int(ctx.border_crop_px or 0)
    default_overlap = ctx.overlap if ctx.overlap is not None else 0.15
    resolved_overlap = float(overlap) if overlap is not None else float(default_overlap)
    resolved_z_step = float(z_step_um) if z_step_um is not None else ctx.z_step_um

    # 检查输入文件类型与估算体积，自动决定内存高速路径还是低内存 3D 磁盘流式路径
    all_tiff = all(p.suffix.lower() in TIFF_SUFFIXES for p in tile_files)
    use_streaming = False
    stack_info = inspect_tiff_stack(tile_files) if all_tiff else None
    ram_budget_bytes = int(max(float(ram_budget_gb), 0.1) * (1024**3))

    if streaming == "always":
        if not all_tiff or stack_info is None or not stack_info.is_3d:
            raise ValueError("streaming='always' 仅适用于三维 (Z, Y, X) TIFF 图块目录")
        use_streaming = True
    elif streaming == "auto" and stack_info is not None and stack_info.is_3d:
        use_streaming = stack_info.estimated_float32_bytes > ram_budget_bytes

    if use_streaming:
        assert stack_info is not None
        if progress_callback is not None:
            gb = stack_info.estimated_float32_bytes / (1024**3)
            progress_callback(
                f"检测到 3D 大体积数据（展开约 {gb:.2f} GB > 内存预算 {ram_budget_gb:.2f} GB），"
                "自动启用低内存磁盘流式引擎..."
            )
        t_load = 0.0
        t1 = time.perf_counter()
        res = run_streaming_3d_stitching(
            tile_files,
            out_path,
            positions=positions,
            grid_shape=resolved_grid,
            overlap=resolved_overlap,
            scan_order=scan_order,
            modality=modality,
            border_crop_px=resolved_crop,
            vignetting_mode=vignetting_mode,
            photometry_mode=photometry_mode,
            blend_mode=blend_mode,
            register=register,
            align_z=align_z,
            max_shift_px=max_shift_px,
            max_shift_z=max_shift_z,
            crop_to_valid=crop_to_valid,
            output_dtype=output_dtype,
            ri_to_uint16=ri_to_uint16,
            z_step_um=resolved_z_step,
            max_reg_slices=max_reg_slices,
            device=resolved_dev,
            progress_callback=progress_callback,
        )
        t_stitch = time.perf_counter() - t1
        input_tile_shape = [stack_info.z_dim, stack_info.raw_h, stack_info.raw_w]
        input_dtype_str = str(stack_info.orig_dtype)
        out_shape = list(res["diagnostics"]["output_shape"])
        out_dtype_str = str(res["diagnostics"]["output_dtype"])
        preview_source = res["outputs"].get("preview_slice")
        engine_name = "streaming_3d"
    else:
        if progress_callback is not None:
            progress_callback(f"正在载入 {len(tile_files)} 个视野图块至内存（{tile_dir.name}）...")
        t0 = time.perf_counter()
        tiles = [_read_tile_array(p) for p in tile_files]
        t_load = time.perf_counter() - t0
        raw_hw = (int(tiles[0].shape[-2]), int(tiles[0].shape[-1]))
        resolved_max_shift = _resolve_in_ram_max_shift(max_shift_px, raw_hw, resolved_crop, resolved_overlap)

        orig_tile_dtype = np.asarray(tiles[0]).dtype
        t1 = time.perf_counter()
        res = stitch_tiles(
            tiles,
            positions=positions,
            grid_shape=resolved_grid,
            overlap=resolved_overlap,
            scan_order=scan_order,
            modality=modality,
            border_crop_px=resolved_crop,
            vignetting_mode=vignetting_mode,
            photometry_mode=photometry_mode,
            blend_mode=blend_mode,
            register=register,
            align_z=align_z,
            max_shift_px=resolved_max_shift,
            max_shift_z=max_shift_z,
            crop_to_valid=crop_to_valid,
            output_dtype="float32" if (ri_to_uint16 and orig_tile_dtype.kind == "f") else output_dtype,
            device=resolved_dev,
        )
        t_stitch = time.perf_counter() - t1

        stitched = res["outputs"]["image"]
        apply_ri_u16 = bool(
            ri_to_uint16
            and res["diagnostics"].get("modality") == MODALITY_QUANTITATIVE_PHASE
            and orig_tile_dtype.kind == "f"
        )
        if apply_ri_u16:
            stitched = np.clip(np.rint((stitched.astype(np.float32) - 1.0) * 65535.0), 0.0, 65535.0).astype(np.uint16)
            res["outputs"]["image"] = stitched
        elif ri_to_uint16 and orig_tile_dtype.kind == "f" and output_dtype is not None:
            # 非定量折射率浮点数据若指定了 output_dtype，仍按目标位深回写
            stitched = stitched.astype(np.dtype(output_dtype))
            res["outputs"]["image"] = stitched

        use_bigtiff = int(stitched.nbytes) >= BIGTIFF_THRESHOLD_BYTES
        if out_path.suffix.lower() in TIFF_SUFFIXES:
            if stitched.ndim == 3:
                if use_bigtiff:
                    desc = _format_imagej_description(stitched.shape[0], z_step_um=resolved_z_step)
                    with tifffile.TiffWriter(str(out_path), bigtiff=True) as tw:
                        for z in range(stitched.shape[0]):
                            tw.write(
                                stitched[z],
                                photometric="minisblack",
                                description=desc if z == 0 else None,
                                metadata=None,
                            )
                else:
                    ij_meta: dict[str, Any] = {"axes": "ZYX"}
                    if resolved_z_step is not None and resolved_z_step > 0.0:
                        ij_meta["unit"] = "um"
                        ij_meta["spacing"] = float(resolved_z_step)
                    tifffile.imwrite(
                        str(out_path),
                        stitched,
                        imagej=(stitched.dtype in (np.uint8, np.uint16, np.float32)),
                        metadata=ij_meta if stitched.dtype in (np.uint8, np.uint16, np.float32) else None,
                    )
            else:
                tifffile.imwrite(str(out_path), stitched, bigtiff=use_bigtiff)
        else:
            if stitched.ndim != 2:
                raise ValueError(f"三维拼接结果必须保存为 .tif / .tiff 文件，当前目标后缀为 {out_path.suffix!r}")
            ok, buf = cv2.imencode(out_path.suffix or ".png", stitched)
            if not ok:
                raise RuntimeError(f"编码输出图像失败：{out_path}")
            buf.tofile(str(out_path))

        input_tile_shape = [int(d) for d in tiles[0].shape]
        input_dtype_str = str(tiles[0].dtype)
        out_shape = [int(d) for d in stitched.shape]
        out_dtype_str = str(stitched.dtype)
        preview_source = stitched[stitched.shape[0] // 2] if stitched.ndim == 3 else stitched
        engine_name = "in_ram"

    preview_path_str: str | None = None
    if save_preview and preview_source is not None:
        preview_file = out_path.with_name(f"{out_path.stem}_preview.png")
        save_quick_preview_png(preview_source, preview_file, max_side=2048)
        preview_path_str = str(preview_file)

    diag = res["diagnostics"]
    qa = _build_quality_assessment(len(tile_files), res["scalars"], diag, register=register)
    total_seconds = time.perf_counter() - t_all0
    output_size_mb = out_path.stat().st_size / (1024.0 * 1024.0)

    report_path_str: str | None = None
    summary: dict[str, Any] = {
        "input_dir": str(tile_dir),
        "input_files": [str(p) for p in tile_files],
        "num_tiles": len(tile_files),
        "input_tile_shape": input_tile_shape,
        "input_dtype": input_dtype_str,
        "context_file": str(ctx.context_path) if ctx.context_path is not None else None,
        "engine": engine_name,
        "device": resolved_dev,
        "modality": diag.get("modality"),
        "modality_label": diag.get("modality_label"),
        "grid_shape": list(resolved_grid) if resolved_grid is not None else None,
        "resolved_scan_order": (diag.get("topology_check") or {}).get("resolved_scan_order"),
        "overlap": round(resolved_overlap, 6),
        "border_crop_px": resolved_crop,
        "blend_mode": diag.get("blend_mode"),
        "focus_z_slab": diag.get("focus_z_slab"),
        "output_tif": str(out_path),
        "output_shape": out_shape,
        "output_dtype": out_dtype_str,
        "output_size_mb": round(output_size_mb, 3),
        "preview_png": preview_path_str,
        "report_json": None,
        "load_seconds": round(t_load, 3),
        "stitch_seconds": round(t_stitch, 3),
        "total_seconds": round(total_seconds, 3),
        "quality_assessment": qa,
        "scalars": json_safe(res["scalars"]),
        "diagnostics": json_safe(diag),
    }

    if save_report_json:
        report_path = out_path.with_suffix(".stitch_report.json")
        summary["report_json"] = str(report_path)
        report_path_str = str(report_path)
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    summary["report_json"] = report_path_str
    summary_text = format_stitch_summary(summary)
    return res | {"summary": summary, "summary_text": summary_text}


def stitch_tiff_folder(
    input_dir: str | Path,
    output_tif: str | Path | None = None,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    grid_shape: tuple[int, int] | None = None,
    overlap: float | None = None,
    scan_order: str = "auto",
    modality: str = "auto",
    border_crop_px: int | None = None,
    vignetting_mode: str = "auto",
    photometry_mode: str = "auto",
    blend_mode: str = "auto",
    align_z: bool = True,
    max_shift_px: float | None = None,
    crop_to_valid: bool = True,
    output_dtype: str | None = None,
    ri_to_uint16: bool = False,
    streaming: str = "auto",
    ram_budget_gb: float = 1.5,
    device: str = "auto",
    save_report_json: bool = True,
    save_preview: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """兼容旧版函数名的文件夹级拼接入口，内部直接委托给 `stitch_directory`。"""
    return stitch_directory(
        input_dir,
        output_tif,
        pattern=pattern,
        channel=channel,
        grid_shape=grid_shape,
        overlap=overlap,
        scan_order=scan_order,
        modality=modality,
        border_crop_px=border_crop_px,
        vignetting_mode=vignetting_mode,
        photometry_mode=photometry_mode,
        blend_mode=blend_mode,
        align_z=align_z,
        max_shift_px=max_shift_px,
        crop_to_valid=crop_to_valid,
        output_dtype=output_dtype,
        ri_to_uint16=ri_to_uint16,
        streaming=streaming,
        ram_budget_gb=ram_budget_gb,
        device=device,
        save_report_json=save_report_json,
        save_preview=save_preview,
        progress_callback=progress_callback,
    )
