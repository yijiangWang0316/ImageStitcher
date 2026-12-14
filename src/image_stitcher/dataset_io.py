"""目录级显微图像发现、仪器上下文解析与统一自适应推理入口。

本模块负责把底层纯物理算法包装成普通科研用户也能“一条命令 / 三行代码”直接操作的工具：
1. **自动发现图块与安全护栏**：支持 2D/3D TIFF（准确区分平面分储 RGB 与三维 Z 栈）与 2D PNG/JPG/BMP 目录，
   按文件名中的数字自然排序，自动排除历史产物并严格禁止输出路径覆盖原始图块；
2. **可选元数据解析**：若目录（或上级目录）中存在仪器导出的 `stitch_context.json`，
   自动提取网格行列、标称重叠率（含合法的零重叠 `useRepeatRate=1.0`）、预裁边宽度、Z 层间距和通道名；
   声明块数与实际文件数不符时直接报错提醒，绝不静默改写几何；
3. **小图高速 / 大图流式自动切换**：先读文件头估算未压缩体积——2D 或小体积 3D 直接走内存高速通道
   （`stitch_tiles`），超大 3D 体栈（默认 > 1.5 GB）自动切到低内存磁盘 Z 流式引擎
   （`run_streaming_3d_stitching`），全部输出均先写同目录临时文件再原子替换，安全输出 TIFF / BigTIFF、
   快速预览 PNG 与诊断报告。
"""

from __future__ import annotations

import json
import os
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
from .tile_stitching.grid_layout import cast_to_target_dtype, infer_grid_shape
from .tile_stitching.registration_3d import PairRegistration
from .tile_stitching.streaming_pipeline import (
    BIGTIFF_THRESHOLD_BYTES,
    TIFF_SUFFIXES,
    _format_imagej_description,
    _make_sibling_temp_path,
    check_output_conflicts_with_inputs,
    classify_tiff_file,
    connected_component_sizes,
    inspect_tiff_stack,
    is_valid_refractive_index_scale,
    run_streaming_3d_stitching,
)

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

    # 允许 useRepeatRate == 1.0（即合法的 0.0 零重叠相邻扫描），避免误回退到默认 15% 重叠
    repeat_rate: float | None = None
    for val in (sp.get("useRepeatRate"), sp.get("noliveRepeatRate"), plan.get("repeatRate")):
        if val is not None:
            fv = float(val)
            if 0.0 < fv <= 1.0:
                repeat_rate = fv
                break
    overlap = max(0.0, 1.0 - repeat_rate) if repeat_rate is not None else None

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


def infer_modality_from_context(ctx: StitchContext, tile_dir: Path) -> str | None:
    """当 `stitch_context.json` 明确记录了当前通道的采集模态键时，优先返回对应模态。"""
    if not ctx.raw:
        return None
    ch_name = tile_dir.name.strip().lower()
    if not ch_name:
        return None

    name_list = [str(x).strip().lower() for x in (ctx.raw.get("nameList") or [])]
    key_list = [str(x).strip().lower() for x in (ctx.raw.get("keyList") or [])]
    bf_key = str(ctx.raw.get("BFKey") or "").strip().lower()

    matched_key = ""
    if ch_name in name_list:
        idx = name_list.index(ch_name)
        if idx < len(key_list):
            matched_key = key_list[idx]

    plan = ctx.raw.get("samplingPlan") or {}
    for pair in (plan.get("flVec") or []):
        if isinstance(pair, (list, tuple)) and pair and str(pair[0]).strip().lower() == ch_name:
            return "fluorescence"
    for pair in (plan.get("liveVec") or []):
        if isinstance(pair, (list, tuple)) and len(pair) >= 2 and str(pair[0]).strip().lower() == ch_name:
            matched_key = matched_key or str(pair[1]).strip().lower()

    if bf_key and matched_key and matched_key == bf_key:
        return "brightfield"
    if any(tok in matched_key for tok in ("pgt", "odt", "qpi", "dpc", "phase", "ri_")):
        return "quantitative_phase"
    if any(tok in matched_key for tok in ("fl", "fluo", "gfp", "rfp", "dapi", "cy5", "405", "488", "561", "640")):
        return "fluorescence"
    if matched_key in {"bf", "brightfield"} or "brightfield" in matched_key:
        return "brightfield"
    return None


def _is_output_artifact_name(path: Path) -> bool:
    """判断文件名是否属于本工具或常见拼接软件生成的产物名称（如 `*_stitched.tif` / `*_preview.png`）。"""
    stem_low = path.stem.lower()
    return any(h in stem_low for h in _OUTPUT_NAME_HINTS)


def _path_matches_any(candidate: Path, excluded_files: Sequence[Path]) -> bool:
    """判断候选文件是否与排除列表中的任一文件指向同一路径（覆盖大小写、规范化路径与硬链接）。"""
    if not excluded_files:
        return False
    cand_norms = {os.path.normcase(os.path.abspath(str(candidate)))}
    try:
        cand_norms.add(os.path.normcase(str(candidate.resolve())))
    except OSError:
        pass
    for ex in excluded_files:
        ex_norms = {os.path.normcase(os.path.abspath(str(ex)))}
        try:
            ex_norms.add(os.path.normcase(str(ex.resolve())))
        except OSError:
            pass
        if cand_norms & ex_norms:
            return True
        if candidate.exists() and ex.exists():
            try:
                if os.path.samefile(candidate, ex):
                    return True
            except OSError:
                pass
    return False


def _list_matching_files(
    directory: Path,
    *,
    pattern: str = "auto",
    exclude_files: Sequence[str | Path] | None = None,
) -> list[Path]:
    """扫描单个目录下的候选图块文件，按自然数字排序并自动剔除历史拼接产物与显式校准帧。"""
    excluded = [Path(f) for f in (exclude_files or ())]

    def _collect_by_suffixes(suffixes: tuple[str, ...]) -> list[Path]:
        seen: set[Path] = set()
        found: list[Path] = []
        for entry in directory.iterdir():
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if entry.suffix.lower() not in suffixes:
                continue
            if _path_matches_any(entry, excluded):
                continue
            rp = entry.resolve()
            if rp in seen:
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
            if _path_matches_any(entry, excluded):
                continue
            rp = entry.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            candidates.append(entry)
        candidates.sort(key=natural_sort_key)

    # 若目录中同时存在真实原片与历史拼接结果（如 *_stitched.tif / *_preview.png），自动排除后者
    if len(candidates) > 2:
        cleaned = [p for p in candidates if not _is_output_artifact_name(p)]
        if len(cleaned) >= 2:
            candidates = cleaned
    return candidates


def _looks_like_output_directory(directory: Path, *, pattern: str = "auto") -> bool:
    """判断子目录是否为历史输出目录（含 `.stitch_report.json` 或目录内图像全部为拼接产物）。"""
    if any(directory.glob("*.stitch_report.json")):
        return True
    files = _list_matching_files(directory, pattern=pattern)
    return bool(files) and all(_is_output_artifact_name(p) for p in files)


def _unwrap_single_wrapper_dir(
    in_path: Path,
    *,
    pattern: str = "auto",
    exclude_dirs: Sequence[str | Path] | None = None,
    max_depth: int = 2,
) -> Path:
    """若外层目录不含图块和 `stitch_context.json`，且仅含唯一非输出包装子目录（如时间戳目录），
    向下穿透至采集根目录；严格停在通道叶子目录之外，避免吞掉 `root/488nm/` 这类单通道目录。
    """
    excluded = {Path(d).resolve() for d in (exclude_dirs or ())}

    def _candidate_subdirs(directory: Path) -> list[Path]:
        out: list[Path] = []
        for sub in sorted(directory.iterdir(), key=natural_sort_key):
            if not sub.is_dir():
                continue
            if sub.resolve() in excluded:
                continue
            low = sub.name.lower()
            if any(low.startswith(pref) for pref in _IGNORED_SUBDIR_PREFIXES):
                continue
            if _looks_like_output_directory(sub, pattern=pattern):
                continue
            out.append(sub)
        return out

    cur = in_path
    for _ in range(max_depth):
        if (cur / "stitch_context.json").is_file():
            return cur
        if len(_list_matching_files(cur, pattern=pattern)) >= 2:
            return cur
        subdirs = _candidate_subdirs(cur)
        if len(subdirs) != 1:
            return cur
        child = subdirs[0]
        # 通道自身的采集上下文和附属目录不影响直接图块的优先级。
        child_has_tiles = len(_list_matching_files(child, pattern=pattern)) >= 2
        if child_has_tiles:
            return cur
        cur = child
    return cur


def list_channel_directories(
    input_dir: str | Path,
    *,
    pattern: str = "auto",
    exclude_dirs: Sequence[str | Path] | None = None,
    exclude_files: Sequence[str | Path] | None = None,
) -> list[Path]:
    """列出多通道采集根目录下所有包含至少 2 个原始视野文件的通道子目录（自动跳过输出目录并穿透单层包装目录）。"""
    in_path = Path(input_dir)
    if not in_path.is_dir():
        return []
    in_path = _unwrap_single_wrapper_dir(in_path, pattern=pattern, exclude_dirs=exclude_dirs)
    excluded = {Path(d).resolve() for d in (exclude_dirs or ())}
    ctx = load_stitch_context(in_path)
    ordered_dirs: list[Path] = []
    seen: set[Path] = set()

    # 优先按 stitch_context.json 中记录的 nameList 顺序排布
    for name in ctx.channels:
        sub = in_path / name
        if not sub.is_dir():
            continue
        rp = sub.resolve()
        if rp in excluded or rp in seen:
            continue
        if len(_list_matching_files(sub, pattern=pattern, exclude_files=exclude_files)) >= 2:
            seen.add(rp)
            ordered_dirs.append(sub)

    for sub in sorted(in_path.iterdir(), key=natural_sort_key):
        if not sub.is_dir():
            continue
        rp = sub.resolve()
        if rp in excluded or rp in seen:
            continue
        low = sub.name.lower()
        if any(low.startswith(pref) for pref in _IGNORED_SUBDIR_PREFIXES):
            continue
        if _looks_like_output_directory(sub, pattern=pattern):
            continue
        if len(_list_matching_files(sub, pattern=pattern, exclude_files=exclude_files)) >= 2:
            seen.add(rp)
            ordered_dirs.append(sub)
    return ordered_dirs


def list_incomplete_channel_directories(
    input_dir: str | Path,
    *,
    pattern: str = "auto",
    exclude_dirs: Sequence[str | Path] | None = None,
    exclude_files: Sequence[str | Path] | None = None,
) -> list[tuple[Path, int]]:
    """查找磁盘上已存在但残缺的通道目录（仅 1 张原片，或元数据明确声明但目录为空）。"""
    in_path = Path(input_dir)
    if not in_path.is_dir():
        return []
    in_path = _unwrap_single_wrapper_dir(in_path, pattern=pattern, exclude_dirs=exclude_dirs)
    excluded = {Path(d).resolve() for d in (exclude_dirs or ())}
    names = load_stitch_context(in_path).raw.get("nameList") or []
    declared = {str(name).casefold(): str(name) for name in names}
    incomplete: list[tuple[Path, int]] = []
    for sub in sorted(in_path.iterdir(), key=natural_sort_key):
        if not sub.is_dir() or sub.resolve() in excluded:
            continue
        low = sub.name.casefold()
        is_declared = declared.pop(low, None) is not None
        if not is_declared:
            if any(low.startswith(pref) for pref in _IGNORED_SUBDIR_PREFIXES) or low in {"metadata", "logs", "qc"}:
                continue
            if _looks_like_output_directory(sub, pattern=pattern):
                continue
        files = _list_matching_files(sub, pattern=pattern, exclude_files=exclude_files)
        n = sum(not _is_output_artifact_name(p) for p in files)
        if n == 1 or (is_declared and n == 0):
            incomplete.append((sub, n))
    return incomplete


def list_missing_declared_channels(
    input_dir: str | Path,
    *,
    pattern: str = "auto",
    exclude_dirs: Sequence[str | Path] | None = None,
) -> list[str]:
    """列出 `stitch_context.json` 的 `nameList` 中声明但磁盘上不存在对应目录的通道名。"""
    in_path = Path(input_dir)
    if not in_path.is_dir():
        return []
    in_path = _unwrap_single_wrapper_dir(in_path, pattern=pattern, exclude_dirs=exclude_dirs)
    names = load_stitch_context(in_path).raw.get("nameList") or []
    if not names:
        return []
    existing = {sub.name.casefold() for sub in in_path.iterdir() if sub.is_dir()}
    return [str(name) for name in names if str(name).casefold() not in existing]


def discover_tile_files(
    input_dir: str | Path,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    exclude_dirs: Sequence[str | Path] | None = None,
    exclude_files: Sequence[str | Path] | None = None,
) -> tuple[Path, list[Path], StitchContext]:
    """定位输入目录中的视野文件列表与可选 `stitch_context.json`。

    支持直接传入单通道图块目录，或传入含多个通道子目录的采集根目录并配合 `channel` 参数指定通道。
    """
    in_path = Path(input_dir)
    if not in_path.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{in_path}")

    if channel:
        # 优先在原始输入目录下直接匹配显式通道，再尝试解包后的采集根目录
        roots_to_try = [in_path]
        unwrapped = _unwrap_single_wrapper_dir(in_path, pattern=pattern, exclude_dirs=exclude_dirs)
        if unwrapped.resolve() != in_path.resolve():
            roots_to_try.append(unwrapped)
        target: Path | None = None
        for root_cand in roots_to_try:
            direct = root_cand / channel
            if direct.is_dir():
                target = direct
                break
            for sub in root_cand.iterdir():
                if sub.is_dir() and sub.name.lower() == channel.lower():
                    target = sub
                    break
            if target is not None:
                break
        if target is None:
            avail = [
                d.name
                for d in list_channel_directories(
                    unwrapped, pattern=pattern, exclude_dirs=exclude_dirs, exclude_files=exclude_files
                )
            ]
            raise FileNotFoundError(
                f"在 {unwrapped} 下未找到通道子目录 {channel!r}；检测到的可用通道：{avail}"
            )
        files = _list_matching_files(target, pattern=pattern, exclude_files=exclude_files)
        if len(files) < 2:
            raise FileNotFoundError(f"通道目录 {target} 下至少需要 2 个视野文件，实际找到 {len(files)} 个")
        return target, files, load_stitch_context(target)

    search_root = _unwrap_single_wrapper_dir(in_path, pattern=pattern, exclude_dirs=exclude_dirs)

    files = _list_matching_files(search_root, pattern=pattern, exclude_files=exclude_files)
    if len(files) >= 2:
        return search_root, files, load_stitch_context(search_root)

    channel_dirs = list_channel_directories(
        search_root, pattern=pattern, exclude_dirs=exclude_dirs, exclude_files=exclude_files
    )
    if len(channel_dirs) == 1:
        sub = channel_dirs[0]
        sub_files = _list_matching_files(sub, pattern=pattern, exclude_files=exclude_files)
        return sub, sub_files, load_stitch_context(sub)
    if len(channel_dirs) > 1:
        names = [d.name for d in channel_dirs]
        raise ValueError(
            f"检测到 {search_root} 下包含多个通道子目录：{names}。"
            f"请直接传入对应子目录，或指定 channel={names[0]!r}"
            f"（命令行可用 --channel \"{names[0]}\" 或 --channel all 逐一拼接）。"
        )

    raise FileNotFoundError(
        f"在 {in_path} 下按模式 {pattern!r} 至少需要 2 个视野图像文件"
        f"（TIFF / PNG / JPG / BMP），实际找到 {len(files)} 个"
    )


def _rgb_to_luminance(rgb_hwc: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    """将 2D RGB/RGBA 数组按 ITU-R BT.601 亮度权重安全转为单通道灰度并保持原位深。"""
    rgb = rgb_hwc[:, :, :3].astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return cast_to_target_dtype(gray, orig_dtype, None)


def _read_tile_array(path: Path) -> np.ndarray:
    """读取单个 2D/3D 视野图像文件，依据精确轴标签区分平面分储 RGB 与三维 Z 栈。"""
    if path.suffix.lower() in TIFF_SUFFIXES:
        layout = classify_tiff_file(path)
        arr = tifffile.imread(str(path))
        if layout.is_rgb:
            if layout.rgb_layout == "planar":
                arr = np.moveaxis(arr, 0, -1)
            return _rgb_to_luminance(arr, layout.dtype)
        # 压缩单通道文件中长度为 1 的冗余轴
        if arr.ndim > 2:
            arr = np.squeeze(arr)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim not in (2, 3):
            raise ValueError(f"单通道 TIFF 读取结果维度异常（{path.name}）：{arr.shape}")
        return arr

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    arr = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"无法读取图像文件：{path}")
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    if arr.ndim != 2:
        raise ValueError(f"仅支持二维灰度或 RGB 常规图像，{path.name} 的形状为 {arr.shape}")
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
    tmp_path = _make_sibling_temp_path(out)
    try:
        buf.tofile(str(tmp_path))
        os.replace(str(tmp_path), str(out))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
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
    """结合配准边数、连通覆盖率、闭环误差与在焦检测状态给出严格的人话版质量自检结论。"""
    comp_sizes = _links_from_diagnostics(n_tiles, diag)
    reg_pairs = int(scalars.get("registered_pairs", 0))
    cand_links = int(diag.get("num_candidate_links", reg_pairs))
    mean_rbncc = float(scalars.get("mean_rbncc", 0.0))
    rms_xy = float(scalars.get("loop_residual_rms_xy", 0.0))
    warnings: list[str] = []

    topo_warn = (diag.get("topology_check") or {}).get("warning")
    if topo_warn:
        warnings.append(str(topo_warn))

    if diag.get("focus_slab_uniform_fallback"):
        warnings.append("三维全栈未检测到明显清晰度单峰（已回退至中央 Z 块配准），请确认样本是否存在有效结构层。")

    if register and n_tiles > 1:
        if reg_pairs == 0:
            warnings.append(
                "未能锁定任何有效重叠配准边，已退回标称位置；请核对网格行列、重叠率 --overlap 与扫描顺序。"
            )
        else:
            # 只要主连通分量未覆盖绝大多数视野（小网格不允许缺片；大网格至多容忍 1 个纯黑孤立角），立即告警
            min_main_comp = max(n_tiles - 1, int(np.ceil(0.85 * n_tiles))) if n_tiles >= 8 else n_tiles
            if comp_sizes[0] < min_main_comp or (len(comp_sizes) > 1 and comp_sizes[1] >= 2):
                warnings.append(
                    f"位姿图未完全连通（连通分量 {comp_sizes}，有效边 {reg_pairs}/{cand_links}），"
                    "存在未锁定或断裂的视野，请核对 --scan-order / --overlap 或适当增大 --max-shift。"
                )
            elif cand_links > 0 and reg_pairs < max(1, int(np.ceil(0.5 * cand_links))):
                warnings.append(
                    f"有效配准边比例偏低（{reg_pairs}/{cand_links}），请检查是否存在空视野或重叠率偏差。"
                )
            if mean_rbncc < 0.18:
                warnings.append(
                    f"平均重叠互相关偏低（{mean_rbncc:.3f}），请检查样本是否大面积为空或扫描顺序有误。"
                )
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
    safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", tile_dir.name).strip(" .") or "mosaic"
    return input_dir / "ImageStitcher_output" / f"{safe_stem}_stitched.tif"


def _check_output_conflicts_with_inputs(
    tile_files: Sequence[Path],
    planned_outputs: Sequence[Path],
) -> None:
    """复用流式引擎的统一路径冲突校验（兼容规范化路径、符号链接与同文件别名）。"""
    check_output_conflicts_with_inputs(tile_files, planned_outputs)


def _atomic_write_in_ram_output(
    out_path: Path,
    stitched: np.ndarray,
    *,
    z_step_um: float | None,
) -> None:
    """先写入同目录临时文件再原子替换目标输出，避免中途异常破坏已有结果。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _make_sibling_temp_path(out_path)
    use_bigtiff = int(stitched.nbytes) >= BIGTIFF_THRESHOLD_BYTES
    try:
        if out_path.suffix.lower() in TIFF_SUFFIXES:
            if stitched.ndim == 3:
                if use_bigtiff:
                    desc = _format_imagej_description(stitched.shape[0], z_step_um=z_step_um)
                    with tifffile.TiffWriter(str(tmp_path), bigtiff=True) as tw:
                        for z in range(stitched.shape[0]):
                            tw.write(
                                stitched[z],
                                photometric="minisblack",
                                description=desc if z == 0 else None,
                                metadata=None,
                            )
                else:
                    ij_ok = stitched.dtype in (np.uint8, np.uint16, np.float32)
                    ij_meta: dict[str, Any] | None = None
                    if ij_ok:
                        ij_meta = {"axes": "ZYX"}
                        if z_step_um is not None and z_step_um > 0.0:
                            ij_meta["unit"] = "um"
                            ij_meta["spacing"] = float(z_step_um)
                    tifffile.imwrite(str(tmp_path), stitched, imagej=ij_ok, metadata=ij_meta)
            else:
                tifffile.imwrite(str(tmp_path), stitched, bigtiff=use_bigtiff)
        else:
            if stitched.ndim != 2:
                raise ValueError(
                    f"三维拼接结果必须保存为 .tif / .tiff 文件，当前目标后缀为 {out_path.suffix!r}"
                )
            ok, buf = cv2.imencode(out_path.suffix or ".png", stitched)
            if not ok:
                raise RuntimeError(f"编码输出图像失败：{out_path}")
            buf.tofile(str(tmp_path))
        os.replace(str(tmp_path), str(out_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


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
    grid_src_tag = "（自动推断）" if summary.get("grid_source") == "inferred" else ""
    ov_src_tag = "（默认）" if summary.get("overlap_source") == "default_0.15" else ""
    grid_str = (
        f"{summary['grid_shape'][0]}×{summary['grid_shape'][1]}{grid_src_tag}"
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
            f"重叠 {float(summary.get('overlap', 0.0)) * 100.0:.1f}%{ov_src_tag} | "
            f"裁边 {summary.get('border_crop_px', 0)} px | 融合 {summary.get('blend_mode', '-')}"
        ),
        (
            f"配准自检   : [{qa.get('status', 'OK')}] 有效边 {qa.get('valid_edges', 0)}/{qa.get('total_edges', 0)} | "
            f"连通分量 {qa.get('connected_components', [])} | 平均相关 {float(scalars.get('mean_rbncc', 0.0)):.3f} | "
            f"闭环误差 XY={float(scalars.get('loop_residual_rms_xy', 0.0)):.2f}px, "
            f"Z={float(scalars.get('loop_residual_rms_z', 0.0)):.2f}层"
        ),
        f"结果文件   : {summary['output_tif']}（{shape_str} {summary['output_dtype']}，{size_str}）",
    ]
    riesz_info = (summary.get("diagnostics") or {}).get("periodic_riesz_dewrap") or {}
    if riesz_info.get("enabled"):
        lf_b = float(riesz_info.get("overlap_lf_rms_before", 0.0))
        lf_a = float(riesz_info.get("overlap_lf_rms_after", 0.0))
        scope_tag = ""
        if riesz_info.get("scope") == "per_z_slice":
            scope_tag = f"{int(riesz_info.get('enabled_z_count', 0))}/{int(riesz_info.get('total_z_slices', 0))} 层，"
        lines.insert(
            -1,
            f"去卷绕精修 : 已启用 2D Riesz 边界层去卷绕（{scope_tag}重叠低频 RMS {lf_b:.4g} -> {lf_a:.4g}）",
        )
    if summary.get("preview_png"):
        lines.append(f"快速预览   : {summary['preview_png']}")
    if summary.get("report_json"):
        lines.append(f"诊断报告   : {summary['report_json']}")
    lines.append(f"总耗时     : {float(summary.get('total_seconds', summary.get('stitch_seconds', 0.0))):.2f} s")
    for w in qa.get("warnings", []):
        lines.append(f"[注意] {w}")
    lines.append("=" * 68)
    return "\n".join(lines)


def _validate_output_path(path: Path, *, image: bool = True) -> None:
    """在预检和实际计算前检查能静态确定的路径与编码器错误。"""
    if path.exists() and not path.is_file():
        raise ValueError(f"输出路径不是普通文件：{path}")
    for parent in path.parents:
        if parent.exists():
            if not parent.is_dir():
                raise ValueError(f"输出路径的上级不是目录：{parent}")
            break
    if image and path.suffix.lower() not in TIFF_SUFFIXES and not cv2.haveImageWriter(path.suffix or ".png"):
        raise ValueError(f"不支持的图像输出后缀：{path.suffix!r}")


def _validate_tile_correspondence(reference: Sequence[Path], current: Sequence[Path]) -> None:
    """同名可直接核对，否则仅剥离明确的通道和维度标签，保留固定行号等空间坐标。"""
    marker = re.compile(r"(?i)(?<![a-z0-9])(?:\d+(?:\.\d+)?nm|(?:channel|ch|fl)[_-]?\d+|[23]d)(?![a-z0-9])")

    def identities(files: Sequence[Path]) -> list[tuple[int, ...]]:
        ids = []
        for path in files:
            stem = marker.sub("", path.stem)
            ids.append(tuple(int(tok) for tok in re.findall(r"\d+", stem)))
        return ids

    ref = [p.stem.casefold() for p in reference]
    if ref == [p.stem.casefold() for p in current] and len(set(ref)) == len(ref):
        return
    expected = identities(reference)
    if not all(expected) or len(set(expected)) != len(expected) or expected != identities(current):
        raise ValueError("视野编号不对应或无法唯一确认，请检查各通道文件名和排序后再复用坐标")


_MAX_VALID_COORD_SPAN = 1_000_000.0


def _validate_canvas_area(pos: np.ndarray, tile_hw: tuple[int, int] = (1, 1)) -> None:
    # 流式引擎也必须为整张 XY 平面分配稠密缓冲，不能只限制单轴跨度。
    h, w = np.ceil(np.ptp(pos[:, -2:], axis=0)).astype(np.int64) + tile_hw
    if int(h) * int(w) > np.iinfo(np.int32).max:
        raise ValueError(f"外部坐标要求的画布 {h}×{w} 超过单平面 2^31-1 像素限制")


def _validate_positions_array(
    raw_pos: Any,
    *,
    expected_count: int | None = None,
    source_label: str = "positions",
) -> np.ndarray:
    """严格校验全局视野坐标（拒绝布尔/字符串、非有限值、全重复坐标及极端超大画布坐标）。"""
    if isinstance(raw_pos, np.ndarray):
        if raw_pos.dtype == np.bool_ or raw_pos.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{source_label} 必须为实数数值矩阵，当前 dtype={raw_pos.dtype}")
        pos = np.asarray(raw_pos, dtype=np.float64)
    else:
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) == 0:
            raise ValueError(f"{source_label} 必须为非空二维实数列表")
        rows_checked: list[list[float]] = []
        row_width: int | None = None
        for r_idx, row in enumerate(raw_pos):
            if not isinstance(row, (list, tuple)):
                raise ValueError(f"{source_label}[{r_idx}] 不是合法坐标行")
            if row_width is None:
                row_width = len(row)
            elif len(row) != row_width:
                raise ValueError(f"{source_label}[{r_idx}] 列数不一致（预期 {row_width}，实际 {len(row)}）")
            parsed_row: list[float] = []
            for val in row:
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{source_label}[{r_idx}] 包含非数值元素：{val!r}")
                try:
                    parsed_row.append(float(val))
                except OverflowError as exc:
                    raise ValueError(f"{source_label}[{r_idx}] 的坐标超出数值范围") from exc
            rows_checked.append(parsed_row)
        pos = np.asarray(rows_checked, dtype=np.float64)

    if pos.ndim != 2 or pos.shape[0] < 1 or pos.shape[1] not in (2, 3):
        raise ValueError(f"{source_label} 形状必须为 (N, 2) 或 (N, 3)，当前为 {pos.shape}")
    if expected_count is not None and pos.shape[0] != expected_count:
        raise ValueError(f"{source_label} 视野数量为 {pos.shape[0]}，与当前目录实际视野数 {expected_count} 不一致")
    if not np.all(np.isfinite(pos)):
        raise ValueError(f"{source_label} 包含 NaN 或 Inf")
    if float(np.max(np.abs(pos))) > _MAX_VALID_COORD_SPAN:
        raise ValueError(f"{source_label} 坐标幅值超出安全画布范围（>{_MAX_VALID_COORD_SPAN:g} px）")
    xy = pos[:, 1:3] if pos.shape[1] == 3 else pos
    span_xy = np.ptp(xy, axis=0)
    if float(np.max(span_xy)) > _MAX_VALID_COORD_SPAN:
        raise ValueError(f"{source_label} 横向坐标跨度过大：{span_xy.tolist()}")
    if len(np.unique(xy, axis=0)) < len(xy) or (len(xy) > 1 and float(np.max(span_xy)) < 1e-6):
        raise ValueError(f"{source_label} 中存在横向坐标重合的视野，请检查坐标文件")
    _validate_canvas_area(pos)
    return pos


def _read_position_report(report_path: str | Path, expected_count: int | None = None) -> tuple[np.ndarray, dict]:
    p = Path(report_path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到坐标参考报告文件：{p}")
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    diag = data.get("diagnostics") if isinstance(data, dict) else None
    raw_pos = diag.get("positions") if isinstance(diag, dict) else None
    if raw_pos is None and isinstance(data, dict):
        raw_pos = data.get("positions")
    if raw_pos is None:
        raise ValueError(f"报告文件 {p.name} 中未找到 diagnostics.positions 字段")
    pos = _validate_positions_array(
        raw_pos, expected_count=expected_count, source_label=f"报告文件 {p.name} 中的 positions"
    )
    if "num_tiles" in data and (type(data["num_tiles"]) is not int or data["num_tiles"] != len(pos)):
        raise ValueError("坐标报告 num_tiles 与视野数量不一致")
    return pos, data


def load_positions_from_report(report_path: str | Path) -> np.ndarray:
    """从既有 `.stitch_report.json` 诊断报告中加载并严格校验全局视野坐标 `(N, 2)` 或 `(N, 3)`。"""
    return _read_position_report(report_path)[0]


def _check_position_reference(report: dict, files: Sequence[Path], eff_hw: tuple[int, int]) -> str | None:
    if "input_tile_shape" in report:
        shape = report["input_tile_shape"]
        crop = report.get("border_crop_px", 0)
        if (
            not isinstance(shape, list)
            or len(shape) not in (2, 3)
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(crop) is not int
            or crop < 0
            or tuple(n - 2 * crop for n in shape[-2:]) != eff_hw
        ):
            raise ValueError(f"坐标报告与当前视野的有效横向尺寸不符，当前为 {eff_hw}")
    if "input_files" not in report:
        return "坐标报告无 input_files，无法核对视野顺序，请确认原始采集编号一致。"
    names = report["input_files"]
    if not isinstance(names, list) or len(names) != len(files) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("坐标报告 input_files 文件清单无效或与视野数量不一致")
    _validate_tile_correspondence([Path(n.replace("\\", "/")) for n in names], files)
    return None


def _load_calibration_frame(
    ref: str | Path | np.ndarray | float | int | None,
    raw_hw: tuple[int, int],
    border_crop_px: int,
) -> np.ndarray | None:
    """加载平场/暗场参考帧（支持文件路径、2D/3D 数组或实数标量），并与原片预裁边尺寸严格对齐。"""
    if ref is None:
        return None
    c = int(border_crop_px)
    expected_hw = (raw_hw[0] - 2 * c, raw_hw[1] - 2 * c)
    if isinstance(ref, (bool, np.bool_)):
        raise ValueError("平场/暗场参考帧不能为布尔值")
    if isinstance(ref, (int, float, np.integer, np.floating)):
        val = float(ref)
        if not np.isfinite(val):
            raise ValueError("平场/暗场标量参考值包含 NaN 或 Inf")
        return np.full(expected_hw, val, dtype=np.float32)
    if isinstance(ref, (str, Path)):
        ref_path = Path(ref)
        if not ref_path.is_file():
            raise FileNotFoundError(f"找不到平场/暗场参考帧文件：{ref_path}")
        arr = _read_tile_array(ref_path)
    else:
        arr = np.asarray(ref)
        if arr.dtype == np.bool_:
            raise ValueError("平场/暗场参考帧不能为布尔数组")
        if arr.ndim == 0:
            val = float(arr.item())
            if not np.isfinite(val):
                raise ValueError("平场/暗场标量参考值包含 NaN 或 Inf")
            return np.full(expected_hw, val, dtype=np.float32)
    arr_f = np.asarray(arr, dtype=np.float32)
    if arr_f.ndim == 3:
        arr_f = arr_f.mean(axis=0, dtype=np.float32)
    if arr_f.ndim != 2:
        raise ValueError(f"平场/暗场参考帧必须为 2D/3D 灰度图像或标量，当前形状为 {arr_f.shape}")
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("平场/暗场参考帧包含 NaN 或 Inf，请先清理异常像素后再传入")
    if c > 0 and arr_f.shape == raw_hw:
        arr_f = np.ascontiguousarray(arr_f[c:-c, c:-c])
    if arr_f.shape != expected_hw:
        raise ValueError(
            f"平场/暗场参考帧尺寸 {arr_f.shape} 与图块有效尺寸 {expected_hw}"
            f"（原片 {raw_hw}，裁边 {c} px）不匹配"
        )
    return arr_f


def _build_directory_execution_plan(
    input_dir: str | Path,
    output_tif: str | Path | None = None,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    positions_source: str | Path | None = None,
    grid_shape: tuple[int, int] | None = None,
    overlap: float | None = None,
    modality: str = "auto",
    border_crop_px: int | None = None,
    flat_field: str | Path | np.ndarray | float | int | None = None,
    dark_field: str | Path | np.ndarray | float | int | None = None,
    z_step_um: float | None = None,
    streaming: str = "auto",
    ram_budget_gb: float = 1.5,
    device: str = "auto",
    save_report_json: bool = True,
    save_preview: bool = True,
) -> dict[str, Any]:
    """构建并全量校验目录拼接执行计划（`--dry-run` 预检与 `stitch_directory` 严格共享此路径）。"""
    if streaming not in SUPPORTED_STREAMING_MODES:
        raise ValueError(f"不支持的流式开关 streaming={streaming!r}，可选：{SUPPORTED_STREAMING_MODES}")

    in_path = Path(input_dir)
    resolved_dev = resolve_device(device)

    # 先识别显式校准文件，在图块发现阶段将其自动排除（防校准帧混入原片），同时保留于保护列表防覆盖
    cal_file_paths: list[Path] = []
    if isinstance(flat_field, (str, Path)):
        cal_file_paths.append(Path(flat_field))
    if isinstance(dark_field, (str, Path)):
        cal_file_paths.append(Path(dark_field))

    tile_dir, tile_files, ctx = discover_tile_files(
        in_path, pattern=pattern, channel=channel, exclude_files=cal_file_paths
    )
    out_path = Path(output_tif) if output_tif is not None else _default_output_path(in_path, tile_dir)

    planned_outputs = [out_path]
    preview_file = out_path.with_name(f"{out_path.stem}_preview.png")
    report_file = out_path.with_suffix(".stitch_report.json")
    if save_preview:
        planned_outputs.append(preview_file)
    if save_report_json:
        planned_outputs.append(report_file)

    protected_inputs: list[Path] = list(tile_files) + list(cal_file_paths)
    if positions_source is not None:
        protected_inputs.append(Path(positions_source))
    _check_output_conflicts_with_inputs(protected_inputs, planned_outputs)
    for target in planned_outputs:
        _validate_output_path(target, image=target != report_file)

    resolved_positions: np.ndarray | None = None
    position_report = None
    if positions_source is not None:
        resolved_positions, position_report = _read_position_report(positions_source, len(tile_files))
    if positions is not None:
        supplied = _validate_positions_array(positions, expected_count=len(tile_files))
        if resolved_positions is not None and not np.array_equal(supplied, resolved_positions):
            raise ValueError("显式 positions 与 positions_source 的坐标不一致")
        resolved_positions = supplied

    resolved_grid = grid_shape
    if resolved_positions is not None:
        grid_source = "positions"
    elif resolved_grid is not None:
        r_g, c_g = int(resolved_grid[0]), int(resolved_grid[1])
        if r_g <= 0 or c_g <= 0 or r_g * c_g != len(tile_files):
            raise ValueError(
                f"显式指定的网格 {r_g}×{c_g}（需要 {r_g * c_g} 个视野）与目录 {tile_dir} "
                f"中实际视野数 {len(tile_files)} 不匹配"
            )
        resolved_grid = (r_g, c_g)
        grid_source = "explicit"
    elif ctx.grid_shape is not None:
        expected_n = ctx.grid_shape[0] * ctx.grid_shape[1]
        if expected_n != len(tile_files):
            raise ValueError(
                f"元数据 {ctx.context_path.name if ctx.context_path else 'stitch_context.json'} "
                f"声明扫描网格为 {ctx.grid_shape[0]}×{ctx.grid_shape[1]}（应有 {expected_n} 个视野），"
                f"但目录 {tile_dir} 中实际找到 {len(tile_files)} 个文件；"
                "请检查是否存在缺片，或显式通过 --rows / --cols 指定目标网格。"
            )
        resolved_grid = ctx.grid_shape
        grid_source = "context"
    else:
        resolved_grid = infer_grid_shape(len(tile_files))
        grid_source = "inferred"

    resolved_crop = int(border_crop_px) if border_crop_px is not None else int(ctx.border_crop_px or 0)
    if overlap is not None:
        resolved_overlap = float(overlap)
        overlap_source = "explicit"
    elif ctx.overlap is not None:
        resolved_overlap = float(ctx.overlap)
        overlap_source = "context"
    else:
        resolved_overlap = 0.15
        overlap_source = "default_0.15"
    if not np.isfinite(resolved_overlap) or not (0.0 <= resolved_overlap < 0.9):
        raise ValueError(f"重叠比例 overlap 必须位于 [0.0, 0.9) 内，当前为 {resolved_overlap}")

    resolved_z_step = float(z_step_um) if z_step_um is not None else ctx.z_step_um
    effective_modality = modality
    if effective_modality == "auto":
        effective_modality = infer_modality_from_context(ctx, tile_dir) or "auto"

    all_tiff = all(p.suffix.lower() in TIFF_SUFFIXES for p in tile_files)
    stack_info = inspect_tiff_stack(tile_files) if all_tiff else None
    if stack_info is not None and stack_info.is_3d and out_path.suffix.lower() not in TIFF_SUFFIXES:
        raise ValueError(f"三维拼接结果必须保存为 .tif / .tiff 文件，当前目标后缀为 {out_path.suffix!r}")

    if stack_info is not None:
        raw_hw = (int(stack_info.raw_h), int(stack_info.raw_w))
        tile_shape = (
            [stack_info.z_dim, stack_info.raw_h, stack_info.raw_w]
            if stack_info.is_3d
            else [stack_info.raw_h, stack_info.raw_w]
        )
        dtype_str = str(stack_info.orig_dtype)
        est_gb = stack_info.estimated_float32_bytes / (1024**3)
        is_3d = stack_info.is_3d
    else:
        first = _read_tile_array(tile_files[0])
        raw_hw = (int(first.shape[-2]), int(first.shape[-1]))
        tile_shape = [int(d) for d in first.shape]
        dtype_str = str(first.dtype)
        est_gb = (len(tile_files) * first.size * 4) / (1024**3)
        is_3d = first.ndim == 3
        del first
        for path in tile_files[1:]:
            tile = _read_tile_array(path)
            if list(tile.shape) != tile_shape or str(tile.dtype) != dtype_str:
                raise ValueError(f"{path.name} 尺寸或数据类型不一致，预期 {tile_shape} {dtype_str}")
            del tile

    if resolved_crop < 0 or 2 * resolved_crop >= min(raw_hw[0], raw_hw[1]) - 16:
        raise ValueError(f"裁边宽度 border_crop_px={resolved_crop} 超出单视野尺寸 {raw_hw} 合法范围")

    eff_hw = (raw_hw[0] - 2 * resolved_crop, raw_hw[1] - 2 * resolved_crop)
    if resolved_positions is not None:
        _validate_canvas_area(resolved_positions, eff_hw)
    position_warning = None
    if position_report is not None:
        position_warning = _check_position_reference(position_report, tile_files, eff_hw)

    ff_arr = _load_calibration_frame(flat_field, raw_hw, resolved_crop)
    df_arr = _load_calibration_frame(dark_field, raw_hw, resolved_crop)

    ram_budget_bytes = int(max(float(ram_budget_gb), 0.1) * (1024**3))
    if streaming == "always":
        if not all_tiff or stack_info is None or not stack_info.is_3d:
            raise ValueError("streaming='always' 仅适用于三维 (Z, Y, X) TIFF 图块目录")
        use_streaming = True
    else:
        use_streaming = (
            streaming == "auto"
            and stack_info is not None
            and stack_info.is_3d
            and stack_info.estimated_float32_bytes > ram_budget_bytes
        )
    engine = "streaming_3d" if use_streaming else "in_ram"
    shape_str = "×".join(str(x) for x in tile_shape)
    grid_desc = f"{resolved_grid[0]}×{resolved_grid[1]}" if resolved_grid is not None else "外部坐标"
    grid_line = (
        f"计划网格   : {grid_desc} ({grid_source}) | "
        f"重叠 {resolved_overlap * 100.0:.1f}% | 裁边 {resolved_crop} px"
    )
    lines = [
        "=" * 68,
        "ImageStitcher 预检计划（--dry-run，未写入任何文件）",
        "-" * 68,
        f"输入目录   : {tile_dir}（{len(tile_files)} 个视野，单片 {shape_str} {dtype_str}）",
        f"元数据文件 : {ctx.context_path if ctx.context_path is not None else '无（自动推断 / 命令行参数）'}",
        grid_line,
        f"模态与引擎 : 模态 {effective_modality} | 展开体积 ~{est_gb:.2f} GB | 引擎 {engine} | 设备 {resolved_dev}",
        f"计划输出   : {out_path}",
        "=" * 68,
    ]
    if position_warning:
        lines.insert(-1, f"[注意] {position_warning}")
    return {
        "position_warning": position_warning,
        "tile_dir": tile_dir,
        "tile_files": tile_files,
        "ctx": ctx,
        "out_path": out_path,
        "preview_file": preview_file,
        "report_file": report_file,
        "planned_outputs": planned_outputs,
        "protected_inputs": protected_inputs,
        "resolved_positions": resolved_positions,
        "resolved_grid": resolved_grid,
        "grid_source": grid_source,
        "resolved_overlap": resolved_overlap,
        "overlap_source": overlap_source,
        "resolved_crop": resolved_crop,
        "resolved_z_step": resolved_z_step,
        "effective_modality": effective_modality,
        "all_tiff": all_tiff,
        "stack_info": stack_info,
        "raw_hw": raw_hw,
        "eff_hw": eff_hw,
        "ff_arr": ff_arr,
        "df_arr": df_arr,
        "use_streaming": use_streaming,
        "input_dir": str(tile_dir),
        "num_tiles": len(tile_files),
        "tile_shape": tile_shape,
        "dtype": dtype_str,
        "is_3d": is_3d,
        "estimated_gb": round(est_gb, 3),
        "grid_shape": list(resolved_grid) if resolved_grid is not None else None,
        "overlap": resolved_overlap,
        "border_crop_px": resolved_crop,
        "modality": effective_modality,
        "engine": engine,
        "device": resolved_dev,
        "output_tif": str(out_path),
        "context_file": str(ctx.context_path) if ctx.context_path is not None else None,
        "summary_text": "\n".join(lines),
    }


def inspect_directory_plan(
    input_dir: str | Path,
    output_tif: str | Path | None = None,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    positions_source: str | Path | None = None,
    grid_shape: tuple[int, int] | None = None,
    overlap: float | None = None,
    modality: str = "auto",
    border_crop_px: int | None = None,
    flat_field: str | Path | np.ndarray | float | int | None = None,
    dark_field: str | Path | np.ndarray | float | int | None = None,
    streaming: str = "auto",
    ram_budget_gb: float = 1.5,
    device: str = "auto",
    save_report_json: bool = True,
    save_preview: bool = True,
) -> dict[str, Any]:
    """只读探测目录结构和执行计划，与真实执行共享输入布局、坐标和输出路径静态检查。"""
    plan = _build_directory_execution_plan(
        input_dir,
        output_tif,
        pattern=pattern,
        channel=channel,
        positions=positions,
        positions_source=positions_source,
        grid_shape=grid_shape,
        overlap=overlap,
        modality=modality,
        border_crop_px=border_crop_px,
        flat_field=flat_field,
        dark_field=dark_field,
        streaming=streaming,
        ram_budget_gb=ram_budget_gb,
        device=device,
        save_report_json=save_report_json,
        save_preview=save_preview,
    )
    return {
        k: plan[k]
        for k in (
            "input_dir",
            "num_tiles",
            "tile_shape",
            "dtype",
            "is_3d",
            "estimated_gb",
            "grid_shape",
            "grid_source",
            "overlap",
            "border_crop_px",
            "modality",
            "engine",
            "device",
            "output_tif",
            "context_file",
            "summary_text",
        )
    }


def stitch_directory(
    input_dir: str | Path,
    output_tif: str | Path | None = None,
    *,
    pattern: str = "auto",
    channel: str | None = None,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    positions_source: str | Path | None = None,
    grid_shape: tuple[int, int] | None = None,
    overlap: float | None = None,
    scan_order: str = "auto",
    modality: str = "auto",
    border_crop_px: int | None = None,
    vignetting_mode: str = "auto",
    photometry_mode: str = "auto",
    blend_mode: str = "auto",
    flat_field: str | Path | np.ndarray | float | int | None = None,
    dark_field: str | Path | np.ndarray | float | int | None = None,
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
    """自动识别元数据与数据规模，在内存和磁盘流式引擎间切换。

    positions_source 指定既有报告时校验文件清单和尺寸（若提供），并直接使用报告坐标跳过配准。
    """
    t_all0 = time.perf_counter()
    plan = _build_directory_execution_plan(
        input_dir,
        output_tif,
        pattern=pattern,
        channel=channel,
        positions=positions,
        positions_source=positions_source,
        grid_shape=grid_shape,
        overlap=overlap,
        modality=modality,
        border_crop_px=border_crop_px,
        flat_field=flat_field,
        dark_field=dark_field,
        z_step_um=z_step_um,
        streaming=streaming,
        ram_budget_gb=ram_budget_gb,
        device=device,
        save_report_json=save_report_json,
        save_preview=save_preview,
    )
    resolved_dev = plan["device"]
    tile_dir = plan["tile_dir"]
    tile_files = plan["tile_files"]
    ctx = plan["ctx"]
    out_path = plan["out_path"]
    preview_file = plan["preview_file"]
    report_file = plan["report_file"]
    resolved_positions = plan["resolved_positions"]
    if positions_source is not None:
        register = False
    resolved_grid = plan["resolved_grid"]
    grid_source = plan["grid_source"]
    resolved_crop = plan["resolved_crop"]
    resolved_overlap = plan["resolved_overlap"]
    overlap_source = plan["overlap_source"]
    resolved_z_step = plan["resolved_z_step"]
    effective_modality = plan["effective_modality"]
    stack_info = plan["stack_info"]
    use_streaming = plan["use_streaming"]
    ff_arr = plan["ff_arr"]
    df_arr = plan["df_arr"]

    out_path.parent.mkdir(parents=True, exist_ok=True)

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
            positions=resolved_positions,
            grid_shape=resolved_grid,
            overlap=resolved_overlap,
            scan_order=scan_order,
            modality=effective_modality,
            border_crop_px=resolved_crop,
            vignetting_mode=vignetting_mode,
            photometry_mode=photometry_mode,
            blend_mode=blend_mode,
            flat_field=ff_arr,
            dark_field=df_arr,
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
        orig_tile_dtype = np.asarray(tiles[0]).dtype
        resolved_max_shift = _resolve_in_ram_max_shift(max_shift_px, raw_hw, resolved_crop, resolved_overlap)

        t1 = time.perf_counter()
        res = stitch_tiles(
            tiles,
            positions=resolved_positions,
            grid_shape=resolved_grid,
            overlap=resolved_overlap,
            scan_order=scan_order,
            modality=effective_modality,
            border_crop_px=resolved_crop,
            vignetting_mode=vignetting_mode,
            photometry_mode=photometry_mode,
            blend_mode=blend_mode,
            flat_field=ff_arr,
            dark_field=df_arr,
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
        resolved_mod = str(res["diagnostics"].get("modality", ""))
        p50_val = float(np.median(stitched))
        apply_ri_u16 = bool(
            ri_to_uint16
            and not res["diagnostics"].get("modality_stats", {}).get("preserve_scale")
            and is_valid_refractive_index_scale(resolved_mod, orig_tile_dtype, p50_val)
        )
        if apply_ri_u16:
            stitched = np.clip(np.rint((stitched.astype(np.float32) - 1.0) * 65535.0), 0.0, 65535.0).astype(np.uint16)
            res["outputs"]["image"] = stitched
        elif ri_to_uint16 and orig_tile_dtype.kind == "f":
            # 未触发 RI 编码时（如显式荧光或非 [1, 2] 浮点），使用统一饱和转换而非裸 astype 回绕
            stitched = cast_to_target_dtype(stitched.astype(np.float32), orig_tile_dtype, output_dtype)
            res["outputs"]["image"] = stitched

        _atomic_write_in_ram_output(out_path, stitched, z_step_um=resolved_z_step)

        input_tile_shape = [int(d) for d in tiles[0].shape]
        input_dtype_str = str(orig_tile_dtype)
        out_shape = [int(d) for d in stitched.shape]
        out_dtype_str = str(stitched.dtype)
        preview_source = stitched[stitched.shape[0] // 2] if stitched.ndim == 3 else stitched
        engine_name = "in_ram"

    preview_path_str: str | None = None
    if save_preview and preview_source is not None:
        save_quick_preview_png(preview_source, preview_file, max_side=2048)
        preview_path_str = str(preview_file)

    diag = res["diagnostics"]
    qa = _build_quality_assessment(len(tile_files), res["scalars"], diag, register=register)
    if plan["position_warning"]:
        qa["warnings"].append(plan["position_warning"])
        qa["status"] = "WARN"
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
        "grid_source": grid_source,
        "resolved_scan_order": (diag.get("topology_check") or {}).get("resolved_scan_order"),
        "overlap": round(resolved_overlap, 6),
        "overlap_source": overlap_source,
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
        summary["report_json"] = str(report_file)
        report_path_str = str(report_file)
        tmp_rep = _make_sibling_temp_path(report_file)
        try:
            tmp_rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(str(tmp_rep), str(report_file))
        except Exception:
            tmp_rep.unlink(missing_ok=True)
            raise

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
