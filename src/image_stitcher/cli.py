"""ImageStitcher 命令行接口与文件夹级 TIFF 批处理运行器。

支持三种高频使用方式：
1. 环境与设备自检：`python inference.py --check`
2. 多视野 2D/3D 显微图像拼接：`python inference.py <输入目录> <输出TIFF> [--blend poisson ...]`
3. 已拼接单图暗角与十字接缝盲消除：`python inference.py --mode remove-seams <输入图像> <输出图像>`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

from .catalog import list_algorithm_entries, remove_mosaic_seams, stitch_tiles


def _natural_sort_key(path: Path) -> list[Any]:
    """按文件名中的数字自然排序，避免 `tile_10` 排在 `tile_2` 之前。"""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _json_safe(obj: Any) -> Any:
    """递归将 NumPy 标量与小数组转为可 JSON 序列化的 Python 原生类型，并剔除大尺寸二维场。"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        skip_keys = {"shading", "dark_offset", "additive_background", "canonical_shading"}
        return {str(k): _json_safe(v) for k, v in obj.items() if k not in skip_keys}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


def stitch_tiff_folder(
    input_dir: str | Path,
    output_tif: str | Path,
    *,
    pattern: str = "*.tif*",
    grid_shape: tuple[int, int] | None = None,
    overlap: float | None = None,
    scan_order: str = "auto",
    modality: str = "auto",
    border_crop_px: int | None = None,
    vignetting_mode: str = "auto",
    photometry_mode: str = "auto",
    blend_mode: str = "multiband",
    align_z: bool = True,
    max_shift_px: float = 32.0,
    crop_to_valid: bool = True,
    device: str = "cuda:0",
    save_report_json: bool = True,
) -> dict[str, Any]:
    """读取目录下全部 2D/3D TIFF 视野图块（可自动解析 `stitch_context.json`）并输出拼接结果。"""
    in_path = Path(input_dir)
    context_file = in_path / "stitch_context.json"
    if not context_file.is_file() and (in_path.parent / "stitch_context.json").is_file():
        context_file = in_path.parent / "stitch_context.json"

    ctx: dict[str, Any] = {}
    if context_file.is_file():
        ctx = json.loads(context_file.read_text(encoding="utf-8"))

    # 若用户传入的是包含子文件夹（如 3D PGT/）的数据集根目录，自动向下定位图块目录
    tile_files = sorted(in_path.glob(pattern), key=_natural_sort_key)
    if not tile_files and ctx.get("nameList"):
        sub = in_path / str(ctx["nameList"][0])
        if sub.is_dir():
            tile_files = sorted(sub.glob(pattern), key=_natural_sort_key)
    if len(tile_files) < 2:
        raise FileNotFoundError(
            f"在 {in_path} 下按模式 {pattern!r} 至少需要 2 个 TIFF 视野文件，实际找到 {len(tile_files)} 个"
        )

    # 未显式指定几何参数时，优先从设备导出的 stitch_context.json 读取默认网格与重叠率
    sp = ctx.get("stitchParams", {})
    if grid_shape is None and sp.get("posRows") and sp.get("posCols"):
        grid_shape = (int(sp["posRows"]), int(sp["posCols"]))
    if border_crop_px is None:
        border_crop_px = int(sp.get("tileCrop", 0))
    if overlap is None:
        if "useRepeatRate" in sp:
            # 仪器导出参数中 useRepeatRate=0.6 表示步进占视野 60%，即标称重叠率为 1 - 0.6 = 0.40
            overlap = float(1.0 - float(sp["useRepeatRate"]))
        else:
            overlap = 0.15

    t0 = time.perf_counter()
    tiles = [tifffile.imread(str(p)) for p in tile_files]
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    res = stitch_tiles(
        tiles,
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
        device=device,
    )
    t_stitch = time.perf_counter() - t1

    out_path = Path(output_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stitched = res["outputs"]["image"]
    tifffile.imwrite(
        str(out_path),
        stitched,
        imagej=(stitched.ndim == 3 and stitched.dtype in (np.uint8, np.uint16, np.float32)),
    )

    summary = {
        "input_files": [str(p) for p in tile_files],
        "output_tif": str(out_path),
        "output_shape": list(stitched.shape),
        "output_dtype": str(stitched.dtype),
        "load_seconds": round(t_load, 3),
        "stitch_seconds": round(t_stitch, 3),
        "scalars": _json_safe(res["scalars"]),
        "diagnostics": _json_safe(res["diagnostics"]),
    }
    if save_report_json:
        report_path = out_path.with_suffix(".stitch_report.json")
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return res | {"summary": summary}


def _read_single_image(path: Path) -> np.ndarray:
    """读取单张 TIFF 或常规 PNG/JPG 图像。"""
    if path.suffix.lower() in {".tif", ".tiff"}:
        return tifffile.imread(str(path))
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件：{path}")
    return img


def _write_single_image(path: Path, image: np.ndarray) -> None:
    """按目标后缀保存单张 TIFF 或常规 PNG/JPG 图像。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".tif", ".tiff"}:
        tifffile.imwrite(str(path), image)
        return
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"编码输出图像失败：{path}")
    buf.tofile(str(path))


def _print_environment_check() -> int:
    """打印 Python/PyTorch/CUDA 运行环境与已注册算法清单。"""
    import torch

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "不可用（将使用 CPU）"
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | PyTorch {torch.__version__}")
    print(f"CUDA: {'可用' if cuda_ok else '不可用'} ({gpu_name})")
    print("已注册算法模块：")
    for entry in list_algorithm_entries():
        print(f"  - {entry.algorithm_id}@{entry.version} [{entry.dimension}]: {entry.summary}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """ImageStitcher 统一命令行主入口。"""
    parser = argparse.ArgumentParser(
        description="ImageStitcher：2D/3D 全模态显微图像物理拼接与单图接缝消除工具"
    )
    parser.add_argument("--check", action="store_true", help="检查运行环境、GPU 状态与已注册算法后退出")
    parser.add_argument(
        "--mode",
        choices=["stitch", "remove-seams"],
        default="stitch",
        help="运行模式：stitch 为多视野拼接（默认），remove-seams 为单图暗角与接缝盲消除",
    )
    parser.add_argument("input_path", nargs="?", help="输入 TIFF 图块目录（stitch）或单张图像文件（remove-seams）")
    parser.add_argument("output_path", nargs="?", help="输出图像文件路径")
    parser.add_argument("--pattern", default="*.tif*", help="stitch 模式下图块文件名匹配通配符（默认 *.tif*）")
    parser.add_argument("--rows", type=int, default=0, help="扫描网格行数（0 表示自动推断或读取上下文）")
    parser.add_argument("--cols", type=int, default=0, help="扫描网格列数（0 表示自动推断或读取上下文）")
    parser.add_argument("--overlap", type=float, default=None, help="相邻视野标称重叠率（0~0.8）")
    parser.add_argument(
        "--scan-order",
        choices=["auto", "raster", "snake", "spiral", "spiral_ccw", "spiral_cw"],
        default="auto",
        help="扫描拓扑顺序（默认 auto 自动判别）",
    )
    parser.add_argument(
        "--modality",
        choices=["auto", "fluorescence", "quantitative_phase", "brightfield"],
        default="auto",
        help="成像模态（默认 auto 自动识别）",
    )
    parser.add_argument("--border-crop", type=int, default=None, help="拼接前单视野四边裁边像素数")
    parser.add_argument(
        "--vignetting",
        default="auto",
        choices=["auto", "circular", "ellipsoidal", "polynomial", "log_polar", "additive_polynomial", "none"],
        help="平场/背景碗面校正模型",
    )
    parser.add_argument(
        "--photometry",
        default="auto",
        choices=["auto", "multiplicative", "additive", "additive_per_slice", "none"],
        help="全局光度/基线均衡模型",
    )
    parser.add_argument(
        "--blend",
        default="multiband",
        choices=["feather", "overlap_cosine", "linear", "multiband", "poisson", "overwrite"],
        help="接缝融合模式（无标记 3D 定量相位推荐 poisson）",
    )
    parser.add_argument("--no-align-z", action="store_true", help="关闭三维轴向 Z 配准")
    parser.add_argument("--max-shift", type=float, default=32.0, help="最大平面搜索纠偏半径（像素）")
    parser.add_argument("--no-crop-valid", action="store_true", help="保留完整外接画布，不裁切未覆盖边角")
    parser.add_argument("--shading-strength", type=float, default=1.0, help="remove-seams 模式下的暗角逆补偿强度")
    parser.add_argument("--device", default="cuda:0", help="计算设备（cuda:0 或 cpu）")
    args = parser.parse_args(argv)

    if args.check:
        return _print_environment_check()
    if not args.input_path or not args.output_path:
        parser.error("除 --check 外，必须提供 input_path 与 output_path")

    if args.mode == "remove-seams":
        img = _read_single_image(Path(args.input_path))
        t0 = time.perf_counter()
        res = remove_mosaic_seams(img, shading_strength=args.shading_strength, device=args.device)
        elapsed = time.perf_counter() - t0
        out_path = Path(args.output_path)
        _write_single_image(out_path, res["outputs"]["image"])
        print(json.dumps(_json_safe(res["scalars"]), ensure_ascii=False, indent=2))
        print(f"已保存：{out_path} 尺寸={list(res['outputs']['image'].shape)} 耗时={elapsed:.2f}s")
        return 0

    grid_shape = (args.rows, args.cols) if (args.rows > 0 and args.cols > 0) else None
    out = stitch_tiff_folder(
        args.input_path,
        args.output_path,
        pattern=args.pattern,
        grid_shape=grid_shape,
        overlap=args.overlap,
        scan_order=args.scan_order,
        modality=args.modality,
        border_crop_px=args.border_crop,
        vignetting_mode=args.vignetting,
        photometry_mode=args.photometry,
        blend_mode=args.blend,
        align_z=not args.no_align_z,
        max_shift_px=args.max_shift,
        crop_to_valid=not args.no_crop_valid,
        device=args.device,
    )
    print(json.dumps(out["summary"]["scalars"], ensure_ascii=False, indent=2))
    print(
        f"已保存：{out['summary']['output_tif']} 尺寸={out['summary']['output_shape']} "
        f"耗时={out['summary']['stitch_seconds']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
