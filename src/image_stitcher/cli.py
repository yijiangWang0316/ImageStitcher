"""ImageStitcher 统一命令行入口。

面向显微科研用户与工程部署，提供开箱即用的三条高频路径：
1. 环境与设备自检：`python inference.py --check`
2. 多视野 2D/3D 目录级自动拼接（支持小图高速内存模式与超大 3D 磁盘流式 BigTIFF）：
   `python inference.py <输入目录> [输出路径或 -o 输出路径]`
3. 已拼接单图暗角与十字接缝盲消除：
   `python inference.py --mode remove-seams <输入图像> [输出图像]`
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .catalog import list_algorithm_entries, remove_mosaic_seams
from .dataset_io import (
    SUPPORTED_STREAMING_MODES,
    inspect_directory_plan,
    json_safe,
    list_channel_directories,
    load_positions_from_report,
    resolve_device,
    stitch_directory,
    stitch_tiff_folder,
)

__all__ = ["main", "stitch_directory", "stitch_tiff_folder"]


def _read_single_image(path: Path) -> np.ndarray:
    """读取单张 TIFF 或常规 PNG/JPG/BMP 图像（支持中文路径）。"""
    if path.suffix.lower() in {".tif", ".tiff"}:
        return tifffile.imread(str(path))
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件：{path}")
    return img


def _write_single_image(path: Path, image: np.ndarray) -> None:
    """按目标后缀保存单张 TIFF 或常规 PNG/JPG 图像（支持中文路径）。"""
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


def _sanitize_channel_filename(name: str) -> str:
    """将通道目录名规整为安全的输出文件名片段（保留前导下划线以区分 `_GFP` 与 `GFP`）。"""
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" .") or "channel"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image-stitcher",
        description=(
            "ImageStitcher：2D/3D 全模态显微图像物理拼接与单图接缝消除工具\n"
            "最简用法：python inference.py <图块目录>  （自动识别模态、顺序、融合方式与内存/磁盘流式引擎）"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--check", action="store_true", help="检查运行环境、GPU 状态与已注册算法后退出")
    parser.add_argument(
        "--mode",
        choices=["stitch", "remove-seams"],
        default="stitch",
        help="运行模式：stitch 为多视野拼接（默认），remove-seams 为单图暗角与接缝盲消除",
    )
    parser.add_argument("input_path", nargs="?", help="输入图块目录（stitch）或单张图像文件（remove-seams）")
    parser.add_argument(
        "output_path",
        nargs="?",
        help="可选：输出文件路径（stitch 模式省略时默认保存到 <输入目录>/ImageStitcher_output/）",
    )
    parser.add_argument("-o", "--output", dest="output_opt", default=None, help="显式指定输出文件或输出目录路径")

    io_grp = parser.add_argument_group("数据发现与输出选项")
    io_grp.add_argument(
        "--pattern",
        default="auto",
        help="图块文件名匹配模式；默认 auto 自动优先匹配 TIFF，无 TIFF 时自动匹配 PNG/JPG/BMP",
    )
    io_grp.add_argument(
        "--channel",
        default=None,
        help=(
            "当输入为多通道采集根目录时，指定要拼接的通道子目录名（如 '3D PGT' / '405nm'），\n"
            "或传 'all' 逐一拼接全部通道"
        ),
    )
    io_grp.add_argument(
        "--reference-channel",
        default=None,
        help=(
            "配合 `--channel all` 使用：指定结构最清晰的主通道（如 '405nm'）先做完整配准，\n"
            "并将其求解出的全局坐标直接复用给其余通道，确保多色荧光逐像素严格套合"
        ),
    )
    io_grp.add_argument(
        "--positions-from",
        default=None,
        help="从既有 `.stitch_report.json` 读取全局视野坐标并跳过重新配准，用于单通道补拼与跨通道对齐",
    )
    io_grp.add_argument("--flat-field", default=None, help="可选：实测空白平场参考图路径（TIFF/PNG）")
    io_grp.add_argument("--dark-field", default=None, help="可选：实测盖镜头暗场参考图路径（TIFF/PNG）")
    io_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="只探测目录、通道、元数据、展开体积与将选用的引擎，不执行计算且不写入任何文件",
    )
    io_grp.add_argument(
        "--output-dtype",
        choices=["uint8", "uint16", "float32"],
        default=None,
        help="强制指定输出位深（默认保持与输入原片一致）",
    )
    io_grp.add_argument(
        "--ri-uint16",
        action="store_true",
        help="将定量折射率 float32 按 (RI - 1.0) * 65535 线性编码导出为 uint16（兼容常见 ODT/PGT 查看软件）",
    )
    io_grp.add_argument("--z-step-um", type=float, default=None, help="3D 物理层间距（微米，写入 ImageJ 文件头）")
    io_grp.add_argument("--no-preview", action="store_true", help="不生成轻量级 _preview.png 快速预览图")
    io_grp.add_argument("--no-report", action="store_true", help="不生成 .stitch_report.json 详细诊断报告")

    geo_grp = parser.add_argument_group("几何与模态参数（未指定时自动推断或从 stitch_context.json 读取）")
    geo_grp.add_argument("--rows", type=int, default=0, help="扫描网格行数（0 表示自动推断）")
    geo_grp.add_argument("--cols", type=int, default=0, help="扫描网格列数（0 表示自动推断）")
    geo_grp.add_argument("--overlap", type=float, default=None, help="相邻视野标称重叠率（0~0.85，例如 0.20）")
    geo_grp.add_argument(
        "--scan-order",
        choices=["auto", "raster", "snake", "spiral", "spiral_ccw", "spiral_cw"],
        default="auto",
        help="扫描拓扑顺序（默认 auto 自动判别光栅/蛇形/逆顺螺旋）",
    )
    geo_grp.add_argument(
        "--modality",
        choices=["auto", "fluorescence", "quantitative_phase", "brightfield"],
        default="auto",
        help="成像模态（默认 auto 自动识别荧光 / 无标记定量相位 / 透射明场）",
    )
    geo_grp.add_argument("--border-crop", type=int, default=None, help="拼接前单视野四边裁边像素数")
    geo_grp.add_argument(
        "--vignetting",
        default="auto",
        choices=["auto", "circular", "ellipsoidal", "polynomial", "log_polar", "additive_polynomial", "none"],
        help="平场/背景碗面校正模型（默认 auto）",
    )
    geo_grp.add_argument(
        "--photometry",
        default="auto",
        choices=["auto", "multiplicative", "additive", "additive_per_slice", "none"],
        help="全局光度/基线均衡模型（默认 auto）",
    )
    geo_grp.add_argument(
        "--blend",
        default="auto",
        choices=["auto", "feather", "overlap_cosine", "linear", "multiband", "poisson", "overwrite"],
        help="接缝融合模式（默认 auto：无标记 3D 与大宽场自动用 poisson，共聚焦用 feather，明场用 overlap_cosine）",
    )
    geo_grp.add_argument("--no-align-z", action="store_true", help="关闭三维轴向 Z 配准")
    geo_grp.add_argument(
        "--max-shift",
        type=float,
        default=None,
        help="最大平面搜索纠偏半径（像素；默认按重叠带宽度在 24~64 px 间自动缩放）",
    )
    geo_grp.add_argument("--max-shift-z", type=int, default=6, help="三维轴向最大搜索层数（默认 6）")
    geo_grp.add_argument("--no-crop-valid", action="store_true", help="保留完整外接画布，不裁切未覆盖边角")

    perf_grp = parser.add_argument_group("硬件与大体积内存控制")
    perf_grp.add_argument(
        "--device",
        default="auto",
        help="计算设备：auto（有显卡优先 cuda:0，否则 cpu）/ cuda:0 / cpu",
    )
    perf_grp.add_argument(
        "--streaming",
        choices=list(SUPPORTED_STREAMING_MODES),
        default="auto",
        help="大体积 3D 磁盘流式引擎开关：auto（超过内存预算自动开启）/ always / never",
    )
    perf_grp.add_argument(
        "--ram-budget-gb",
        type=float,
        default=1.5,
        help="auto 模式下切换至低内存磁盘流式 3D 的未压缩体积阈值（GB，默认 1.5）",
    )
    perf_grp.add_argument("--max-reg-slices", type=int, default=11, help="流式 3D 自动对焦配准块的最大层数（默认 11）")
    perf_grp.add_argument("--shading-strength", type=float, default=1.0, help="remove-seams 模式下的暗角逆补偿强度")
    perf_grp.add_argument("--quiet", action="store_true", help="减少过程进度打印，仅输出最终汇总")
    return parser


def _plan_multi_channel_jobs(
    in_dir: Path,
    raw_output: str | None,
    *,
    pattern: str,
    reference_channel: str | None,
) -> tuple[Path, list[tuple[Path, Path]], str | None]:
    """规划并校验 `--channel all` 的多通道执行顺序与输出路径，杜绝重名覆盖。"""
    out_root = Path(raw_output) if raw_output else (in_dir / "ImageStitcher_output")
    if out_root.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
        raise ValueError("--channel all 模式会输出多个通道文件，请将输出路径设为目录而非单个文件名")
    channel_dirs = list_channel_directories(in_dir, pattern=pattern, exclude_dirs=[out_root])
    if not channel_dirs:
        raise FileNotFoundError(f"在 {in_dir} 下未发现包含图块的通道子目录")

    ref_channel_resolved: str | None = None
    if reference_channel:
        ref_target = reference_channel.strip().lower()
        matched = [d for d in channel_dirs if d.name.lower() == ref_target]
        if not matched:
            avail = [d.name for d in channel_dirs]
            raise ValueError(f"未找到参考通道 {reference_channel!r}，可用通道：{avail}")
        ref_dir = matched[0]
        ref_channel_resolved = ref_dir.name
        channel_dirs = [ref_dir] + [d for d in channel_dirs if d != ref_dir]

    planned_jobs: list[tuple[Path, Path]] = []
    seen_targets: dict[str, str] = {}
    for ch_dir in channel_dirs:
        ch_out = out_root / f"{_sanitize_channel_filename(ch_dir.name)}_stitched.tif"
        norm_key = os.path.normcase(str(ch_out.resolve()))
        if norm_key in seen_targets:
            raise ValueError(
                f"通道 {seen_targets[norm_key]!r} 与 {ch_dir.name!r} 映射到同一输出文件 {ch_out.name}，"
                "请先调整通道目录名或分别单独指定输出文件。"
            )
        seen_targets[norm_key] = ch_dir.name
        planned_jobs.append((ch_dir, ch_out))
    return out_root, planned_jobs, ref_channel_resolved


def main(argv: list[str] | None = None) -> int:
    """ImageStitcher 统一命令行主入口。"""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.check:
        return _print_environment_check()
    if not args.input_path:
        parser.error("除 --check 外，必须提供 input_path（图块目录或单张图像路径）")
    if args.output_path and args.output_opt:
        parser.error("不能同时通过位置参数和 -o/--output 指定两个输出路径")

    raw_output = args.output_opt or args.output_path
    resolved_dev = resolve_device(args.device)

    if args.mode == "remove-seams":
        in_file = Path(args.input_path)
        if raw_output:
            out_path = Path(raw_output)
        else:
            out_path = in_file.with_name(f"{in_file.stem}_healed{in_file.suffix or '.png'}")
        img = _read_single_image(in_file)
        t0 = time.perf_counter()
        res = remove_mosaic_seams(img, shading_strength=args.shading_strength, device=resolved_dev)
        elapsed = time.perf_counter() - t0
        _write_single_image(out_path, res["outputs"]["image"])
        scalars = json_safe(res["scalars"])
        print("=" * 64)
        print("ImageStitcher 单图暗角与十字接缝盲消除完成")
        print("-" * 64)
        print(f"输入图像   : {in_file}")
        print(f"输出图像   : {out_path}（尺寸 {'×'.join(str(x) for x in res['outputs']['image'].shape)}）")
        print(f"计算设备   : {resolved_dev} | 耗时 {elapsed:.2f} s")
        if "seam_energy_reduction_pct" in scalars:
            print(f"接缝抑制   : 跨缝跳变能量下降 {float(scalars['seam_energy_reduction_pct']):.1f}%")
        print("=" * 64)
        return 0

    if args.reference_channel and (not args.channel or args.channel.lower() != "all"):
        parser.error("--reference-channel 需与 `--channel all` 搭配使用；单通道复用坐标请使用 --positions-from")
    if args.reference_channel and args.positions_from:
        parser.error("不能同时指定 --reference-channel 和 --positions-from")

    grid_shape = (args.rows, args.cols) if (args.rows > 0 and args.cols > 0) else None
    progress_cb = None if args.quiet else (lambda msg: print(f"[ImageStitcher] {msg}", flush=True))

    if args.dry_run:
        in_dir = Path(args.input_path)
        if args.channel and args.channel.lower() == "all":
            _, planned_jobs, ref_channel_resolved = _plan_multi_channel_jobs(
                in_dir,
                raw_output,
                pattern=args.pattern,
                reference_channel=args.reference_channel,
            )
            ch_names = [d.name for d, _ in planned_jobs]
            ref_hint = f"（参考主通道：{ref_channel_resolved!r}）" if ref_channel_resolved else ""
            print(f"[ImageStitcher] 预检发现 {len(planned_jobs)} 个通道：{ch_names}{ref_hint}", flush=True)
            for ch_dir, ch_out in planned_jobs:
                plan = inspect_directory_plan(
                    in_dir,
                    ch_out,
                    pattern=args.pattern,
                    channel=ch_dir.name,
                    grid_shape=grid_shape,
                    overlap=args.overlap,
                    modality=args.modality,
                    border_crop_px=args.border_crop,
                    streaming=args.streaming,
                    ram_budget_gb=args.ram_budget_gb,
                    device=resolved_dev,
                )
                print(plan["summary_text"], flush=True)
            return 0
        plan = inspect_directory_plan(
            in_dir,
            raw_output,
            pattern=args.pattern,
            channel=args.channel,
            grid_shape=grid_shape,
            overlap=args.overlap,
            modality=args.modality,
            border_crop_px=args.border_crop,
            streaming=args.streaming,
            ram_budget_gb=args.ram_budget_gb,
            device=resolved_dev,
        )
        print(plan["summary_text"], flush=True)
        return 0

    external_positions = load_positions_from_report(args.positions_from) if args.positions_from else None

    common_kwargs = {
        "pattern": args.pattern,
        "grid_shape": grid_shape,
        "overlap": args.overlap,
        "scan_order": args.scan_order,
        "modality": args.modality,
        "border_crop_px": args.border_crop,
        "vignetting_mode": args.vignetting,
        "photometry_mode": args.photometry,
        "blend_mode": args.blend,
        "flat_field": args.flat_field,
        "dark_field": args.dark_field,
        "align_z": not args.no_align_z,
        "max_shift_px": args.max_shift,
        "max_shift_z": args.max_shift_z,
        "crop_to_valid": not args.no_crop_valid,
        "output_dtype": args.output_dtype,
        "ri_to_uint16": args.ri_uint16,
        "z_step_um": args.z_step_um,
        "streaming": args.streaming,
        "ram_budget_gb": args.ram_budget_gb,
        "max_reg_slices": args.max_reg_slices,
        "device": resolved_dev,
        "save_report_json": not args.no_report,
        "save_preview": not args.no_preview,
        "progress_callback": progress_cb,
    }

    # 多通道批处理：--channel all 自动遍历根目录下全部可拼接通道子目录
    if args.channel and args.channel.lower() == "all":
        in_dir = Path(args.input_path)
        out_root, planned_jobs, ref_channel_resolved = _plan_multi_channel_jobs(
            in_dir,
            raw_output,
            pattern=args.pattern,
            reference_channel=args.reference_channel,
        )
        out_root.mkdir(parents=True, exist_ok=True)
        ch_names = [d.name for d, _ in planned_jobs]
        if ref_channel_resolved is not None:
            print(
                f"[ImageStitcher] 检测到 {len(planned_jobs)} 个通道：{ch_names}"
                f"（以 {ref_channel_resolved!r} 为坐标参考主通道）...",
                flush=True,
            )
        else:
            print(f"[ImageStitcher] 检测到 {len(planned_jobs)} 个通道：{ch_names}，开始逐一拼接...", flush=True)

        shared_positions: np.ndarray | None = external_positions
        for idx_job, (ch_dir, ch_out) in enumerate(planned_jobs):
            job_kwargs = dict(common_kwargs)
            if ref_channel_resolved is not None and idx_job > 0 and shared_positions is not None:
                job_kwargs["positions"] = shared_positions
                job_kwargs["register"] = False
            elif external_positions is not None:
                job_kwargs["positions"] = external_positions
                job_kwargs["register"] = False
            res = stitch_directory(in_dir, ch_out, channel=ch_dir.name, **job_kwargs)
            print(res["summary_text"], flush=True)
            if ref_channel_resolved is not None and idx_job == 0:
                shared_positions = np.asarray(res["diagnostics"]["positions"], dtype=np.float64)
        return 0

    if external_positions is not None:
        common_kwargs["positions"] = external_positions
        common_kwargs["register"] = False
    res = stitch_directory(args.input_path, raw_output, channel=args.channel, **common_kwargs)
    print(res["summary_text"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
