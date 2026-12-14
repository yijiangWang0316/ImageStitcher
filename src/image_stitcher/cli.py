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
    _build_directory_execution_plan,
    inspect_directory_plan,
    json_safe,
    list_channel_directories,
    list_incomplete_channel_directories,
    load_positions_from_report,
    resolve_device,
    stitch_directory,
    stitch_tiff_folder,
)
from .tile_stitching.streaming_pipeline import (
    _make_sibling_temp_path,
    check_output_conflicts_with_inputs,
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
    """按目标后缀原子写入单张 TIFF 或常规 PNG/JPG 图像（支持中文路径，先写临时文件再替换）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _make_sibling_temp_path(path)
    try:
        if path.suffix.lower() in {".tif", ".tiff"}:
            tifffile.imwrite(str(tmp_path), image)
        else:
            ok, buf = cv2.imencode(path.suffix or ".png", image)
            if not ok:
                raise RuntimeError(f"编码输出图像失败：{path}")
            buf.tofile(str(tmp_path))
        os.replace(str(tmp_path), str(path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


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
    geo_grp.add_argument(
        "--overlap",
        type=float,
        default=None,
        help="相邻视野标称重叠率（[0, 0.9)，常用 0~0.85，例如 0.20）",
    )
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


def _extract_tile_index_signature(tile_files: list[Path]) -> list[tuple[int, ...]] | None:
    """提取同通道内随视野变化的数字序号签名（自动过滤波长等恒定数字槽，用于校验跨通道视野一一对应）。"""
    raw_tuples = [tuple(int(tok) for tok in re.findall(r"\d+", p.stem)) for p in tile_files]
    if not raw_tuples or any(len(t) == 0 for t in raw_tuples):
        return None
    n_slots = len(raw_tuples[0])
    if any(len(t) != n_slots for t in raw_tuples):
        return raw_tuples
    if len(raw_tuples) >= 2 and n_slots > 1:
        varying = [k for k in range(n_slots) if len({t[k] for t in raw_tuples}) > 1]
        if varying:
            return [tuple(t[k] for k in varying) for t in raw_tuples]
    return raw_tuples


def _plan_multi_channel_jobs(
    in_dir: Path,
    raw_output: str | None,
    *,
    pattern: str,
    reference_channel: str | None,
    plan_kwargs: dict[str, object],
    external_positions: np.ndarray | None,
    positions_source: str | Path | None,
) -> tuple[Path, list[tuple[Path, Path, dict[str, object]]], str | None]:
    """全批次规划并预检 `--channel all`：校验所有通道参数、输出冲突、视野数量、有效尺寸及序号对应。"""
    out_root = Path(raw_output) if raw_output else (in_dir / "ImageStitcher_output")
    if out_root.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
        raise ValueError("--channel all 模式会输出多个通道文件，请将输出路径设为目录而非单个文件名")

    cal_exclude: list[Path] = []
    for k in ("flat_field", "dark_field"):
        v = plan_kwargs.get(k)
        if isinstance(v, (str, Path)):
            cal_exclude.append(Path(v))

    channel_dirs = list_channel_directories(
        in_dir, pattern=pattern, exclude_dirs=[out_root], exclude_files=cal_exclude
    )
    if not channel_dirs:
        raise FileNotFoundError(f"在 {in_dir} 下未发现包含图块的通道子目录")

    share_coords = bool(reference_channel) or (external_positions is not None) or (positions_source is not None)
    if share_coords:
        incomplete = list_incomplete_channel_directories(
            in_dir, pattern=pattern, exclude_dirs=[out_root], exclude_files=cal_exclude
        )
        if incomplete:
            desc = ", ".join(f"{d.name}({n} 张)" for d, n in incomplete)
            raise ValueError(
                f"多通道坐标复用模式下发现视野残缺的通道目录：{desc}（至少需要 2 张原片且与主通道数量一致）。"
            )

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

    planned_jobs: list[tuple[Path, Path, dict[str, object]]] = []
    seen_targets: dict[str, str] = {}
    all_protected: list[Path] = []
    all_outputs: list[Path] = []

    for idx_ch, ch_dir in enumerate(channel_dirs):
        ch_out = out_root / f"{_sanitize_channel_filename(ch_dir.name)}_stitched.tif"
        plan = _build_directory_execution_plan(
            in_dir,
            ch_out,
            pattern=pattern,
            channel=ch_dir.name,
            positions=external_positions,
            positions_source=positions_source,
            grid_shape=plan_kwargs["grid_shape"],  # type: ignore[arg-type]
            overlap=plan_kwargs["overlap"],  # type: ignore[arg-type]
            modality=plan_kwargs["modality"],  # type: ignore[arg-type]
            border_crop_px=plan_kwargs["border_crop_px"],  # type: ignore[arg-type]
            flat_field=plan_kwargs["flat_field"],  # type: ignore[arg-type]
            dark_field=plan_kwargs["dark_field"],  # type: ignore[arg-type]
            z_step_um=plan_kwargs["z_step_um"],  # type: ignore[arg-type]
            streaming=plan_kwargs["streaming"],  # type: ignore[arg-type]
            ram_budget_gb=plan_kwargs["ram_budget_gb"],  # type: ignore[arg-type]
            device=plan_kwargs["device"],  # type: ignore[arg-type]
            save_report_json=plan_kwargs["save_report_json"],  # type: ignore[arg-type]
            save_preview=plan_kwargs["save_preview"],  # type: ignore[arg-type]
        )
        for out_f in plan["planned_outputs"]:
            norm_key = os.path.normcase(str(Path(out_f).resolve()))
            if norm_key in seen_targets:
                raise ValueError(
                    f"通道 {seen_targets[norm_key]!r} 与 {ch_dir.name!r} 映射到同一输出文件 {Path(out_f).name}，"
                    "请先调整通道目录名或分别单独指定输出文件。"
                )
            seen_targets[norm_key] = ch_dir.name
        all_protected.extend(plan["protected_inputs"])
        all_outputs.extend(plan["planned_outputs"])
        planned_jobs.append((ch_dir, ch_out, plan))

        if share_coords and idx_ch > 0:
            ref_dir_0, _, ref_plan = planned_jobs[0]
            if int(plan["num_tiles"]) != int(ref_plan["num_tiles"]):
                raise ValueError(
                    f"多通道坐标复用要求各通道视野数一致：参考通道 {ref_dir_0.name!r} 有 "
                    f"{ref_plan['num_tiles']} 个视野，但通道 {ch_dir.name!r} 有 {plan['num_tiles']} 个视野。"
                )
            if tuple(plan["eff_hw"]) != tuple(ref_plan["eff_hw"]):
                raise ValueError(
                    f"多通道坐标复用要求各通道有效横向尺寸一致：参考通道 {ref_dir_0.name!r} 为 {ref_plan['eff_hw']}，"
                    f"但通道 {ch_dir.name!r} 为 {plan['eff_hw']}。"
                )
            ref_sig = _extract_tile_index_signature(ref_plan["tile_files"])  # type: ignore[arg-type]
            cur_sig = _extract_tile_index_signature(plan["tile_files"])  # type: ignore[arg-type]
            if ref_sig is not None and cur_sig is not None and cur_sig != ref_sig:
                raise ValueError(
                    f"多通道坐标复用检测到视野编号不对应：参考通道 {ref_dir_0.name!r} 序号为 {ref_sig[:5]}，"
                    f"而通道 {ch_dir.name!r} 序号为 {cur_sig[:5]}，直接复用会导致物理错位。"
                )

    check_output_conflicts_with_inputs(all_protected, all_outputs)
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
        if not in_file.is_file():
            raise FileNotFoundError(f"找不到输入图像文件：{in_file}")
        if raw_output:
            out_path = Path(raw_output)
        else:
            out_path = in_file.with_name(f"{in_file.stem}_healed{in_file.suffix or '.png'}")
        check_output_conflicts_with_inputs([in_file], [out_path])
        img = _read_single_image(in_file)
        if args.dry_run:
            shape_str = "×".join(str(x) for x in img.shape)
            print("=" * 64)
            print("ImageStitcher 单图去缝预检计划（--dry-run，未写入任何文件）")
            print("-" * 64)
            print(f"输入图像   : {in_file}（{shape_str} {img.dtype}）")
            print(f"计划输出   : {out_path}")
            print(f"计算设备   : {resolved_dev} | shading_strength={args.shading_strength:g}")
            print("=" * 64)
            return 0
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
    if (args.rows > 0) ^ (args.cols > 0):
        parser.error("--rows 与 --cols 必须同时指定为正整数（或同时省略以自动推断）")
    progress_cb = None if args.quiet else (lambda msg: print(f"[ImageStitcher] {msg}", flush=True))

    external_positions = load_positions_from_report(args.positions_from) if args.positions_from else None
    plan_kwargs: dict[str, object] = {
        "grid_shape": grid_shape,
        "overlap": args.overlap,
        "modality": args.modality,
        "border_crop_px": args.border_crop,
        "flat_field": args.flat_field,
        "dark_field": args.dark_field,
        "z_step_um": args.z_step_um,
        "streaming": args.streaming,
        "ram_budget_gb": args.ram_budget_gb,
        "device": resolved_dev,
        "save_report_json": not args.no_report,
        "save_preview": not args.no_preview,
    }

    if args.dry_run:
        in_dir = Path(args.input_path)
        if args.channel and args.channel.lower() == "all":
            _, planned_jobs, ref_channel_resolved = _plan_multi_channel_jobs(
                in_dir,
                raw_output,
                pattern=args.pattern,
                reference_channel=args.reference_channel,
                plan_kwargs=plan_kwargs,
                external_positions=external_positions,
                positions_source=args.positions_from,
            )
            ch_names = [d.name for d, _, _ in planned_jobs]
            ref_hint = f"（参考主通道：{ref_channel_resolved!r}）" if ref_channel_resolved else ""
            print(f"[ImageStitcher] 预检发现 {len(planned_jobs)} 个通道：{ch_names}{ref_hint}", flush=True)
            for _, _, plan in planned_jobs:
                print(plan["summary_text"], flush=True)
            return 0
        plan = inspect_directory_plan(
            in_dir,
            raw_output,
            pattern=args.pattern,
            channel=args.channel,
            positions=external_positions,
            positions_source=args.positions_from,
            grid_shape=grid_shape,
            overlap=args.overlap,
            modality=args.modality,
            border_crop_px=args.border_crop,
            flat_field=args.flat_field,
            dark_field=args.dark_field,
            streaming=args.streaming,
            ram_budget_gb=args.ram_budget_gb,
            device=resolved_dev,
            save_report_json=not args.no_report,
            save_preview=not args.no_preview,
        )
        print(plan["summary_text"], flush=True)
        return 0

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
        "positions_source": args.positions_from,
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

    # 多通道批处理：启动前已统一完成全通道预检与对应关系校验，绝不在半途写盘后才报错
    if args.channel and args.channel.lower() == "all":
        in_dir = Path(args.input_path)
        out_root, planned_jobs, ref_channel_resolved = _plan_multi_channel_jobs(
            in_dir,
            raw_output,
            pattern=args.pattern,
            reference_channel=args.reference_channel,
            plan_kwargs=plan_kwargs,
            external_positions=external_positions,
            positions_source=args.positions_from,
        )
        out_root.mkdir(parents=True, exist_ok=True)
        ch_names = [d.name for d, _, _ in planned_jobs]
        if ref_channel_resolved is not None:
            print(
                f"[ImageStitcher] 检测到 {len(planned_jobs)} 个通道：{ch_names}"
                f"（以 {ref_channel_resolved!r} 为坐标参考主通道）...",
                flush=True,
            )
        else:
            print(f"[ImageStitcher] 检测到 {len(planned_jobs)} 个通道：{ch_names}，开始逐一拼接...", flush=True)

        shared_positions: np.ndarray | None = external_positions
        for idx_job, (ch_dir, ch_out, _) in enumerate(planned_jobs):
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
