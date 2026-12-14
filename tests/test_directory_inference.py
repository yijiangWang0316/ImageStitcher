"""目录级统一推理、仪器元数据解析、自动融合策略、低内存 3D 磁盘流式引擎与 CLI 端到端测试。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
from scipy.ndimage import map_coordinates

from image_stitcher import (
    list_channel_directories,
    load_stitch_context,
    stitch_directory,
)
from image_stitcher.cli import main as cli_main
from image_stitcher.dataset_io import discover_tile_files
from image_stitcher.tile_stitching import (
    MODALITY_BRIGHTFIELD,
    MODALITY_FLUORESCENCE,
    MODALITY_QUANTITATIVE_PHASE,
    build_nominal_grid_positions,
    resolve_blend_mode,
    select_focus_z_slab,
)


def _make_2d_brightfield_tiles(
    out_dir: Path,
    *,
    as_png_rgb: bool = False,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """生成带亮背景、暗吸收细胞与真实亚像素位移的 2×2 2D 明场测试视野目录。"""
    rng = np.random.default_rng(seed)
    h_full, w_full = 176, 176
    yy, xx = np.mgrid[0:h_full, 0:w_full].astype(np.float32)
    canvas = np.full((h_full, w_full), 215.0, dtype=np.float32)
    for _ in range(55):
        cy, cx = rng.uniform(14, h_full - 14), rng.uniform(14, w_full - 14)
        s = rng.uniform(2.0, 4.5)
        canvas -= rng.uniform(45.0, 125.0) * np.exp(-0.5 * (((yy - cy) / s) ** 2 + ((xx - cx) / s) ** 2))
    canvas = np.clip(canvas, 25.0, 240.0)

    ht, wt = 96, 96
    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="raster") + 6.0
    jitter = np.array([[0.0, 0.0], [1.4, -1.8], [-1.6, 1.2], [0.8, 1.5]], dtype=np.float64)
    true_pos = nom + jitter
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    vig = np.clip(1.0 - 0.18 * (((ty - ht / 2) / ht) ** 2 + ((tx - wt / 2) / wt) ** 2), 0.7, 1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, (py, px) in enumerate(true_pos):
        patch = map_coordinates(canvas, [ty + py, tx + px], order=3, mode="nearest") * vig
        patch_u8 = np.clip(np.rint(patch + rng.normal(0.0, 0.6, size=(ht, wt))), 0, 255).astype(np.uint8)
        if as_png_rgb:
            rgb = np.stack([patch_u8, patch_u8, patch_u8], axis=-1)
            ok, buf = cv2.imencode(".png", rgb)
            assert ok
            buf.tofile(str(out_dir / f"bf_fov_{k}.png"))
        else:
            tifffile.imwrite(str(out_dir / f"bf_fov_{k}.tif"), patch_u8)
    return nom, true_pos


def _make_3d_pgt_ri_tiles(
    out_dir: Path,
    *,
    z_dim: int = 14,
    focus_center_z: float = 4.0,
    seed: int = 202,
) -> tuple[np.ndarray, np.ndarray]:
    """生成带偏心焦面、真实 3D XY+Z 位移与加性光学碗面的 2×2 无标记 3D RI 测试体。"""
    rng = np.random.default_rng(seed)
    h_full, w_full = 172, 172
    zz, yy, xx = np.mgrid[0:z_dim, 0:h_full, 0:w_full].astype(np.float32)
    vol = np.full((z_dim, h_full, w_full), 1.3330, dtype=np.float32)
    for _ in range(70):
        cz = rng.uniform(max(1.0, focus_center_z - 2.0), min(z_dim - 2.0, focus_center_z + 2.0))
        cy = rng.uniform(14.0, h_full - 14.0)
        cx = rng.uniform(14.0, w_full - 14.0)
        sz = rng.uniform(1.1, 1.8)
        sxy = rng.uniform(2.0, 4.2)
        amp = rng.uniform(0.012, 0.035)
        vol += amp * np.exp(
            -0.5 * (((zz - cz) / sz) ** 2 + ((yy - cy) / sxy) ** 2 + ((xx - cx) / sxy) ** 2)
        )

    ht, wt = 96, 96
    nom_xy = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="raster") + 6.0
    true_z = np.array([0.0, 0.85, -0.65, 0.25], dtype=np.float64)
    jitter_xy = np.array([[0.0, 0.0], [1.6, -1.2], [-1.3, 1.4], [0.9, 1.1]], dtype=np.float64)
    true_pos = np.column_stack([true_z, nom_xy + jitter_xy])

    tz, ty, tx = np.mgrid[0:z_dim, 0:ht, 0:wt].astype(np.float32)
    u = (ty[0] - (ht - 1) * 0.5) / (ht * 0.5)
    v = (tx[0] - (wt - 1) * 0.5) / (wt * 0.5)
    bowl = (0.0028 * (u**2 + v**2)).astype(np.float32)
    offsets = np.array([0.0, 0.0012, -0.0009, 0.0005], dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        pz, py, px = true_pos[k]
        sample = map_coordinates(vol, [tz + pz, ty + py, tx + px], order=1, mode="nearest")
        tile = (
            sample + bowl[None, :, :] + offsets[k] + rng.normal(0.0, 0.00025, size=(z_dim, ht, wt))
        ).astype(np.float32)
        tifffile.imwrite(str(out_dir / f"3D PGT-{k}-RI.tif"), tile)
    return nom_xy, true_pos


def _make_3d_sparse_confocal_tiles(out_dir: Path, *, z_dim: int = 10, seed: int = 303) -> None:
    """生成首尾两层纯暗、中间层稀疏荧光亮点的 2×2 3D 共聚焦视野目录。"""
    rng = np.random.default_rng(seed)
    h_full, w_full = 168, 168
    zz, yy, xx = np.mgrid[0:z_dim, 0:h_full, 0:w_full].astype(np.float32)
    vol = np.zeros((z_dim, h_full, w_full), dtype=np.float32)
    for _ in range(45):
        cz = rng.uniform(3.2, 6.2)
        cy = rng.uniform(16.0, h_full - 16.0)
        cx = rng.uniform(16.0, w_full - 16.0)
        vol += rng.uniform(400.0, 1400.0) * np.exp(
            -0.5 * (((zz - cz) / 0.85) ** 2 + ((yy - cy) / 2.1) ** 2 + ((xx - cx) / 2.1) ** 2)
        )
    # 强制首尾两层彻底置零，模拟共聚焦脱焦暗层
    vol[:2] = 0.0
    vol[-2:] = 0.0

    ht, wt = 96, 96
    nom_xy = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="raster") + 4.0
    tz, ty, tx = np.mgrid[0:z_dim, 0:ht, 0:wt].astype(np.float32)
    gains = [1.0, 1.15, 0.92, 1.08]
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, (py, px) in enumerate(nom_xy):
        sample = map_coordinates(vol, [tz, ty + py, tx + px], order=1, mode="nearest")
        noisy = np.clip(sample * gains[k] + rng.normal(0.0, 1.0, size=(z_dim, ht, wt)), 0.0, 65535.0)
        tifffile.imwrite(str(out_dir / f"488nm-3D-{k}.tif"), np.rint(noisy).astype(np.uint16))


def test_resolve_blend_mode_policy_matrix() -> None:
    """验证 blend_mode='auto' 在各类模态与网格规模下的确定性策略映射。"""
    assert resolve_blend_mode("auto", MODALITY_QUANTITATIVE_PHASE, n_tiles=4) == "poisson"
    assert resolve_blend_mode("auto", MODALITY_BRIGHTFIELD, n_tiles=4) == "overlap_cosine"
    assert resolve_blend_mode("auto", MODALITY_FLUORESCENCE, n_tiles=4, is_sparse_bg=False) == "feather"
    assert resolve_blend_mode("auto", MODALITY_FLUORESCENCE, n_tiles=48, is_sparse_bg=True) == "feather"
    assert resolve_blend_mode("auto", MODALITY_FLUORESCENCE, n_tiles=48, is_sparse_bg=False) == "poisson"
    assert resolve_blend_mode("multiband", MODALITY_QUANTITATIVE_PHASE, n_tiles=4) == "multiband"


def test_context_parsing_natural_sorting_and_output_filtering(tmp_path: Path) -> None:
    """验证 stitch_context.json 解析、自然数字排序以及历史拼接产物自动剔除。"""
    ch_dir = tmp_path / "3D PGT"
    ch_dir.mkdir()
    ctx_payload = {
        "nameList": ["3D PGT", "488nm"],
        "samplingPlan": {
            "cropRate": 0.07,
            "repeatRate": 0.75,
            "requestedCols": 4,
            "requestedRows": 3,
            "isSpiral": False,
            "zStackStepUm": 5.0,
        },
        "stitchParams": {
            "posCols": 4,
            "posRows": 3,
            "tileCrop": 134,
            "tileSize": 1920,
            "useRepeatRate": 0.75,
            "isSpiral": False,
        },
    }
    (tmp_path / "stitch_context.json").write_text(json.dumps(ctx_payload), encoding="utf-8")

    # 故意乱序创建 12 个视野文件 + 2 个历史输出产物
    dummy = np.zeros((32, 32), dtype=np.uint8)
    for idx in [11, 2, 0, 10, 1, 9, 3, 8, 4, 7, 5, 6]:
        tifffile.imwrite(str(ch_dir / f"3D PGT-{idx}-RI.tif"), dummy)
    tifffile.imwrite(str(ch_dir / "3D PGT_stitched.tif"), dummy)
    tifffile.imwrite(str(ch_dir / "ImageStitcher_old.tif"), dummy)

    resolved_dir, files, ctx = discover_tile_files(ch_dir)
    assert resolved_dir == ch_dir
    assert [p.name for p in files] == [f"3D PGT-{i}-RI.tif" for i in range(12)]
    assert ctx.grid_shape == (3, 4)
    assert ctx.overlap == pytest.approx(0.25)
    assert ctx.border_crop_px == 134
    assert ctx.is_spiral is False
    assert ctx.z_step_um == pytest.approx(5.0)
    assert ctx.channels == ("3D PGT",)

    # 直接读取父目录的上下文同样生效
    ctx_parent = load_stitch_context(tmp_path)
    assert ctx_parent.grid_shape == (3, 4)


def test_2d_brightfield_png_rgb_directory_zero_flag_inference(tmp_path: Path) -> None:
    """验证 2D RGB PNG 明场目录无需任何元数据与参数即可自动识别模态并准确拼接。"""
    bf_dir = tmp_path / "brightfield_2d"
    _, true_pos = _make_2d_brightfield_tiles(bf_dir, as_png_rgb=True)

    res = stitch_directory(bf_dir, overlap=0.25, device="cpu")
    summary = res["summary"]
    assert summary["engine"] == "in_ram"
    assert summary["modality"] == MODALITY_BRIGHTFIELD
    assert summary["blend_mode"] == "overlap_cosine"
    assert summary["quality_assessment"]["status"] == "OK"
    assert Path(summary["output_tif"]).is_file()
    assert Path(summary["preview_png"]).is_file()
    assert Path(summary["report_json"]).is_file()

    est_pos = res["diagnostics"]["positions"]
    err = np.linalg.norm((est_pos - est_pos[0]) - (true_pos - true_pos[0]), axis=1)
    assert float(np.max(err)) < 0.45, f"2D 明场配准最大误差超限: {np.max(err):.3f} px"


def test_3d_pgt_adaptive_focus_slab_and_streaming_vs_in_ram_parity(tmp_path: Path) -> None:
    """验证偏心在焦层自适应检测、3D 磁盘流式与内存模式精度一致以及 --ri-uint16 线性编码。"""
    pgt_dir = tmp_path / "pgt_3d"
    _, true_pos = _make_3d_pgt_ri_tiles(pgt_dir, z_dim=14, focus_center_z=4.0)
    tile_files = sorted(pgt_dir.glob("*.tif"), key=lambda p: int(p.stem.split("-")[1]))

    # 1. 验证自适应焦带检测能够捕捉 z=4 附近的偏心在焦区，而不是写死中间层
    z_start, z_end = select_focus_z_slab(tile_files, z_dim=14, max_reg_slices=7)
    assert z_end - z_start == 7
    assert z_start <= 4 < z_end, f"自适应在焦块 [{z_start}, {z_end}) 未覆盖偏心焦面 z=4"

    # 2. 分别跑内存模式与低内存磁盘流式模式，校验 3D 位姿精度与输出一致性
    out_ram = tmp_path / "out_ram.tif"
    out_stream = tmp_path / "out_stream.tif"
    res_ram = stitch_directory(
        pgt_dir,
        out_ram,
        overlap=0.25,
        streaming="never",
        device="cpu",
        save_preview=True,
    )
    res_stream = stitch_directory(
        pgt_dir,
        out_stream,
        overlap=0.25,
        streaming="always",
        max_reg_slices=7,
        z_step_um=2.5,
        device="cpu",
        save_preview=True,
    )

    assert res_ram["summary"]["engine"] == "in_ram"
    assert res_stream["summary"]["engine"] == "streaming_3d"
    assert res_ram["summary"]["modality"] == MODALITY_QUANTITATIVE_PHASE
    assert res_stream["summary"]["modality"] == MODALITY_QUANTITATIVE_PHASE
    assert res_ram["summary"]["blend_mode"] == "poisson"
    assert res_stream["summary"]["blend_mode"] == "poisson"
    assert res_stream["outputs"]["image"] is None

    pos_ram = res_ram["diagnostics"]["positions"]
    pos_stream = res_stream["diagnostics"]["positions"]
    rel_true = true_pos - true_pos[0]
    xy_err_stream = np.linalg.norm((pos_stream - pos_stream[0])[:, 1:3] - rel_true[:, 1:3], axis=1)
    z_err_stream = np.abs((pos_stream - pos_stream[0])[:, 0] - rel_true[:, 0])
    assert float(np.max(xy_err_stream)) < 0.40, f"流式 3D XY 误差超限: {np.max(xy_err_stream):.3f} px"
    assert float(np.max(z_err_stream)) < 0.30, f"流式 3D Z 误差超限: {np.max(z_err_stream):.3f} sl"

    xy_diff = np.linalg.norm((pos_stream - pos_stream[0])[:, 1:3] - (pos_ram - pos_ram[0])[:, 1:3], axis=1)
    assert float(np.max(xy_diff)) < 0.35

    vol_stream = tifffile.imread(str(out_stream))
    assert vol_stream.ndim == 3 and vol_stream.shape[0] == 14
    assert vol_stream.dtype == np.float32
    assert 1.32 < float(np.median(vol_stream)) < 1.35
    assert Path(res_stream["summary"]["preview_png"]).is_file()

    # 3. 验证 ri_to_uint16 精确按 (RI - 1.0) * 65535 线性编码
    out_u16 = tmp_path / "out_stream_u16.tif"
    stitch_directory(
        pgt_dir,
        out_u16,
        overlap=0.25,
        streaming="always",
        ri_to_uint16=True,
        device="cpu",
        save_preview=False,
    )
    vol_u16 = tifffile.imread(str(out_u16))
    assert vol_u16.dtype == np.uint16
    expected_bg = int(round((1.3330 - 1.0) * 65535.0))
    assert abs(float(np.median(vol_u16)) - expected_bg) < 250.0


def test_3d_sparse_confocal_streaming_with_empty_outer_slices(tmp_path: Path) -> None:
    """验证稀疏暗底 3D 共聚焦在首尾纯黑脱焦层下走流式引擎不发散且保持 feather 融合。"""
    conf_dir = tmp_path / "confocal_3d"
    _make_3d_sparse_confocal_tiles(conf_dir, z_dim=10)
    out_tif = tmp_path / "confocal_out.tif"

    res = stitch_directory(
        conf_dir,
        out_tif,
        overlap=0.25,
        streaming="always",
        device="cpu",
    )
    assert res["summary"]["modality"] == MODALITY_FLUORESCENCE
    assert res["summary"]["blend_mode"] == "feather"
    vol = tifffile.imread(str(out_tif))
    assert vol.shape[0] == 10 and vol.dtype == np.uint16
    assert float(np.max(vol[0])) < 20.0
    assert float(np.max(vol[4])) > 300.0


def test_multichannel_cli_all_and_ri_uint16_guard(tmp_path: Path) -> None:
    """验证多通道采集根目录的 CLI `--channel all --ri-uint16` 不会误伤荧光通道。"""
    _make_3d_pgt_ri_tiles(tmp_path / "3D PGT", z_dim=6, focus_center_z=3.0)
    _make_3d_sparse_confocal_tiles(tmp_path / "488nm", z_dim=6)
    ctx_payload = {
        "nameList": ["3D PGT", "488nm"],
        "stitchParams": {"posRows": 2, "posCols": 2, "useRepeatRate": 0.75, "tileCrop": 0},
        "samplingPlan": {"zStackStepUm": 5.0},
    }
    (tmp_path / "stitch_context.json").write_text(json.dumps(ctx_payload), encoding="utf-8")

    # 1. 不指定 channel 时应给出清晰中文通道列表提示
    assert [d.name for d in list_channel_directories(tmp_path)] == ["3D PGT", "488nm"]
    with pytest.raises(ValueError, match="3D PGT"):
        stitch_directory(tmp_path, device="cpu")

    # 2. 通过 CLI --channel all --ri-uint16 一次跑完双模态
    out_dir = tmp_path / "batch_out"
    rc = cli_main(
        [
            str(tmp_path),
            "-o",
            str(out_dir),
            "--channel",
            "all",
            "--ri-uint16",
            "--device",
            "cpu",
            "--quiet",
        ]
    )
    assert rc == 0
    pgt_out = out_dir / "3D PGT_stitched.tif"
    fl_out = out_dir / "488nm_stitched.tif"
    assert pgt_out.is_file() and fl_out.is_file()

    pgt_vol = tifffile.imread(str(pgt_out))
    fl_vol = tifffile.imread(str(fl_out))
    assert pgt_vol.dtype == np.uint16
    assert fl_vol.dtype == np.uint16
    # 3D PGT 按 RI 线性编码应落在 ~21823 附近；488nm 荧光应保持正常暗底低计数，绝不会被裁到 65535
    assert 20000.0 < float(np.median(pgt_vol)) < 24000.0
    assert float(np.median(fl_vol)) < 50.0
    assert 200.0 < float(np.max(fl_vol)) < 10000.0


def test_p0_output_cannot_overwrite_raw_input_tile(tmp_path: Path) -> None:
    """[P0 回归] 输出路径指向任意原始视野图块时必须立即拒绝，绝不剔除并覆盖原片。"""
    in_dir = tmp_path / "raw_tiles"
    in_dir.mkdir()
    rng = np.random.default_rng(7)
    for k in range(3):
        arr = rng.integers(50, 200, size=(64, 64), dtype=np.uint8)
        tifffile.imwrite(str(in_dir / f"tile_{k}.tif"), arr)

    target = in_dir / "tile_0.tif"
    before_bytes = target.read_bytes()
    with pytest.raises(ValueError, match="覆盖原片"):
        stitch_directory(in_dir, target, device="cpu")
    assert target.read_bytes() == before_bytes


def test_planar_rgb_syx_tiff_and_multichannel_cyx_rejection(tmp_path: Path) -> None:
    """验证平面分储 RGB TIFF (`SYX`) 被识别为 2D 彩色并转灰度拼接，非 RGB 多通道 `CYX` 被明确拦截。"""
    rgb_dir = tmp_path / "planar_rgb"
    rgb_dir.mkdir()
    _, _ = _make_2d_brightfield_tiles(tmp_path / "src_bf", as_png_rgb=False)
    for k in range(4):
        gray = tifffile.imread(str(tmp_path / "src_bf" / f"bf_fov_{k}.tif"))
        planar_rgb = np.stack([gray, gray, gray], axis=0)  # (3, H, W)
        tifffile.imwrite(
            str(rgb_dir / f"rgb_{k}.tif"),
            planar_rgb,
            photometric="rgb",
            planarconfig="separate",
        )

    out_tif = tmp_path / "planar_rgb_out.tif"
    res = stitch_directory(rgb_dir, out_tif, overlap=0.25, device="cpu", save_preview=False)
    out_img = tifffile.imread(str(out_tif))
    assert out_img.ndim == 2, f"平面分储 RGB 被误当作 3D Z 栈写出: shape={out_img.shape}"
    assert res["summary"]["modality"] == MODALITY_BRIGHTFIELD

    cyx_dir = tmp_path / "multi_channel_cyx"
    cyx_dir.mkdir()
    for k in range(2):
        tifffile.imwrite(
            str(cyx_dir / f"ch_{k}.tif"),
            np.zeros((2, 64, 64), dtype=np.uint16),
            metadata={"axes": "CYX"},
        )
    with pytest.raises(ValueError, match="多通道 TIFF"):
        stitch_directory(cyx_dir, tmp_path / "cyx_out.tif", device="cpu")


def test_metadata_zero_overlap_and_grid_mismatch_guard(tmp_path: Path) -> None:
    """验证 `useRepeatRate=1.0` 正确解析为零重叠，且元数据网格块数不匹配时拒绝静默改几何。"""
    zero_dir = tmp_path / "zero_ov"
    zero_dir.mkdir()
    (zero_dir / "stitch_context.json").write_text(
        json.dumps({"stitchParams": {"posRows": 2, "posCols": 2, "useRepeatRate": 1.0, "tileCrop": 0}}),
        encoding="utf-8",
    )
    for k in range(4):
        tifffile.imwrite(str(zero_dir / f"t_{k}.tif"), np.full((32, 32), 100 + 10 * k, dtype=np.uint8))

    ctx = load_stitch_context(zero_dir)
    assert ctx.overlap == pytest.approx(0.0)
    res_zero = stitch_directory(
        zero_dir,
        tmp_path / "zero_out.tif",
        register=False,
        photometry_mode="none",
        crop_to_valid=False,
        device="cpu",
        save_preview=False,
    )
    assert res_zero["summary"]["overlap"] == pytest.approx(0.0)
    assert res_zero["summary"]["output_shape"] == [64, 64]

    # 元数据声明 3×2（6 块）但目录只有 4 块：必须显式报错而非静默改拼 2×2
    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "stitch_context.json").write_text(
        json.dumps({"stitchParams": {"posRows": 3, "posCols": 2, "useRepeatRate": 0.8}}),
        encoding="utf-8",
    )
    for k in range(4):
        tifffile.imwrite(str(mismatch_dir / f"t_{k}.tif"), np.full((32, 32), 100, dtype=np.uint8))
    with pytest.raises(ValueError, match="应有 6 个视野"):
        stitch_directory(mismatch_dir, tmp_path / "mismatch_out.tif", device="cpu")


def test_ri_uint16_guard_and_dtype_saturation_no_wraparound(tmp_path: Path) -> None:
    """验证显式荧光 float32 同时传 `--ri-uint16 --output-dtype uint8` 时饱和截断至 255 而非回绕为 44。"""
    fl_dir = tmp_path / "fl_f32"
    fl_dir.mkdir()
    for k in range(4):
        tifffile.imwrite(str(fl_dir / f"fl_{k}.tif"), np.full((48, 48), 300.0, dtype=np.float32))

    out_tif = tmp_path / "fl_u8.tif"
    stitch_directory(
        fl_dir,
        out_tif,
        modality=MODALITY_FLUORESCENCE,
        vignetting_mode="none",
        photometry_mode="none",
        register=False,
        ri_to_uint16=True,
        output_dtype="uint8",
        device="cpu",
        save_preview=False,
    )
    arr = tifffile.imread(str(out_tif))
    assert arr.dtype == np.uint8
    assert int(np.min(arr)) == 255 and int(np.max(arr)) == 255


def test_streaming_single_ifd_z_boundary_weight_atomic_write_and_sparse_64z(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """综合回归：单 IFD 无视图钉死、越界 Z 权重 1e-3 与内存路径一致、失败原子写盘、64 层孤立焦层与质检告警。"""
    from image_stitcher.dataset_io import _build_quality_assessment
    from image_stitcher.tile_stitching import LazyZTileReader, run_streaming_3d_stitching

    # 1. 单 IFD 3D TIFF：验证缓存切片是独立副本（不钉住整卷数组）且不拒绝单 IFD 布局
    s_dir = tmp_path / "single_ifd"
    s_dir.mkdir()
    vol_a = np.full((6, 64, 64), 100.0, dtype=np.float32)
    vol_b = np.full((6, 64, 64), 900.0, dtype=np.float32)
    p_a = s_dir / "tile_0.tif"
    p_b = s_dir / "tile_1.tif"
    tifffile.imwrite(str(p_a), vol_a, imagej=True, metadata={"axes": "ZYX"})
    tifffile.imwrite(str(p_b), vol_b, imagej=True, metadata={"axes": "ZYX"})
    with LazyZTileReader([p_a, p_b], z_dim=6, cache_slices=2) as reader:
        sl = reader.get_slice(0, 0)
        assert sl.base is None

    # 2. 越界 Z 权重一致性：pos_z = [-1.0, +1.0] 时，tile 1 在 z_out=0 处 z_src=-1.0 越界，
    # 流式路径必须与内存路径一致赋予 1e-3 兜底权重，重叠区首层接近 100.8 而非 500.0
    pos_3d = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 48.0]], dtype=np.float64)
    out_zb = tmp_path / "z_bounds_stream.tif"
    run_streaming_3d_stitching(
        [p_a, p_b],
        out_zb,
        positions=pos_3d,
        register=False,
        align_z=True,
        vignetting_mode="none",
        photometry_mode="none",
        equalize_exposure=False,
        blend_mode="feather",
        crop_to_valid=False,
        device="cpu",
    )
    st_vol = tifffile.imread(str(out_zb))
    ov_val_z0 = float(np.mean(st_vol[0, 16:48, 52:60]))
    assert ov_val_z0 < 120.0, f"流式路径越界 Z 层未降低权重，重叠区被端层拉偏至 {ov_val_z0:.1f}"

    # 3. 流式路径禁止写入 .png 目标后缀
    with pytest.raises(ValueError, match=r"\.tif"):
        run_streaming_3d_stitching([p_a, p_b], tmp_path / "bad_ext.png", positions=pos_3d, register=False, device="cpu")

    # 4. 原子写盘保护：第 3 页写盘失败时，既有输出文件保持原样且不残留临时文件
    existing_out = tmp_path / "keep_existing.tif"
    sentinel = b"EXISTING_VALID_TIFF_SENTINEL"
    existing_out.write_bytes(sentinel)
    real_write = tifffile.TiffWriter.write
    call_count = {"n": 0}

    def _flaky_write(self: tifffile.TiffWriter, *args: object, **kwargs: object) -> object:
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise OSError("模拟磁盘空间不足")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffWriter, "write", _flaky_write)
    with pytest.raises(OSError, match="模拟磁盘空间不足"):
        run_streaming_3d_stitching(
            [p_a, p_b],
            existing_out,
            positions=pos_3d,
            register=False,
            vignetting_mode="none",
            photometry_mode="none",
            equalize_exposure=False,
            blend_mode="feather",
            device="cpu",
        )
    assert existing_out.read_bytes() == sentinel
    assert list(tmp_path.glob("*.tmp.tif")) == []

    # 5. 64 层稀疏共聚焦仅单层（含非中点 Z=1/2/3/11）有结构：自适应焦带加密补扫必须全部命中
    sparse64_dir = tmp_path / "sparse64"
    sparse64_dir.mkdir()
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    blob = np.clip(np.rint(1200.0 * np.exp(-0.5 * (((yy - 32.0) / 3.0) ** 2 + ((xx - 32.0) / 3.0) ** 2))), 0, 65535)
    for z_hit in (1, 2, 3, 11):
        s64 = np.zeros((64, 64, 64), dtype=np.uint16)
        s64[z_hit] = blob
        p_s64 = sparse64_dir / f"t_z{z_hit}.tif"
        tifffile.imwrite(str(p_s64), s64)
        z0, z1 = select_focus_z_slab([p_s64], z_dim=64, max_reg_slices=11)
        assert z0 <= z_hit < z1, f"64 层孤立焦层 Z={z_hit} 漏检: [{z0}, {z1})"

    # 6. 碎片化位姿图 [2, 1, 1]（仅 1/6 边）必须判定为 WARN 而非 OK
    qa_bad = _build_quality_assessment(
        4,
        {"registered_pairs": 1, "mean_rbncc": 0.45, "loop_residual_rms_xy": 0.0},
        {"num_candidate_links": 6, "connected_components": [2, 1, 1]},
        register=True,
    )
    assert qa_bad["status"] == "WARN"


def test_multichannel_cli_preserves_leading_underscore_and_excludes_custom_output_dir(tmp_path: Path) -> None:
    """验证 `--channel all` 区分 `_GFP` 与 `GFP` 且自定义中文输出子目录在重跑时不会被吞入为输入通道。"""
    _make_2d_brightfield_tiles(tmp_path / "_GFP", seed=11)
    _make_2d_brightfield_tiles(tmp_path / "GFP", seed=22)

    custom_out = tmp_path / "拼接成果"
    rc1 = cli_main(
        [str(tmp_path), "-o", str(custom_out), "--channel", "all", "--overlap", "0.25", "--device", "cpu", "--quiet"]
    )
    assert rc1 == 0
    assert (custom_out / "_GFP_stitched.tif").is_file()
    assert (custom_out / "GFP_stitched.tif").is_file()

    # 第二次不传 -o 重跑或直接发现通道：自定义中文输出目录 `拼接成果` 不得被当成新通道吞入
    found = [d.name for d in list_channel_directories(tmp_path)]
    assert "拼接成果" not in found
    assert set(found) == {"_GFP", "GFP"}


def test_discover_auto_unwraps_single_nested_timestamp_wrapper_dir(tmp_path: Path) -> None:
    """验证外层包装目录仅含唯一时间戳采集子目录（内含 stitch_context.json 与通道目录）时自动穿透发现。"""
    inner = tmp_path / "outer_export" / "2026-12-02_13-54-17_stitch"
    ch = inner / "3D PGT"
    ch.mkdir(parents=True)
    (inner / "manifest").mkdir()
    (inner / "stitch").mkdir()
    tifffile.imwrite(str(inner / "stitch" / "3D PGT-stitched.tif"), np.zeros((32, 32), dtype=np.uint16))
    (inner / "stitch_context.json").write_text(
        json.dumps({"nameList": ["3D PGT"], "stitchParams": {"posRows": 2, "posCols": 2, "useRepeatRate": 0.8}}),
        encoding="utf-8",
    )
    for k in range(4):
        tifffile.imwrite(str(ch / f"3D PGT-{k}-RI.tif"), np.full((32, 32), 1.333, dtype=np.float32))

    resolved_dir, files, ctx = discover_tile_files(tmp_path / "outer_export")
    assert resolved_dir == ch
    assert len(files) == 4
    assert ctx.grid_shape == (2, 2)
    assert ctx.overlap == pytest.approx(0.20)


def test_p0_direct_streaming_api_refuses_to_overwrite_input_tile(tmp_path: Path) -> None:
    """[P0 回归] 直接调用 `run_streaming_3d_stitching` 时，输出指向原片或其路径别名/硬链接必须拒绝。"""
    import os

    from image_stitcher.tile_stitching import run_streaming_3d_stitching

    in_dir = tmp_path / "tiles_3d"
    in_dir.mkdir()
    paths: list[Path] = []
    for k in range(2):
        p = in_dir / f"Tile_{k}.tif"
        tifffile.imwrite(
            str(p),
            np.full((4, 48, 48), 100 + 50 * k, dtype=np.uint16),
            photometric="minisblack",
            metadata={"axes": "ZYX"},
        )
        paths.append(p)

    orig_bytes = paths[0].read_bytes()
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 36.0]], dtype=np.float64)

    # 1. 直接指向 tile_paths[0]
    with pytest.raises(ValueError, match="覆盖原片"):
        run_streaming_3d_stitching(paths, paths[0], positions=pos, register=False, device="cpu")
    assert paths[0].read_bytes() == orig_bytes

    # 2. 规范化相对段（`in_dir/../tiles_3d/Tile_0.tif`）与大小写别名
    alias_path = in_dir / ".." / "tiles_3d" / "tile_0.tif"
    if os.name == "nt":
        with pytest.raises(ValueError, match="覆盖原片"):
            run_streaming_3d_stitching(paths, alias_path, positions=pos, register=False, device="cpu")
        assert paths[0].read_bytes() == orig_bytes

    # 3. 同文件硬链接别名（os.path.samefile）
    hardlink = tmp_path / "alias_hardlink.tif"
    try:
        os.link(str(paths[0]), str(hardlink))
    except OSError:
        hardlink = None
    if hardlink is not None:
        with pytest.raises(ValueError, match="覆盖原片"):
            run_streaming_3d_stitching(paths, hardlink, positions=pos, register=False, device="cpu")
        assert paths[0].read_bytes() == orig_bytes


def test_single_channel_leaf_dir_preserved_and_context_modality_priority(tmp_path: Path) -> None:
    """[P1 回归] 无元数据单通道 `root/488nm/` 不得被误解包吞掉；`stitch_context.json` 模态优先于像素阈值。"""
    from image_stitcher.dataset_io import infer_modality_from_context

    # 1. 仅含单个图块叶子通道 `488nm` 且无 stitch_context.json
    root = tmp_path / "single_ch_root"
    ch_dir = root / "488nm"
    ch_dir.mkdir(parents=True)
    for k in range(2):
        tifffile.imwrite(str(ch_dir / f"fov_{k}.tif"), np.full((48, 48), 100 + 20 * k, dtype=np.uint16))

    ch_list = [d.name for d in list_channel_directories(root)]
    assert ch_list == ["488nm"], f"单通道目录被误解包导致列表为空: {ch_list}"

    r_exp, f_exp, _ = discover_tile_files(root, channel="488nm")
    assert r_exp == ch_dir and len(f_exp) == 2

    r_auto, f_auto, _ = discover_tile_files(root)
    assert r_auto == ch_dir and len(f_auto) == 2

    rc = cli_main([str(root), "--channel", "all", "--overlap", "0.2", "--device", "cpu", "--quiet"])
    assert rc == 0
    assert (root / "ImageStitcher_output" / "488nm_stitched.tif").is_file()

    # 2. 元数据模态优先：即使明场像素对比度极低（下尾 ~2%），上下文 `BFKey` / `nameList` 也应优先定性
    bf_root = tmp_path / "ctx_bf_root"
    bf_ch = bf_root / "BF"
    bf_ch.mkdir(parents=True)
    (bf_root / "stitch_context.json").write_text(
        json.dumps(
            {
                "nameList": ["BF"],
                "keyList": ["BF"],
                "BFKey": "BF",
                "stitchParams": {"posRows": 1, "posCols": 2, "useRepeatRate": 0.8},
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(19)
    for k in range(2):
        # 极低对比度 float32 落在 [1.28, 1.35] 看似 RI，但 stitch_context.json 明确声明 BF
        img = np.full((48, 48), 1.333, dtype=np.float32)
        img[10:20, 10:20] = 1.320
        img += rng.normal(0.0, 5e-4, img.shape).astype(np.float32)
        tifffile.imwrite(str(bf_ch / f"BF-{k}.tif"), img)
    ctx = load_stitch_context(bf_root)
    assert infer_modality_from_context(ctx, bf_ch) == MODALITY_BRIGHTFIELD
    res = stitch_directory(
        bf_root,
        tmp_path / "ctx_bf_out.tif",
        register=False,
        photometry_mode="none",
        vignetting_mode="none",
        device="cpu",
        save_preview=False,
    )
    assert res["summary"]["modality"] == MODALITY_BRIGHTFIELD


def test_phase1_channel_with_accessories(tmp_path):
    ch = tmp_path / "488nm"
    (ch / "metadata").mkdir(parents=True)
    for k in range(2):
        tifffile.imwrite(ch / f"原片{k}.tif", np.full((48, 48), k + 50, np.uint16))
    for with_context in (False, True):
        if with_context:
            (ch / "stitch_context.json").write_text("{}", encoding="utf-8")
        assert list_channel_directories(tmp_path) == [ch]
        assert discover_tile_files(tmp_path)[0] == discover_tile_files(tmp_path, channel="488nm")[0] == ch
    assert cli_main([str(tmp_path), "--channel", "all", "--device", "cpu", "--quiet"]) == 0


@pytest.mark.parametrize("streaming", ["always", "never"])
def test_phase1_ambiguous_encoding_preserves_scale(tmp_path, streaming):
    from image_stitcher.tile_stitching import detect_imaging_modality as detect

    fl = np.full((100, 100), 20, dtype=np.float32)
    fl[-10:] = 250
    fl[4, 8] = -0.1
    assert detect([fl])[0] == MODALITY_FLUORESCENCE
    fl[:10] = -0.1
    assert detect([fl])[0] == MODALITY_QUANTITATIVE_PHASE
    root = tmp_path / "无元数据"
    root.mkdir()
    for peak in (1.353, 1.312):
        ri = np.full((100, 100), 1.333, np.float32)
        ri[:5] = peak
        coded = np.rint((ri - 1) * 65535).astype(np.uint16)
        assert detect([coded])[1]["confidence"] == "low"
        assert detect([coded], encoding_hint="ri_uint16")[0] == MODALITY_QUANTITATIVE_PHASE
        for i in range(2):
            tifffile.imwrite(root / f"tile{i}.tif", np.stack([coded] * 3), photometric="minisblack")
        out = tmp_path / "out.tif"
        stitch_directory(
            root,
            out,
            positions=np.array([[0, 0], [0, 75]]),
            register=False,
            streaming=streaming,
            device="cpu",
            ri_to_uint16=True,
            save_preview=False,
        )
        image = tifffile.imread(out)
        assert image.dtype == coded.dtype
        np.testing.assert_array_equal(image[0, :, :100], coded)

    # A low-confidence floating point baseline would actually be eligible for
    # RI conversion by dtype and median alone. It must stay in its input units.
    ambiguous = np.full((3, 100, 100), 1.333, "f")
    ambiguous[:, :5] *= 0.965
    for i in range(2):
        tifffile.imwrite(root / f"tile{i}.tif", ambiguous, photometric="minisblack")
    dest = tmp_path / "preserved.tif"
    stitch_directory(
        root,
        dest,
        positions=np.array([[0, 0], [0, 75]]),
        register=False,
        streaming=streaming,
        device="cpu",
        ri_to_uint16=True,
        save_preview=False,
    )
    image = tifffile.imread(dest)
    assert image.dtype == np.float32
    np.testing.assert_allclose(image[:, :, :100], ambiguous, rtol=0, atol=1e-6)


@pytest.mark.parametrize("model", ["additive", "multiplicative"])
def test_phase1_uncertain_overlap_evidence_does_not_change_units(model):
    from image_stitcher.tile_stitching import run_tile_stitching

    v = np.random.default_rng(22).integers(1960, 2040, (128, 220), dtype=np.uint16)
    a, b = v[:, :128], v[:, 92:]
    shifted = b + 50 if model == "additive" else np.rint(b * 1.025).astype(np.uint16)
    result = run_tile_stitching(
        [a, shifted],
        positions=np.array([[0, 0], [0, 92]]),
        register=False,
        blend_mode="auto",
    )
    d = result["diagnostics"]
    assert d["modality_stats"]["confidence"] == "low"
    assert d["modality_stats"]["overlap_evidence"] == model
    assert d["photometry_mode"] == d["vignetting_mode"] == "none"
    assert d["blend_mode"] == "overlap_cosine"
    np.testing.assert_array_equal(result["outputs"]["image"][:, :92], a[:, :92])
    np.testing.assert_array_equal(result["outputs"]["image"][:, 128:], shifted[:, 36:])


def test_phase1_single_ifd_fallback_decodes_each_compressed_volume_once(tmp_path, monkeypatch):
    from image_stitcher.tile_stitching import run_streaming_3d_stitching

    paths = [tmp_path / f"视野{i}.tif" for i in range(2)]
    volume = np.full((24, 64, 64), 1.333, "f")
    for path in paths:
        tifffile.imwrite(
            path,
            volume,
            volumetric=True,
            photometric="minisblack",
            compression="deflate",
            metadata={"axes": "ZYX"},
        )
        with tifffile.TiffFile(path) as tif:
            assert len(tif.pages) == 1

    decode = tifffile.TiffPageSeries.asarray
    reads = []

    def counted(series, *args, **kwargs):
        reads.append(series.shape)
        return decode(series, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", counted)
    out = tmp_path / "merged.tif"
    run_streaming_3d_stitching(
        paths,
        out,
        positions=np.array([[0, 0], [0, 48]]),
        register=False,
        equalize_exposure=True,
        border_crop_px=2,
        modality=MODALITY_QUANTITATIVE_PHASE,
        blend_mode="overlap_cosine",
        device="cpu",
    )
    assert reads.count(volume.shape) == len(paths)
    np.testing.assert_allclose(tifffile.imread(out), 1.333, rtol=0, atol=1e-6)


def test_cli_reference_channel_positions_from_calibration_and_dry_run(tmp_path: Path) -> None:
    """验证 --dry-run、--channel all --reference-channel、--positions-from 及 --flat-field/--dark-field 闭环。"""
    from image_stitcher import load_positions_from_report
    from image_stitcher.cli import main as cli_main
    from image_stitcher.tile_stitching import build_nominal_grid_positions

    rng = np.random.default_rng(1234)
    ht, wt, crop = 96, 96, 8
    raw_h, raw_w = ht + 2 * crop, wt + 2 * crop
    yy, xx = np.mgrid[:240, :240].astype(np.float32)
    world_405 = np.full((240, 240), 100.0, dtype=np.float32)
    world_640 = np.full((240, 240), 120.0, dtype=np.float32)
    for _ in range(35):
        cy, cx = rng.uniform(20, 220), rng.uniform(20, 220)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 28.0)
        world_405 += rng.uniform(150.0, 450.0) * blob
        world_640 += rng.uniform(40.0, 120.0) * blob

    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="raster", step_hw=(72.0, 72.0))
    root = tmp_path / "multi_fl"
    (root / "405nm").mkdir(parents=True)
    (root / "640nm").mkdir(parents=True)
    for k, (py, px) in enumerate(nom.astype(int)):
        # Subtle stage shift on tile 1 so registration learns a real non-zero shift
        dy_s, dx_s = (2, -2) if k == 1 else (0, 0)
        y0, x0 = py + dy_s, px + dx_s
        p4 = world_405[y0 : y0 + raw_h, x0 : x0 + raw_w]
        p6 = world_640[y0 : y0 + raw_h, x0 : x0 + raw_w]
        tifffile.imwrite(str(root / "405nm" / f"tile_{k}.tif"), np.clip(np.rint(p4), 0, 65535).astype(np.uint16))
        tifffile.imwrite(str(root / "640nm" / f"tile_{k}.tif"), np.clip(np.rint(p6), 0, 65535).astype(np.uint16))

    # 1. --dry-run must exit 0 and create ZERO output files
    out_dir = tmp_path / "out_all"
    rc = cli_main([str(root), "--channel", "all", "-o", str(out_dir), "--rows", "2", "--cols", "2", "--dry-run"])
    assert rc == 0
    assert not out_dir.exists()

    # 2. --channel all --reference-channel 405nm must register 405nm first and reuse identical positions for 640nm
    rc = cli_main(
        [
            str(root),
            "--channel",
            "all",
            "--reference-channel",
            "405nm",
            "-o",
            str(out_dir),
            "--rows",
            "2",
            "--cols",
            "2",
            "--overlap",
            "0.25",
            "--border-crop",
            str(crop),
            "--device",
            "cpu",
            "--quiet",
        ]
    )
    assert rc == 0
    rep_405 = out_dir / "405nm_stitched.stitch_report.json"
    rep_640 = out_dir / "640nm_stitched.stitch_report.json"
    assert rep_405.is_file() and rep_640.is_file()
    pos_405 = load_positions_from_report(rep_405)
    pos_640 = load_positions_from_report(rep_640)
    np.testing.assert_allclose(pos_640, pos_405, atol=1e-6)
    assert tifffile.imread(str(out_dir / "405nm_stitched.tif")).shape == tifffile.imread(
        str(out_dir / "640nm_stitched.tif")
    ).shape

    # 3. --positions-from + --flat-field + --dark-field (full-FOV raw calibration cropped automatically to match tiles)
    flat_ref = tmp_path / "flat_ref.tif"
    dark_ref = tmp_path / "dark_ref.tif"
    tifffile.imwrite(str(flat_ref), np.full((raw_h, raw_w), 1.0, dtype=np.float32))
    tifffile.imwrite(str(dark_ref), np.full((raw_h, raw_w), 100.0, dtype=np.float32))
    out_single = tmp_path / "640nm_reused.tif"
    rc = cli_main(
        [
            str(root),
            "--channel",
            "640nm",
            "-o",
            str(out_single),
            "--positions-from",
            str(rep_405),
            "--flat-field",
            str(flat_ref),
            "--dark-field",
            str(dark_ref),
            "--border-crop",
            str(crop),
            "--device",
            "cpu",
            "--quiet",
        ]
    )
    assert rc == 0 and out_single.is_file()
    pos_reused = load_positions_from_report(out_single.with_suffix(".stitch_report.json"))
    np.testing.assert_allclose(pos_reused, pos_405, atol=1e-6)

    # 4. Guardrails: invalid --reference-channel in --dry-run, mismatched calibration size, output=calibration conflict
    with pytest.raises(ValueError, match="未找到参考通道"):
        cli_main(
            [
                str(root),
                "--channel",
                "all",
                "--reference-channel",
                "missing_ch",
                "--dry-run",
            ]
        )
    bad_flat = tmp_path / "bad_flat.tif"
    tifffile.imwrite(str(bad_flat), np.ones((32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="参考帧尺寸"):
        stitch_directory(root, tmp_path / "bad_cal.tif", channel="640nm", flat_field=bad_flat, device="cpu")
    with pytest.raises(ValueError, match="原始输入图块文件重合"):
        stitch_directory(root, flat_ref, channel="640nm", flat_field=flat_ref, border_crop_px=crop, device="cpu")


def test_phase22_p0_guards_unified_dry_run_multichannel_and_calibration_exclusion(tmp_path: Path) -> None:
    """Phase 2.2: P0 remove-seams/report overwrite guards, unified dry-run validation,
    calibration auto-exclusion, multi-channel correspondence checks, and strict report validation."""
    from image_stitcher import load_positions_from_report
    from image_stitcher.cli import main as cli_main

    # 1. P0-01: remove-seams --dry-run must never write files and must refuse overwriting raw input
    raw_img = tmp_path / "raw_mosaic.tif"
    tifffile.imwrite(str(raw_img), np.random.default_rng(7).integers(10, 220, (128, 128), dtype=np.uint8))
    raw_bytes = raw_img.read_bytes()
    with pytest.raises(ValueError, match="原始输入图块文件重合"):
        cli_main([str(raw_img), "--mode", "remove-seams", "--dry-run", "-o", str(raw_img), "--device", "cpu"])
    assert raw_img.read_bytes() == raw_bytes
    dry_png = tmp_path / "healed_dry.png"
    assert cli_main([str(raw_img), "--mode", "remove-seams", "--dry-run", "-o", str(dry_png), "--device", "cpu"]) == 0
    assert not dry_png.exists()

    # 2. P0-02 & P1-05 & P1-06: positions-from overwrite guard, bad crop/overlap dry-run, calibration auto-exclusion
    tdir = tmp_path / "tiles"
    tdir.mkdir()
    tile = np.random.default_rng(9).integers(100, 400, (96, 96), dtype=np.uint16)
    for k in range(2):
        tifffile.imwrite(str(tdir / f"tile_{k}.tif"), tile)
    # Place flat/dark calibration files INSIDE tiles/ -> must be excluded from tile discovery!
    flat_in = tdir / "flat.tif"
    dark_in = tdir / "dark.tif"
    tifffile.imwrite(str(flat_in), np.ones((96, 96), dtype=np.float32))
    tifffile.imwrite(str(dark_in), np.full((96, 96), 20.0, dtype=np.float32))

    rep = tmp_path / "a.stitch_report.json"
    rep.write_text('{"positions": [[0, 0], [0, 72]], "keep_sentinel": 1}', encoding="utf-8")
    rep_bytes = rep.read_bytes()

    # Overwriting input report via -o a.tif must be rejected in BOTH --dry-run and real run
    for extra in (["--dry-run"], []):
        with pytest.raises(ValueError, match="原始输入图块文件重合"):
            cli_main([str(tdir), "--positions-from", str(rep), "-o", str(tmp_path / "a.tif"),
                      "--flat-field", str(flat_in), "--dark-field", str(dark_in), "--device", "cpu", *extra])
    assert rep.read_bytes() == rep_bytes

    # Calibration frames inside tiles/ auto-excluded -> exactly 2 tiles stitched cleanly!
    out_ok = tmp_path / "ok.tif"
    rc = cli_main([str(tdir), "-o", str(out_ok), "--rows", "1", "--cols", "2", "--overlap", "0.25",
                   "--flat-field", str(flat_in), "--dark-field", str(dark_in), "--device", "cpu", "--quiet"])
    assert rc == 0 and out_ok.is_file()

    # Unified --dry-run validation: rejects bad crop, negative crop, bad overlap with crop, mismatched grid
    with pytest.raises(ValueError, match="裁边宽度"):
        cli_main([str(tdir), "--flat-field", str(flat_in), "--dark-field", str(dark_in),
                  "--border-crop", "48", "--dry-run", "--device", "cpu"])
    with pytest.raises(ValueError, match="裁边宽度"):
        cli_main([str(tdir), "--flat-field", str(flat_in), "--dark-field", str(dark_in),
                  "--border-crop", "-2", "--dry-run", "--device", "cpu"])
    with pytest.raises(ValueError, match="重叠比例"):
        cli_main([str(tdir), "--flat-field", str(flat_in), "--dark-field", str(dark_in),
                  "--border-crop", "8", "--overlap", "1.1", "--dry-run", "--device", "cpu"])
    with pytest.raises(ValueError, match="不匹配"):
        cli_main([str(tdir), "--flat-field", str(flat_in), "--dark-field", str(dark_in),
                  "--rows", "2", "--cols", "2", "--dry-run", "--device", "cpu"])

    # 3. P2-04: Strict load_positions_from_report guards
    for bad_name, payload in [
        ("bool.json", '{"positions": [[true, false], [false, true]]}'),
        ("str.json", '{"positions": [["0", "0"], ["0", "72"]]}'),
        ("dup.json", '{"positions": [[10, 10], [10, 10]]}'),
        ("huge.json", '{"positions": [[0, 0], [0, 1e23]]}'),
    ]:
        bp = tmp_path / bad_name
        bp.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            load_positions_from_report(bp)

    # 4. P1-04: Multi-channel pre-flight catches count / 1-tile / size / numbering mismatch BEFORE writing
    def _check_mc_reject(name: str, ch1_files: list[tuple[str, tuple[int, int]]]) -> None:
        mroot = tmp_path / name
        (mroot / "405nm").mkdir(parents=True)
        (mroot / "640nm").mkdir(parents=True)
        for idx in range(2):
            tifffile.imwrite(str(mroot / "405nm" / f"tile_{idx}.tif"), tile)
        for fname, hw in ch1_files:
            tifffile.imwrite(str(mroot / "640nm" / fname), np.full(hw, 200, dtype=np.uint16))
        out_mc = tmp_path / f"out_{name}"
        with pytest.raises(ValueError):
            cli_main([str(mroot), "--channel", "all", "--reference-channel", "405nm",
                      "-o", str(out_mc), "--device", "cpu", "--quiet"])
        assert not out_mc.exists()

    _check_mc_reject("mc_count", [("tile_0.tif", (96, 96)), ("tile_1.tif", (96, 96)), ("tile_2.tif", (96, 96))])
    _check_mc_reject("mc_single", [("tile_0.tif", (96, 96))])
    _check_mc_reject("mc_size", [("tile_0.tif", (96, 98)), ("tile_1.tif", (96, 98))])
    _check_mc_reject("mc_shifted_idx", [("tile_1.tif", (96, 96)), ("tile_2.tif", (96, 96))])


@pytest.mark.parametrize("flag", ["--flat-field", "--dark-field", "--positions-from"])
def test_remove_seams_rejects_stitch_inputs_before_writing(tmp_path, flag):
    raw = tmp_path / "input.tif"
    ref = tmp_path / "flat.tif"
    tifffile.imwrite(raw, np.random.default_rng(432).integers(10, 230, (256, 256), dtype="u1"))
    tifffile.imwrite(ref, np.full((256, 256), 10, dtype="u2"))
    before = ref.read_bytes()
    for extra in (["--dry-run"], []):
        with pytest.raises(ValueError, match="remove-seams"):
            cli_main([str(raw), "--mode", "remove-seams", flag, str(ref), "-o", str(ref), *extra])
        assert ref.read_bytes() == before


def test_batch_preflight_validates_every_png_and_output_path(tmp_path):
    out = tmp_path / "out"
    for name in ("A", "B"):
        ch = tmp_path / name
        ch.mkdir()
        for i in range(2):
            width = 100 if name == "B" and i == 1 else 96
            cv2.imencode(".png", np.full((96, width), 64, "u1"))[1].tofile(str(ch / f"tile_{i}.png"))
    for extra in (["--dry-run"], []):
        with pytest.raises(ValueError, match="尺寸"):
            cli_main([str(tmp_path), "--channel", "all", "--reference-channel", "A", "-o", str(out), *extra])
        assert not out.exists()
        for args in ([str(tmp_path / "A")], [str(ch / "tile_0.png"), "--mode", "remove-seams"]):
            for target in (tmp_path / "bad.zzz", tmp_path / "B"):
                with pytest.raises(ValueError, match="输出"):
                    cli_main([*args, "-o", str(target), *extra])


def test_report_reuse_verifies_tile_identity_and_effective_size(tmp_path):
    src = tmp_path / "new"
    for name in ("B", "C"):
        ch = src / name
        ch.mkdir(parents=True)
        for i in (1, 2):
            tifffile.imwrite(ch / f"tile_{i}.tif", np.full((96, 96), 100, "u2"))
    report = tmp_path / "ref.json"
    payload = {"diagnostics": {"positions": [[0, 0], [0, 72]]}, "input_files": ["tile_0.tif", "tile_1.tif"]}
    out = tmp_path / "jobs"
    for args in ([str(src), "--channel", "all", "-o", str(out)], [str(src / "B"), "-o", str(out / "b.tif")]):
        for extra in (["--dry-run"], []):
            report.write_text(json.dumps(payload), encoding="utf-8")
            with pytest.raises(ValueError, match="编号"):
                cli_main([*args, "--positions-from", str(report), *extra])
            assert not out.exists()
    payload["input_files"] = ["405nm_3D_tile_1.tif", "405nm_3D_tile_2.tif"]
    payload["input_tile_shape"] = [5, 112, 112]
    report.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="尺寸"):
        stitch_directory(src / "B", out / "b.tif", positions_source=report, register=False)
    payload["border_crop_px"] = 8
    report.write_text(json.dumps(payload), encoding="utf-8")
    res = stitch_directory(src / "B", out / "b.tif", positions_source=report, device="cpu")
    np.testing.assert_allclose(res["diagnostics"]["positions"], payload["diagnostics"]["positions"])
    assert res["summary"]["output_shape"] == [96, 168]
    report.write_text(json.dumps(payload["diagnostics"]), encoding="utf-8")
    res = stitch_directory(src / "B", out / "old.tif", positions_source=report, register=False, device="cpu")
    assert res["summary"]["quality_assessment"]["status"] == "WARN"


@pytest.mark.parametrize("names", [None, [], ["row2_col0", "row2_col1"], ["tile_0", "unknown"]])
def test_reference_rejects_missing_or_mismatched_declared_channel(tmp_path, names):
    (tmp_path / "stitch_context.json").write_text('{"nameList":["A","B"]}', encoding="utf-8")
    for channel, files in (("A", ["row1_col0", "row1_col1"]), ("B", names)):
        if files is None:
            continue
        d = tmp_path / channel
        d.mkdir()
        for name in files:
            tifffile.imwrite(d / f"{name}.tif", np.ones((64, 64), dtype="u1"))
    out = tmp_path / "out"
    for extra in (["--dry-run"], []):
        with pytest.raises(ValueError, match="残缺|编号"):
            cli_main([str(tmp_path), "--channel", "all", "--reference-channel", "A", "-o", str(out), *extra])
        assert not out.exists()


def test_position_report_rejects_partial_duplicates_and_excessive_area(tmp_path):
    from image_stitcher import load_positions_from_report

    report = tmp_path / "bad.json"
    for coords in ([[0, 0], [0, 72], [0, 72]], [[0, 0], [1_000_000, 1_000_000]]):
        report.write_text(json.dumps({"positions": coords}), encoding="utf-8")
        with pytest.raises(ValueError, match="重合|画布"):
            load_positions_from_report(report)


def test_remove_seams_checks_tiff_axes_before_decoding_stack(tmp_path):
    from image_stitcher.cli import _read_single_image

    stack, rgb, output = (tmp_path / name for name in ("stack.tif", "rgb.tif", "out.tif"))
    planes = np.random.default_rng(47).integers(1, 200, (3, 64, 96), dtype="uint8")
    tifffile.imwrite(stack, planes, photometric="minisblack", metadata={"axes": "ZYX"})
    tifffile.imwrite(rgb, planes, photometric="rgb", planarconfig="separate")
    for extra in (["--dry-run"], []):
        with pytest.raises(ValueError, match="Z 栈"):
            cli_main([str(stack), "--mode", "remove-seams", "-o", str(output), *extra])
        assert not output.exists()
    np.testing.assert_array_equal(_read_single_image(rgb), np.moveaxis(planes, 0, -1))


def test_reference_batch_rejects_mixed_tiff_depth_before_output(tmp_path):
    out = tmp_path / "out"
    for name in ("A", "B"):
        channel = tmp_path / name
        channel.mkdir()
        for i in range(2):
            dtype = "uint16" if name == "B" and i else "uint8"
            tifffile.imwrite(channel / f"tile_{i}.tif", np.ones((64, 96), dtype=dtype))
    for extra in (["--dry-run"], []):
        with pytest.raises(ValueError, match="数据类型"):
            cli_main([str(tmp_path), "--channel", "all", "--reference-channel", "A", "-o", str(out), *extra])
        assert not out.exists()


def test_reference_batch_skips_absent_declared_channel_when_multiple_present(tmp_path):
    """部分导出目录（如仅拷贝 405nm/561nm 荧光，未拷贝元数据 nameList 中的 3D PGT）应告警并正常对齐现存通道。"""
    (tmp_path / "stitch_context.json").write_text(
        '{"nameList":["3D PGT","405nm","561nm"]}', encoding="utf-8"
    )
    for ch_name in ("405nm", "561nm"):
        ch = tmp_path / ch_name
        ch.mkdir()
        for i in range(2):
            tifffile.imwrite(ch / f"tile_{i}.tif", np.full((64, 64), 100 + i * 20, dtype="u2"))
    out = tmp_path / "out_partial"
    assert (
        cli_main([str(tmp_path), "--channel", "all", "--reference-channel", "405nm", "-o", str(out), "--dry-run"])
        == 0
    )
    assert not out.exists()
