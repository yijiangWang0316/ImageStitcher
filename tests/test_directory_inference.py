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
