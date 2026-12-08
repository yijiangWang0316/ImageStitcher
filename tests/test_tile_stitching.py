"""2D/3D 全模态多视野物理拼接（tile_stitching）核心精度与稳定性单元测试。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from image_stitcher import stitch_tiles
from image_stitcher.tile_stitching import (
    MODALITY_BRIGHTFIELD,
    MODALITY_FLUORESCENCE,
    MODALITY_POLICIES,
    MODALITY_QUANTITATIVE_PHASE,
    build_nominal_grid_positions,
    compute_penalty_and_clip,
    estimate_vignetting,
    get_modality_policy,
)


def _make_biological_canvas(height: int, width: int, seed: int = 123) -> np.ndarray:
    """构造含连续背景、细胞核与高频亮点的合成荧光生物画布。"""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 28.0, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    for _ in range(55):
        cy = rng.uniform(14.0, height - 14.0)
        cx = rng.uniform(14.0, width - 14.0)
        sy = rng.uniform(2.2, 7.5)
        sx = rng.uniform(2.2, 7.5)
        amp = rng.uniform(100.0, 320.0)
        canvas += amp * np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
    for _ in range(130):
        py = rng.uniform(10.0, height - 10.0)
        px = rng.uniform(10.0, width - 10.0)
        canvas += rng.uniform(130.0, 380.0) * np.exp(-0.5 * (((yy - py) / 1.35) ** 2 + ((xx - px) / 1.35) ** 2))
    return canvas


def test_subpixel_registration_and_5stage_stitching_accuracy() -> None:
    """验证强暗角与曝光跳变下的 3x4 宽场荧光全局亚像素配准误差 < 0.25 px 且光度准确恢复。"""
    rng = np.random.default_rng(42)
    ht, wt = 120, 128
    canvas = _make_biological_canvas(340, 480, seed=42)

    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    r2 = ((ty - 58.0) / 85.0) ** 2 + ((tx - 66.0) / 85.0) ** 2
    true_vig = np.clip(1.0 - 0.45 * r2, 0.48, 1.0).astype(np.float32)

    nom = build_nominal_grid_positions((3, 4), (ht, wt), overlap=0.20, scan_order="raster") + 10.0
    jitter = rng.uniform(-3.6, 3.6, size=nom.shape)
    jitter[0] = 0.0
    true_pos = nom + jitter

    true_exposure = np.exp(rng.uniform(-0.18, 0.18, size=12))
    true_exposure /= np.exp(np.mean(np.log(true_exposure)))

    tiles = []
    for k in range(12):
        py, px = true_pos[k]
        clean = map_coordinates(canvas, [ty + py, tx + px], order=3, mode="nearest")
        noisy = 25.0 + clean * true_vig * true_exposure[k] + rng.normal(0.0, 0.9, size=(ht, wt))
        tiles.append(np.clip(np.rint(noisy), 0, 65535).astype(np.uint16))

    result = stitch_tiles(tiles, nom, equalize_exposure=True, vignetting_mode="polynomial", device="cpu")
    stitched = result["outputs"]["image"]
    assert stitched.dtype == np.uint16
    assert stitched.ndim == 2 and stitched.shape[0] > ht and stitched.shape[1] > wt

    est_pos = result["diagnostics"]["positions"]
    pos_err = np.linalg.norm((est_pos - est_pos[0]) - (true_pos - true_pos[0]), axis=1)
    assert float(np.max(pos_err)) < 0.25, f"亚像素最大误差超过 0.25 px: {np.max(pos_err):.4f}"
    assert float(np.mean(pos_err[1:])) < 0.15
    assert result["scalars"]["mean_rbncc"] > 0.85
    assert result["scalars"]["registered_pairs"] >= 15

    est_gains = result["diagnostics"]["gains"]
    est_norm = est_gains / np.exp(np.mean(np.log(est_gains)))
    target_norm = (1.0 / true_exposure) / np.exp(np.mean(np.log(1.0 / true_exposure)))
    gain_rms = float(np.sqrt(np.mean((est_norm - target_norm) ** 2)))
    assert gain_rms < 0.08


@pytest.mark.parametrize("mode", ["polynomial", "log_polar"])
@pytest.mark.parametrize("norm", ["peak", "mean"])
def test_vignetting_flatfield_estimation_bounds_and_recovery(mode: str, norm: str) -> None:
    """验证多项式与对数极坐标平场估计在 peak/mean 归一化下准确恢复有界平滑暗角场。"""
    rng = np.random.default_rng(7)
    ht, wt = 96, 104
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    r2 = ((ty - 44.0) / 68.0) ** 2 + ((tx - 55.0) / 68.0) ** 2
    gt_s = np.clip(1.0 - 0.40 * r2, 0.52, 1.0).astype(np.float32)

    tiles = []
    for _ in range(9):
        bg = np.full((ht, wt), 60.0, dtype=np.float32)
        for _ in range(8):
            cy, cx = rng.uniform(10, ht - 10), rng.uniform(10, wt - 10)
            bg += 150.0 * np.exp(-0.5 * (((ty - cy) / 3.0) ** 2 + ((tx - cx) / 3.0) ** 2))
        obs = 20.0 + bg * gt_s + rng.normal(0.0, 0.8, size=(ht, wt)).astype(np.float32)
        tiles.append(obs)

    prof = estimate_vignetting(tiles, mode=mode, normalization=norm, bounds=(0.35, 1.25))
    assert prof.shading.shape == (ht, wt)
    assert float(np.min(prof.shading)) >= 0.35 - 1e-6
    assert float(np.max(prof.shading)) <= 1.25 + 1e-6
    if norm == "peak":
        assert abs(float(np.max(prof.shading)) - 1.0) < 1e-4
    else:
        assert abs(float(np.mean(prof.shading)) - 1.0) < 2e-2

    rms_shape = float(np.sqrt(np.mean((prof.shading / prof.shading.max() - gt_s / gt_s.max()) ** 2)))
    assert rms_shape < 0.06


def test_dark_empty_tile_spring_tether_and_outlier_clip() -> None:
    """验证纯暗空白视野由载物台弱弹簧稳定锚定且 Huber 截断正确标记离群边。"""
    rng = np.random.default_rng(99)
    ht, wt = 96, 96
    canvas = _make_biological_canvas(220, 220, seed=99)
    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.20, scan_order="snake")
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)

    tiles = []
    for k, (py, px) in enumerate(nom):
        if k == 2:
            tiles.append(np.clip(25.0 + rng.normal(0.0, 1.2, size=(ht, wt)), 0, 255).astype(np.uint8))
        else:
            patch = map_coordinates(canvas, [ty + py, tx + px], order=1)
            tiles.append(np.clip(25.0 + patch * 0.4, 0, 255).astype(np.uint8))

    res = stitch_tiles(tiles, grid_shape=(2, 2), overlap=0.20, scan_order="snake")
    est_pos = res["diagnostics"]["positions"]
    drift = np.linalg.norm((est_pos - est_pos[0]) - (nom - nom[0]), axis=1)
    assert float(np.max(drift)) < 0.50
    assert abs(float(res["diagnostics"]["gains"][2]) - 1.0) < 0.05

    residuals = np.array([[0.1, -0.1], [0.2, 0.0], [9.0, -6.0]], dtype=np.float64)
    weights, clipped = compute_penalty_and_clip(residuals, huber_clip=2.0)
    assert clipped == 1
    assert weights[0] == 1.0 and weights[2] < 0.25


def test_3d_volumetric_tile_stitching_and_cuda_parity() -> None:
    """验证三维 (Z, Y, X) 荧光体拼接在 CPU 与 CUDA 上数值一致。"""
    z_dim, ht, wt = 6, 80, 88
    canvas_2d = _make_biological_canvas(170, 190, seed=314)
    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.20)
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)

    tiles_3d = []
    for py, px in nom:
        base_patch = map_coordinates(canvas_2d, [ty + py + 1.25, tx + px - 0.75], order=1)
        vol = np.stack(
            [gaussian_filter(base_patch, sigma=0.6 + 0.3 * z) * (0.8 + 0.08 * z) for z in range(z_dim)],
            axis=0,
        ).astype(np.float32)
        tiles_3d.append(vol)

    res_cpu = stitch_tiles(tiles_3d, nom, baseline_mode="zero", device="cpu")
    vol_cpu = res_cpu["outputs"]["image"]
    assert vol_cpu.ndim == 3 and vol_cpu.shape[0] == z_dim
    assert vol_cpu.dtype == np.float32

    if torch.cuda.is_available():
        res_gpu = stitch_tiles(tiles_3d, nom, baseline_mode="zero", device="cuda:0")
        vol_gpu = res_gpu["outputs"]["image"]
        assert vol_gpu.shape == vol_cpu.shape
        assert float(np.max(np.abs(vol_gpu - vol_cpu))) < 1e-2


def test_3d_quantitative_phase_ri_z_alignment_snake_auto_and_multiband() -> None:
    """验证无标记 3D RI 自动模态判别、蛇形拓扑自动识别、三维 XY/Z 精配准与多频段融合。"""
    rng = np.random.default_rng(77)
    z_full, hc, wc = 22, 240, 240
    zz, yy, xx = np.mgrid[0:z_full, 0:hc, 0:wc].astype(np.float32)
    vol_gt = np.full((z_full, hc, wc), 1.3330, dtype=np.float32)
    for _ in range(90):
        cz = rng.uniform(4.0, z_full - 4.0)
        cy = rng.uniform(16.0, hc - 16.0)
        cx = rng.uniform(16.0, wc - 16.0)
        sz, sy, sx = rng.uniform(1.5, 3.0), rng.uniform(2.5, 7.0), rng.uniform(2.5, 7.0)
        sign = 1.0 if rng.random() > 0.35 else -0.6
        vol_gt += (
            sign
            * rng.uniform(0.001, 0.004)
            * np.exp(-0.5 * (((zz - cz) / sz) ** 2 + ((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
        )

    zt, ht, wt = 16, 128, 128
    nom_snake = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="snake")
    true_3d = np.column_stack(
        [
            np.array([3.0, 4.35, 2.20, 3.60]),
            nom_snake + np.array([[10.0, 10.0], [12.4, 7.7], [8.3, 13.2], [11.6, 11.8]]),
        ]
    )
    by, bx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    rb2 = ((by - 63.5) / 90.0) ** 2 + ((bx - 63.5) / 90.0) ** 2
    true_bowl = (0.0009 * rb2 - float(np.mean(0.0009 * rb2))).astype(np.float32)
    true_off = np.array([0.00025, -0.00030, 0.00018, -0.00013], dtype=np.float32)
    tz, tyy, txx = np.mgrid[0:zt, 0:ht, 0:wt].astype(np.float32)

    tiles_ri = []
    for k in range(4):
        pz, py, px = true_3d[k]
        patch = map_coordinates(vol_gt, [tz + pz, tyy + py, txx + px], order=1, mode="nearest").astype(np.float32)
        obs = patch + true_bowl[None, :, :] + true_off[k] + rng.normal(0.0, 4e-5, size=(zt, ht, wt)).astype(np.float32)
        tiles_ri.append(obs)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = stitch_tiles(
        tiles_ri,
        grid_shape=(2, 2),
        overlap=0.25,
        scan_order="auto",
        blend_mode="multiband",
        device=dev,
    )
    d = res["diagnostics"]
    assert d["modality"] == "quantitative_phase"
    assert d["vignetting_mode"].startswith("additive_polynomial")
    assert d["photometry_mode"] == "additive_per_slice"
    assert d["topology_check"]["resolved_scan_order"] == "snake"

    est3 = d["positions"]
    rel_true = true_3d - true_3d[0]
    rel_est = est3 - est3[0]
    err_z = np.abs(rel_est[:, 0] - rel_true[:, 0])
    err_xy = np.linalg.norm(rel_est[:, 1:3] - rel_true[:, 1:3], axis=1)
    assert float(np.max(err_xy)) < 0.25, f"3D RI XY 误差超标: {err_xy.max():.4f}"
    assert float(np.max(err_z)) < 0.15, f"3D RI Z 误差超标: {err_z.max():.4f}"

    out = res["outputs"]["image"]
    assert out.ndim == 3 and out.shape[0] == zt and out.dtype == np.float32
    assert float(out.min()) > 1.320
    assert abs(float(out.mean()) - 1.3330) < 0.0015


def test_brightfield_manual_flatfield_and_multiband_constant_preservation() -> None:
    """验证透射明场模态识别、手动平场校正与多频段融合的常数场无偏保持性。"""
    rng = np.random.default_rng(19)
    ht, wt = 96, 104
    by, bx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    bf_vig = np.clip(1.0 - 0.28 * (((by - 48.0) / 72.0) ** 2 + ((bx - 52.0) / 76.0) ** 2), 0.68, 1.0).astype(
        np.float32
    )
    canvas = np.full((220, 240), 215.0, dtype=np.float32)
    yy, xx = np.mgrid[0:220, 0:240].astype(np.float32)
    for _ in range(70):
        cy, cx = rng.uniform(12, 208), rng.uniform(12, 228)
        canvas -= rng.uniform(45, 115) * np.exp(-0.5 * (((yy - cy) / 3.5) ** 2 + ((xx - cx) / 3.5) ** 2))
    canvas = np.clip(canvas, 25, 240)

    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.22, scan_order="raster") + 10.0
    true_pos = nom + np.array([[0.0, 0.0], [1.6, -1.8], [-1.4, 2.1], [0.8, 0.9]])
    tiles = [
        np.clip(
            np.rint(map_coordinates(canvas, [by + py, bx + px], order=3, mode="nearest") * bf_vig), 0, 255
        ).astype(np.uint8)
        for py, px in true_pos
    ]
    res_bf = stitch_tiles(
        tiles,
        nom,
        flat_field=220.0 * bf_vig,
        blend_mode="overlap_cosine",
        device="cpu",
    )
    assert res_bf["diagnostics"]["modality"] == "brightfield"
    assert res_bf["diagnostics"]["vignetting_mode"] == "manual_multiplicative"
    est = res_bf["diagnostics"]["positions"]
    err = np.linalg.norm((est - est[0]) - (true_pos - true_pos[0]), axis=1)
    assert float(np.max(err)) < 0.20

    const_tiles = [np.full((64, 64), 1.333, dtype=np.float32) for _ in range(4)]
    res_const = stitch_tiles(
        const_tiles,
        grid_shape=(2, 2),
        overlap=0.25,
        vignetting_mode="none",
        register=False,
        equalize_exposure=False,
        blend_mode="multiband",
        device="cpu",
    )
    assert float(np.max(np.abs(res_const["outputs"]["image"] - 1.333))) < 1e-4


def test_spiral_auto_detect_and_sparse_dark_bg_overlap_vignetting() -> None:
    """验证 3x3 逆时针螺旋拓扑自动识别，以及零背景稀疏共聚焦在平坦与 2.2x 强暗角下的无偏平场求解。"""
    rng = np.random.default_rng(2026)
    ht, wt = 128, 128
    nom_sp = build_nominal_grid_positions((3, 3), (ht, wt), overlap=0.20, scan_order="spiral_ccw")
    step = int(round(ht * 0.80))
    hc, wc = 3 * step + ht + 20, 3 * step + wt + 20
    cyy, cxx = np.mgrid[0:hc, 0:wc].astype(np.float32)

    canvas = np.zeros((hc, wc), dtype=np.float32)
    for _ in range(180):
        cy, cx = rng.uniform(10, hc - 10), rng.uniform(10, wc - 10)
        sy, sx = rng.uniform(3.5, 8.0), rng.uniform(3.5, 8.0)
        canvas += rng.uniform(45.0, 110.0) * np.exp(-0.5 * (((cyy - cy) / sy) ** 2 + ((cxx - cx) / sx) ** 2))
    for _ in range(360):
        py, px = rng.uniform(8, hc - 8), rng.uniform(8, wc - 8)
        canvas += rng.uniform(60.0, 160.0) * np.exp(-0.5 * (((cyy - py) / 1.5) ** 2 + ((cxx - px) / 1.5) ** 2))

    jitter = rng.uniform(-2.0, 2.0, size=nom_sp.shape)
    jitter[0] = 0.0
    true_pos = nom_sp + 10.0 + jitter
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)

    # 场景 A：无暗角平坦共聚焦 -> 不得伪造虚假暗角
    flat_tiles = [
        np.clip(
            map_coordinates(canvas, [ty + py, tx + px], order=3, mode="nearest") + rng.normal(0.0, 0.8, size=(ht, wt)),
            0.0,
            65535.0,
        ).astype(np.float32)
        for py, px in true_pos
    ]
    res_flat = stitch_tiles(
        flat_tiles,
        grid_shape=(3, 3),
        overlap=0.20,
        scan_order="auto",
        vignetting_mode="polynomial",
        blend_mode="feather",
        device="cpu",
    )
    assert res_flat["diagnostics"]["topology_check"]["resolved_scan_order"] == "spiral_ccw"
    assert res_flat["scalars"]["registered_pairs"] >= 10
    assert res_flat["scalars"]["vignetting_peak_to_corner"] < 1.12
    est_f = res_flat["diagnostics"]["positions"]
    err_f = np.linalg.norm((est_f - est_f[0]) - (true_pos - true_pos[0]), axis=1)
    assert float(np.max(err_f)) < 0.35

    # 场景 B：同款零背景稀疏样本施加 2.2x 强暗角 -> 阶段 3.5 重叠比值恢复 RMS < 0.04
    r2 = ((ty - 63.5) / 90.0) ** 2 + ((tx - 63.5) / 90.0) ** 2
    gt_s = np.clip(1.0 - 0.52 * r2, 0.45, 1.0).astype(np.float32)
    vig_tiles = [
        np.clip(
            map_coordinates(canvas, [ty + py, tx + px], order=3, mode="nearest")
            * gt_s
            * float(rng.uniform(0.85, 1.18))
            + rng.normal(0.0, 0.8, size=(ht, wt)),
            0.0,
            65535.0,
        ).astype(np.float32)
        for py, px in true_pos
    ]
    res_vig = stitch_tiles(
        vig_tiles,
        grid_shape=(3, 3),
        overlap=0.20,
        scan_order="spiral_ccw",
        vignetting_mode="ellipsoidal",
        blend_mode="feather",
        device="cpu",
    )
    est_s = res_vig["diagnostics"]["shading"]
    rms_s = float(np.sqrt(np.mean((est_s - gt_s) ** 2)))
    assert rms_s < 0.04, f"稀疏暗背景重叠比值暗角恢复 RMS 超标: {rms_s:.4f}"


def test_extreme_edges_zero_overlap_and_large_z_drift() -> None:
    """验证 overlap=0.0 零重叠安全退化与 ±2.5 层大幅轴向 Z 漂移三维配准精度。"""
    z0_tiles = [np.full((64, 64), 1.333 + 1e-4 * k, dtype=np.float32) for k in range(4)]
    res_z0 = stitch_tiles(z0_tiles, grid_shape=(2, 2), overlap=0.0, scan_order="raster", device="cpu")
    assert res_z0["outputs"]["image"].shape == (128, 128)
    assert res_z0["scalars"]["registered_pairs"] == 0

    rng = np.random.default_rng(31415)
    zf, hc, wc = 22, 180, 180
    zz, yy, xx = np.mgrid[0:zf, 0:hc, 0:wc].astype(np.float32)
    vol = np.full((zf, hc, wc), 1.333, dtype=np.float32)
    for _ in range(70):
        cz, cy, cx = rng.uniform(3, zf - 3), rng.uniform(10, hc - 10), rng.uniform(10, wc - 10)
        vol += rng.choice([-0.002, 0.003]) * np.exp(
            -0.5 * (((zz - cz) / 1.8) ** 2 + ((yy - cy) / 4.0) ** 2 + ((xx - cx) / 4.0) ** 2)
        )
    zt, ht, wt = 14, 96, 96
    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.22, scan_order="raster")
    true_3d = np.column_stack([np.array([4.0, 6.4, 1.7, 5.1]), nom + 8.0])
    tz, ty, tx = np.mgrid[0:zt, 0:ht, 0:wt].astype(np.float32)
    tiles_z = [
        map_coordinates(vol, [tz + pz, ty + py, tx + px], order=1, mode="nearest").astype(np.float32)
        for pz, py, px in true_3d
    ]
    res_lz = stitch_tiles(tiles_z, nom, max_shift_z=5, blend_mode="feather", device="cpu")
    est_z = res_lz["diagnostics"]["positions"][:, 0]
    err_z = np.abs((est_z - est_z[0]) - (true_3d[:, 0] - true_3d[0, 0]))
    assert float(np.max(err_z)) < 0.25, f"大 Z 漂移轴向误差超标: {err_z.max():.4f}"


def test_poisson_gradient_blending_overlap_bowl_and_noise_continuity() -> None:
    """验证重叠区偶基底加性碗面、幺正傅里叶 + 能量守恒 C² 屏蔽泊松的马赫带消除与噪声方差连续性。"""
    # 1. 常数场无偏保持性
    const_tiles = [np.full((64, 64), 1.333, dtype=np.float32) for _ in range(4)]
    res_c = stitch_tiles(
        const_tiles,
        grid_shape=(2, 2),
        overlap=0.25,
        vignetting_mode="none",
        register=False,
        equalize_exposure=False,
        blend_mode="poisson",
        device="cpu",
    )
    assert float(np.max(np.abs(res_c["outputs"]["image"] - 1.333))) < 1e-4

    # 2. 强 1.2e-3 RIU 碗面 + 非对称单视野缺锥纵向晕轮斜坡
    rng = np.random.default_rng(707)
    ht, wt = 128, 128
    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="raster")
    hc, wc = 240, 240
    cyy, cxx = np.mgrid[0:hc, 0:wc].astype(np.float32)
    gt = np.full((hc, wc), 1.3330, dtype=np.float32)
    for _ in range(45):
        cy, cx = rng.uniform(12, hc - 12), rng.uniform(12, wc - 12)
        gt += rng.choice([-0.002, 0.003]) * np.exp(-0.5 * (((cyy - cy) / 4.0) ** 2 + ((cxx - cx) / 4.0) ** 2))
    gt[:100, 60:220] = 1.3330

    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    u = (ty - 63.5) / 90.0
    v = (tx - 63.5) / 90.0
    true_bowl = (0.0012 * (u * u + v * v)).astype(np.float32)
    true_bowl -= float(true_bowl.mean())
    tile0_ramp = (0.0004 * u).astype(np.float32)

    tiles = []
    for k, (py, px) in enumerate(nom):
        patch = map_coordinates(gt, [ty + py + 6.0, tx + px + 6.0], order=1, mode="nearest").astype(np.float32)
        tiles.append(patch + true_bowl + (tile0_ramp if k == 0 else 0.0))

    res_fea = stitch_tiles(tiles, nom, blend_mode="feather", device="cpu")
    res_poi = stitch_tiles(tiles, nom, blend_mode="poisson", device="cpu")

    est_bowl = res_poi["diagnostics"]["additive_background"]
    assert res_poi["diagnostics"]["vignetting_mode"] == "additive_polynomial_overlap"
    bowl_rms = float(np.sqrt(np.mean((est_bowl - true_bowl) ** 2)))
    assert bowl_rms < 1.5e-4, f"重叠区偶基底碗面 RMS 误差超标: {bowl_rms:.2e}"

    im_fea = res_fea["outputs"]["image"]
    im_poi = res_poi["outputs"]["image"]
    seam_fea = float(np.ptp(im_fea[10:70, 80:145].mean(axis=0)))
    seam_poi = float(np.ptp(im_poi[10:70, 80:145].mean(axis=0)))
    assert seam_poi < 0.65 * seam_fea, f"泊松接缝 ({seam_poi:.2e}) 未显著优于羽化 ({seam_fea:.2e})"
    assert abs(float(im_poi.mean()) - float(im_fea.mean())) < 2e-4

    # 3. 分数亚像素移位与重叠中点处高频噪声标准差连续性验证（无双线性衰减、无 0.707x 凹坑）
    rng_n = np.random.default_rng(909)
    n_tiles = [(1.3330 + rng_n.normal(0.0, 2.5e-4, size=(128, 128))).astype(np.float32) for _ in range(2)]
    pos_frac = np.array([[0.0, 0.0], [0.45, 96.45]], dtype=np.float64)
    res_n = stitch_tiles(
        n_tiles,
        pos_frac,
        vignetting_mode="none",
        register=False,
        equalize_exposure=False,
        blend_mode="poisson",
        device="cpu",
    )
    out_n = res_n["outputs"]["image"]

    def _hf_std(patch: np.ndarray) -> float:
        return float((patch[1:, :] - patch[:-1, :]).std() / np.sqrt(2.0))

    std_l = _hf_std(out_n[12:116, 20:70])
    std_m = _hf_std(out_n[12:116, 102:122])
    std_r = _hf_std(out_n[12:116, 150:200])
    assert 0.85 <= (std_r / std_l) <= 1.15, f"亚像素移位导致右视野高频噪声衰减: {std_r:.2e} vs {std_l:.2e}"
    assert 0.85 <= (std_m / std_l) <= 1.15, f"重叠中点高频噪声方差凹陷: {std_m:.2e} vs {std_l:.2e}"


def test_modality_policy_table_and_input_immutability() -> None:
    """验证显式模态策略表完整性，以及主流程就地内存优化绝不修改调用方原始输入数组。"""
    assert set(MODALITY_POLICIES) == {
        MODALITY_FLUORESCENCE,
        MODALITY_QUANTITATIVE_PHASE,
        MODALITY_BRIGHTFIELD,
    }
    assert get_modality_policy(MODALITY_FLUORESCENCE).use_log_registration is True
    assert get_modality_policy(MODALITY_QUANTITATIVE_PHASE).use_log_registration is False
    assert get_modality_policy(MODALITY_QUANTITATIVE_PHASE).default_photometry_3d == "additive_per_slice"
    assert get_modality_policy(MODALITY_BRIGHTFIELD).default_fill_mode == "median"
    with pytest.raises(ValueError):
        get_modality_policy("unknown_modality")

    # 确认 float32 输入数组传入后不会被阶段 4 就地均衡意外改写
    rng = np.random.default_rng(11)
    tiles = [(1.333 + rng.normal(0.0, 3e-4, size=(64, 64))).astype(np.float32) for _ in range(4)]
    snapshots = [t.copy() for t in tiles]
    res = stitch_tiles(tiles, grid_shape=(2, 2), overlap=0.25, blend_mode="poisson", device="cpu")
    assert res["diagnostics"]["modality"] == MODALITY_QUANTITATIVE_PHASE
    assert "定量相位" in res["diagnostics"]["modality_label"]
    for orig, snap in zip(tiles, snapshots, strict=True):
        assert np.array_equal(orig, snap)


def test_large_grid_bowl_preserves_periodic_sample_and_recovers_real_bowl() -> None:
    """验证大网格（>=12 视野）重叠验证碗面：无光学碗面的周期样本绝不被扣伤，真实高阶碗面仍能准确去除。"""
    from image_stitcher.tile_stitching import (
        apply_vignetting_correction,
        estimate_additive_bowl_from_overlaps,
    )

    ht, wt = 96, 96
    nom = build_nominal_grid_positions((3, 4), (ht, wt), overlap=0.25, scan_order="raster")
    step_y = ht * 0.75
    step_x = wt * 0.75
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)

    # 1. 构造与视野步距同周期的样本信号（无任何光学碗面）：在每块图里呈相同分布，但在重叠区完全一致
    periodic_tiles = []
    for py, px in nom:
        gy = ty + float(py)
        gx = tx + float(px)
        sig = 1.333 + 0.0012 * np.cos(2.0 * np.pi * gy / step_y) * np.cos(2.0 * np.pi * gx / step_x)
        periodic_tiles.append(sig.astype(np.float32))
    raw_ptp = float(np.ptp(periodic_tiles[0]))
    prof_no_bowl = estimate_additive_bowl_from_overlaps(periodic_tiles, nom)
    corr_tiles = [apply_vignetting_correction(t, prof_no_bowl) for t in periodic_tiles]
    corr_ptp = float(np.ptp(corr_tiles[0]))
    assert corr_ptp > 0.90 * raw_ptp, f"无光学碗面的周期样本被误扣除：{corr_ptp:.3e} vs {raw_ptp:.3e}"

    # 2. 构造带真实平底+高阶 r^4 光学碗面的 12 块大网格样本：应显著恢复碗面并压低重叠差
    rng = np.random.default_rng(77)
    canvas = (1.333 + rng.normal(0.0, 0.0004, size=(340, 420))).astype(np.float32)
    u = (ty - (ht - 1) * 0.5) / (ht * 0.5)
    v = (tx - (wt - 1) * 0.5) / (wt * 0.5)
    r2 = u * u + v * v
    true_bowl = (0.0035 * (r2 * r2)).astype(np.float32)
    true_bowl -= float(np.mean(true_bowl))
    bowl_tiles = [
        (map_coordinates(canvas, [ty + py, tx + px], order=1, mode="nearest") + true_bowl).astype(np.float32)
        for py, px in nom
    ]
    prof_bowl = estimate_additive_bowl_from_overlaps(bowl_tiles, nom)
    bowl_err = float(np.sqrt(np.mean((prof_bowl.additive_background - true_bowl) ** 2)))
    assert bowl_err < 0.35 * float(np.std(true_bowl)), f"大网格真实高阶碗面恢复误差过大: {bowl_err:.3e}"

    # 3. 窄重叠（12%）平底+陡峭边缘卷曲 ODT 碗面：不得退化为向视野中心严重过冲的纯二次抛物线
    hn, wn = 160, 160
    nom_narrow = build_nominal_grid_positions((4, 4), (hn, wn), overlap=0.12, scan_order="raster")
    ny, nx = np.mgrid[0:hn, 0:wn].astype(np.float32)
    un = (ny - (hn - 1) * 0.5) / (hn * 0.5)
    vn = (nx - (wn - 1) * 0.5) / (wn * 0.5)
    canvas_big = (1.333 + rng.normal(0.0, 0.00025, size=(660, 660))).astype(np.float32)
    edge_dist = np.maximum(np.abs(un), np.abs(vn))
    rim_bowl = (0.0018 * np.clip((edge_dist - 0.78) / 0.22, 0.0, 1.0) ** 2).astype(np.float32)
    rim_bowl -= float(np.mean(rim_bowl))
    narrow_tiles = [
        (map_coordinates(canvas_big, [ny + py, nx + px], order=1, mode="nearest") + rim_bowl).astype(np.float32)
        for py, px in nom_narrow
    ]
    prof_rim = estimate_additive_bowl_from_overlaps(narrow_tiles, nom_narrow)
    assert prof_rim.mode == "additive_centrosymmetric_median_calibrated"
    assert float(np.ptp(prof_rim.additive_background)) < 2.0 * float(np.ptp(rim_bowl))


def test_linear_tilt_rejects_monotonic_exposure_drift_and_recovers_real_tilt() -> None:
    """验证重叠与块内双不变量线性斜坡估计：拒绝曝光漂移假斜坡，同时恢复真实灯源倾斜。"""
    from image_stitcher.tile_stitching import estimate_vignetting_from_overlaps

    rng = np.random.default_rng(123)
    ht, wt = 96, 96
    nom = build_nominal_grid_positions((3, 4), (ht, wt), overlap=0.25, scan_order="raster") + 4.0
    canvas = _make_biological_canvas(300, 380, seed=321) + 120.0
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)

    # 场景 A：完全平坦的光场 + 按列系统递增的曝光漂移（绝不能伪造出左右倾斜暗角）
    drift_tiles = []
    for k, (py, px) in enumerate(nom):
        col = k % 4
        exp_factor = float(np.exp(0.14 * (col - 1.5)))
        patch = map_coordinates(canvas, [ty + py, tx + px], order=1, mode="nearest") * exp_factor
        drift_tiles.append(patch.astype(np.float32))
    prof_drift = estimate_vignetting_from_overlaps(
        drift_tiles, nom, dark_offset=0.0, mode="polynomial", include_linear_tilt=True
    )
    assert prof_drift.peak_to_corner < 1.06, f"平坦光场+曝光漂移误生虚假暗角: p2c={prof_drift.peak_to_corner:.3f}"
    assert abs(prof_drift.diagnostics["linear_tilt_uv"][1]) < 0.025

    # 场景 B：真实水平灯源倾斜 exp(0.15 * v) + 宏观纵向样本亮度梯度（应只恢复真实水平倾斜，拒绝纵向样本梯度）
    yy_full, _ = np.mgrid[0:300, 0:380].astype(np.float32)
    grad_canvas = canvas * np.exp(-0.35 * (yy_full / 300.0 - 0.5))
    rad = float(np.hypot(0.5 * (ht - 1), 0.5 * (wt - 1)))
    fv = (tx - 0.5 * (wt - 1)) / rad
    true_tilt = np.exp(0.16 * fv).astype(np.float32)
    tilt_tiles = [
        (
            map_coordinates(grad_canvas, [ty + py, tx + px], order=1, mode="nearest")
            * true_tilt
            * float(np.exp(rng.uniform(-0.03, 0.03)))
        ).astype(np.float32)
        for py, px in nom
    ]
    prof_tilt = estimate_vignetting_from_overlaps(
        tilt_tiles, nom, dark_offset=0.0, mode="polynomial", include_linear_tilt=True
    )
    cu_est, cv_est = prof_tilt.diagnostics["linear_tilt_uv"]
    assert cv_est > 0.09, f"未能恢复真实水平灯源斜坡: cv_est={cv_est:.4f}"
    assert abs(cu_est) < 0.035, f"受宏观纵向样本梯度污染: cu_est={cu_est:.4f}"


def test_poisson_eigenvalue_precision_on_16384px_and_float32_brightfield() -> None:
    """验证超宽 16384 px 泊松特征值无 float32 相消畸变，以及归一化 float32 明场正确判别。"""
    from image_stitcher.tile_stitching import detect_imaging_modality
    from image_stitcher.tile_stitching.seam_blending import _build_poisson_dct_plan, _solve_screened_poisson_2d

    h, w = 8, 16384
    screen_len = 0.55 * w
    plan = _build_poisson_dct_plan(h, w, screen_len, torch.device("cpu"))
    expected_eig1 = 4.0 * float(np.sin(0.5 * np.pi / w) ** 2)
    actual_eig1 = float(plan.denom[0, 1].item()) - plan.lam
    assert abs(actual_eig1 - expected_eig1) / expected_eig1 < 1e-4

    # 对最低频余弦波做闭式泊松求解：幅值应严格守恒（误差 < 0.1%，原公式会偏高 +7.56%）
    x = np.arange(w, dtype=np.float64)
    u_true = np.broadcast_to(np.cos(np.pi * (x + 0.5) / w)[None, :], (h, w)).astype(np.float32)
    u_t = torch.from_numpy(u_true).unsqueeze(0)
    gy = u_t[:, 1:, :] - u_t[:, :-1, :]
    gx = u_t[:, :, 1:] - u_t[:, :, :-1]
    u_solved = _solve_screened_poisson_2d(gy, gx, torch.zeros_like(u_t), screen_len_px=screen_len, plan=plan)[0]
    amp_ratio = float(u_solved[0, 0].item() / (expected_eig1 / (expected_eig1 + plan.lam)))
    assert abs(amp_ratio - 1.0) < 1e-3, f"超宽泊松最低频幅值畸变: ratio={amp_ratio:.5f}"

    # 归一化 [0, 1] float32 明场（高亮底 + 暗吸收样本）必须识别为 brightfield 而非 quantitative_phase
    rng = np.random.default_rng(19)
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    bf_f32 = np.full((96, 96), 0.86, dtype=np.float32)
    for _ in range(25):
        cy, cx = rng.uniform(8, 88), rng.uniform(8, 88)
        bf_f32 -= rng.uniform(0.18, 0.45) * np.exp(-0.5 * (((yy - cy) / 3.0) ** 2 + ((xx - cx) / 3.0) ** 2))
    bf_f32 = np.clip(bf_f32, 0.05, 0.98)
    mod_f32, _ = detect_imaging_modality([bf_f32, bf_f32])
    mod_u16, _ = detect_imaging_modality([np.rint(bf_f32 * 65535.0).astype(np.uint16)] * 2)
    assert mod_f32 == MODALITY_BRIGHTFIELD
    assert mod_u16 == MODALITY_BRIGHTFIELD

    # 真实 3D PGT / ODT 围绕水折射率 1.333 的窄幅缺锥暗晕（lower_tail > 1.6 * upper_tail 但相对跌落 < 1%）
    # 无论原始 float32 还是 (RI-1)*65535 量化 uint16，都必须识别为 quantitative_phase 而非明场
    ri_tile = np.full((96, 96), 1.3330, dtype=np.float32) + rng.normal(0.0, 0.0008, size=(96, 96)).astype(np.float32)
    ri_tile[10:25, 10:25] -= 0.0055  # 模拟 <0.5% 的 ODT 缺锥暗晕（强负偏态但非吸光明场）
    ri_tile[50:60, 50:60] += 0.0028
    mod_ri_f32, _ = detect_imaging_modality([ri_tile, ri_tile])
    ri_u16 = np.clip(np.rint((ri_tile - 1.0) * 65535.0), 0, 65535).astype(np.uint16)
    mod_ri_u16, _ = detect_imaging_modality([ri_u16, ri_u16])
    assert mod_ri_f32 == MODALITY_QUANTITATIVE_PHASE
    assert mod_ri_u16 == MODALITY_QUANTITATIVE_PHASE


def test_scan_order_auto_rechecks_full_res_when_downsampled_scores_tie() -> None:
    """验证细纹理在降采样打平时，resolve_auto_scan_order 自动触发全分辨率复核选出正确蛇形顺序。"""
    from image_stitcher.tile_stitching import resolve_auto_scan_order

    ht, wt = 512, 512
    # 构造每个 4x4 像元严格零均值的随机高频微纹理：4 倍 AREA 降采样到 128x128 后全部抵消为常数（粗评打平为 0），
    # 但在 512x512 原分辨率上具备极强唯一互相关，验证自动全分辨率复核能准确识别 snake。
    rng = np.random.default_rng(88)
    step = int(ht * 0.75)
    ch, cw = ht + step, wt + step
    blocks = rng.normal(0.0, 22.0, size=(ch // 4, cw // 4, 4, 4)).astype(np.float32)
    blocks -= blocks.mean(axis=(2, 3), keepdims=True)
    fine = blocks.transpose(0, 2, 1, 3).reshape(ch, cw)
    canvas = np.clip(120.0 + fine, 10.0, 240.0).astype(np.float32)

    snake_pos = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="snake")
    tiles = [canvas[int(py) : int(py) + ht, int(px) : int(px) + wt].copy() for py, px in snake_pos]

    order, _, info = resolve_auto_scan_order(
        tiles,
        (2, 2),
        (ht, wt),
        overlap=0.25,
        step_hw=None,
        modality=MODALITY_FLUORESCENCE,
        max_shift_px=16.0,
        device="cpu",
        max_eval_dim=128,
    )
    assert info["full_res_rechecked"] is True
    assert order == "snake", f"全分辨率复核未能选出正确蛇形拓扑: {info}"


def _make_dpc_boundary_wrap_error(h: int, w: int, amp_y: float, amp_x: float, na_frac: float = 0.44) -> np.ndarray:
    """按精确 2D 周期 FFT DPC/Riesz 逆滤波公式生成由对边阶跃引起的边界卷绕误差场。"""
    yy = np.arange(h, dtype=np.float64)[:, None]
    xx = np.arange(w, dtype=np.float64)[None, :]
    fx = amp_y * (1.0 + 0.6 * np.cos(2.0 * np.pi * xx[0] / w) - 0.35 * np.sin(4.0 * np.pi * xx[0] / w))
    fy = amp_x * (1.0 - 0.5 * np.cos(2.0 * np.pi * yy[:, 0] / h) + 0.3 * np.sin(2.0 * np.pi * yy[:, 0] / h))
    dy_jump = ((yy + 0.5) / h - 0.5) * fx[None, :]
    dx_jump = fy[:, None] * ((xx + 0.5) / w - 0.5)

    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    kr = np.sqrt(ky * ky + kx * kx)
    na = (kr < na_frac).astype(np.float64)
    hy_inv = np.where(kr > 0.0, 1j * ky / np.maximum(kr, 1e-12), 0.0) * na
    hx_inv = np.where(kr > 0.0, 1j * kx / np.maximum(kr, 1e-12), 0.0) * na
    err = np.fft.irfft2(hy_inv * np.fft.rfft2(dy_jump) + hx_inv * np.fft.rfft2(dx_jump), s=(h, w))
    return err.astype(np.float32)


def test_periodic_riesz_dewrap_exact_recovery_and_rectangular_isotropy() -> None:
    """验证 2D Riesz 边界去卷绕在方/矩形视野上精确抵消周期卷绕误差、严守均值且 CPU/CUDA 一致。"""
    from image_stitcher.tile_stitching import PeriodicRieszDewrapPlan

    for h, w in [(256, 256), (192, 288)]:
        err_tb = _make_dpc_boundary_wrap_error(h, w, amp_y=0.008, amp_x=0.0)
        err_both = _make_dpc_boundary_wrap_error(h, w, amp_y=0.008, amp_x=-0.005)
        plane = np.float32(1.333) + err_both

        plan_cpu = PeriodicRieszDewrapPlan(h, w, device="cpu")
        clean_tb = plan_cpu.dewrap_plane(np.float32(1.333) + err_tb)
        clean_both = plan_cpu.dewrap_plane(plane)

        raw_rms_tb = float(np.std(err_tb[16:-16, 16:-16]))
        res_rms_tb = float(np.std((clean_tb - 1.333)[16:-16, 16:-16]))
        assert res_rms_tb < 0.12 * raw_rms_tb, f"({h},{w}) 单轴卷绕误差未充分抵消: {raw_rms_tb:.4e} -> {res_rms_tb:.4e}"

        raw_rms_both = float(np.std(err_both[16:-16, 16:-16]))
        res_rms_both = float(np.std((clean_both - 1.333)[16:-16, 16:-16]))
        assert res_rms_both < 0.15 * raw_rms_both, (
            f"({h},{w}) 双轴卷绕误差未充分抵消: {raw_rms_both:.4e} -> {res_rms_both:.4e}"
        )
        assert abs(float(np.mean(clean_both)) - float(np.mean(plane))) < 1e-6

        if torch.cuda.is_available():
            plan_gpu = PeriodicRieszDewrapPlan(h, w, device="cuda")
            clean_gpu = plan_gpu.dewrap_plane(plane)
            np.testing.assert_allclose(clean_gpu, clean_both, atol=2e-6, rtol=0.0)


def test_periodic_riesz_dewrap_rejects_smooth_periodic_ramp_and_quadratic_bowl() -> None:
    """验证门控 1 严格拒识周期余弦、线性坡度、光滑二次光学碗面与已预裁边图块，且强行调用也几乎零损伤。"""
    from image_stitcher.tile_stitching import PeriodicRieszDewrapPlan, detect_periodic_riesz_boundary_artifact

    n = 256
    yy = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)[:, None]
    xx = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)[None, :]
    cos_plane = (1.333 + 0.002 * np.cos(yy) * np.cos(xx)).astype(np.float32)

    u = np.linspace(-1.0, 1.0, n)[:, None]
    v = np.linspace(-1.0, 1.0, n)[None, :]
    ramp_plane = (1.333 + 0.003 * u - 0.002 * v).astype(np.float32)
    r2_bowl = (1.333 + 0.0025 * (u * u + v * v)).astype(np.float32)

    wrap_full = (1.333 + _make_dpc_boundary_wrap_error(n, n, amp_y=0.008, amp_x=-0.006)).astype(np.float32)
    wrap_precrop = wrap_full[24:-24, 24:-24].copy()

    hit_wrap, info_wrap = detect_periodic_riesz_boundary_artifact([wrap_full, wrap_full])
    assert hit_wrap is True, f"真实周期 Riesz 边界脉冲应被检出: {info_wrap}"

    for label, sample in [
        ("periodic_cos", cos_plane),
        ("linear_ramp", ramp_plane),
        ("r2_bowl", r2_bowl),
        ("precrop_wrap", wrap_precrop),
    ]:
        hit, info = detect_periodic_riesz_boundary_artifact([sample, sample])
        assert hit is False, f"{label} 不应触发周期 Riesz 边界门控: {info}"

    # 即使强行执行去卷绕，光滑周期余弦（n=256 时 >98%，n=1920 时 >99.99%）与宏观线性坡度也必须严格保真
    plan = PeriodicRieszDewrapPlan(n, n, device="cpu")
    cos_out = plan.dewrap_plane(cos_plane)
    assert float(np.ptp(cos_out)) / float(np.ptp(cos_plane)) > 0.98
    ramp_out = plan.dewrap_plane(ramp_plane)
    assert float(np.max(np.abs(ramp_out - ramp_plane))) < 5e-6


def test_periodic_riesz_dewrap_pipeline_and_streaming_parity(tmp_path) -> None:
    """验证 2D/3D 内存路径与磁盘流式路径均自动触发周期 Riesz 去卷绕、不改写原数组且结果一致。"""
    import tifffile

    from image_stitcher.tile_stitching import run_streaming_3d_stitching, run_tile_stitching

    rng = np.random.default_rng(123)
    ht_raw, wt_raw, crop, step = 192, 192, 16, 128
    z_dim = 5
    ch = ht_raw + step
    cw = wt_raw + step
    gy, gx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    base_2d = (
        1.3330
        + 0.0015 * np.exp(-(((gy - 160.0) / 48.0) ** 2 + ((gx - 150.0) / 52.0) ** 2))
        + 0.0005 * np.sin(gy * 0.14) * np.cos(gx * 0.12)
    ).astype(np.float32)

    # 给 4 个视野注入正负各异的强周期 FFT Riesz 边界卷绕误差（模拟厚组织 DRG 各块反号暗框）
    amps = [(0.014, 0.009), (-0.012, 0.011), (-0.010, -0.013), (0.013, -0.008)]
    raw_pos = np.array([[0.0, 0.0], [0.0, float(step)], [float(step), 0.0], [float(step), float(step)]])
    tiles_3d: list[np.ndarray] = []
    snapshots: list[np.ndarray] = []
    tif_paths = []
    for k, ((py, px), (ay, ax)) in enumerate(zip(raw_pos, amps, strict=True)):
        err_k = _make_dpc_boundary_wrap_error(ht_raw, wt_raw, amp_y=ay, amp_x=ax)
        patch = base_2d[int(py) : int(py) + ht_raw, int(px) : int(px) + wt_raw]
        vol = np.stack(
            [
                (patch + err_k * (1.0 + 0.05 * z) + rng.normal(0.0, 4e-5, (ht_raw, wt_raw))).astype(np.float32)
                for z in range(z_dim)
            ],
            axis=0,
        )
        tiles_3d.append(vol)
        snapshots.append(vol.copy())
        p = tmp_path / f"pgt_tile_{k}.tif"
        tifffile.imwrite(str(p), vol, photometric="minisblack", metadata={"axes": "ZYX"})
        tif_paths.append(p)

    # 内存路径（显式精确坐标，开启裁边）
    res_mem = run_tile_stitching(
        tiles_3d,
        positions=raw_pos,
        modality=MODALITY_QUANTITATIVE_PHASE,
        border_crop_px=crop,
        register=False,
        align_z=False,
        photometry_mode="additive",
        blend_mode="overlap_cosine",
        crop_to_valid=True,
        device="cpu",
    )
    # 严禁就地篡改调用方原始数组
    for orig, snap in zip(tiles_3d, snapshots, strict=True):
        np.testing.assert_array_equal(orig, snap)

    diag_mem = res_mem["diagnostics"]["periodic_riesz_dewrap"]
    assert diag_mem["enabled"] is True, f"内存路径未触发周期 Riesz 去卷绕: {diag_mem}"
    assert diag_mem["overlap_lf_rms_after"] < 0.25 * diag_mem["overlap_lf_rms_before"]

    # 流式 3D 路径应给出一致的去卷绕判定与像素结果
    out_tif = tmp_path / "stitched_stream.tif"
    res_str = run_streaming_3d_stitching(
        tif_paths,
        out_tif,
        positions=raw_pos,
        modality=MODALITY_QUANTITATIVE_PHASE,
        border_crop_px=crop,
        register=False,
        align_z=False,
        photometry_mode="additive",
        blend_mode="overlap_cosine",
        crop_to_valid=True,
        device="cpu",
    )
    diag_str = res_str["diagnostics"]["periodic_riesz_dewrap"]
    assert diag_str["enabled"] is True, f"流式路径未触发周期 Riesz 去卷绕: {diag_str}"
    vol_mem = res_mem["outputs"]["image"]
    vol_str = tifffile.imread(str(out_tif))
    assert vol_mem.shape == vol_str.shape
    np.testing.assert_allclose(vol_str, vol_mem, atol=2e-5, rtol=0.0)

    # 对比真值拼图：去卷绕后显著优于关闭去卷绕（vignetting_mode="none"）
    res_off = run_tile_stitching(
        tiles_3d,
        positions=raw_pos,
        modality=MODALITY_QUANTITATIVE_PHASE,
        border_crop_px=crop,
        vignetting_mode="none",
        register=False,
        align_z=False,
        photometry_mode="additive",
        blend_mode="overlap_cosine",
        crop_to_valid=True,
        device="cpu",
    )
    gt_crop = base_2d[crop : crop + vol_mem.shape[1], crop : crop + vol_mem.shape[2]]
    rmse_on = float(np.std(vol_mem[1] - gt_crop))
    rmse_off = float(np.std(res_off["outputs"]["image"][1] - gt_crop))
    assert rmse_on < 0.35 * rmse_off, f"去卷绕后相对真值 RMSE 未显著下降: off={rmse_off:.4e}, on={rmse_on:.4e}"


def test_codex_repro_a_and_b_bowl_identifiability_guards() -> None:
    """[P1-A/B 回归] 复现 Codex A（11% 窄重叠二次碗面回退）与 B（周期==步距+亚像素漂移误扣），两者均须输出零碗面。"""
    from image_stitcher.tile_stitching import estimate_additive_bowl_from_overlaps, run_tile_stitching

    opts = dict(modality=MODALITY_QUANTITATIVE_PHASE, device="cpu", blend_mode="feather", equalize_exposure=False)

    # A: 5×5，原块 232×332，裁边 16 px（~11% 重叠），无真实碗面；旧版会以 0.614% 收益回退扣除 0.992 mRIU 二次碗面
    pos_a = np.array([(178 * r, 267 * c) for r in range(5) for c in range(5)], dtype=float)
    yy, xx = np.mgrid[:944, :1400]
    world = 1.333 + 0.00085 * np.sin(0.14 * yy) * np.cos(0.12 * xx)
    world += 0.00255 * np.exp(-(((yy - 0.45 * 944) / (0.23 * 944)) ** 2) - (((xx - 0.55 * 1400) / (0.20 * 1400)) ** 2))
    rng = np.random.default_rng(5)
    tiles_a = []
    for y, x in pos_a.astype(int):
        ay, ax = 0.0935 * rng.uniform(0.55, 1.2, 2) * rng.choice([-1.0, 1.0], 2)
        err_a = _make_dpc_boundary_wrap_error(232, 332, ay, ax, 0.35)
        tiles_a.append(world[y : y + 232, x : x + 332].astype(np.float32) + err_a)
    diag_a = run_tile_stitching(tiles_a, positions=pos_a, border_crop_px=16, register=False, align_z=False, **opts)[
        "diagnostics"
    ]
    assert diag_a["periodic_riesz_dewrap"]["enabled"] is True
    assert diag_a["periodic_riesz_dewrap"]["overlap_lf_huber_ratio"] < 0.05
    assert float(diag_a["vignetting"]["bowl_ptp"]) == 0.0, (
        f"窄重叠无真碗面样本不应回退扣除二次碗面: ptp={1000 * diag_a['vignetting']['bowl_ptp']:.3f} mRIU"
    )

    # 对照：窄重叠下存在**真实强二次光学碗面**（~2.0 mRIU）时仍应准确检出并恢复
    u = np.linspace(-1.0, 1.0, 200, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, 300, dtype=np.float32)[None, :]
    true_bowl = (0.0012 * (u * u + v * v)).astype(np.float32)
    true_bowl -= float(np.mean(true_bowl))
    pos_r = np.array([(176 * r, 264 * c) for r in range(3) for c in range(3)], dtype=float)
    tiles_r = [world[int(y) : int(y) + 200, int(x) : int(x) + 300].astype(np.float32) + true_bowl for y, x in pos_r]
    prof_r = estimate_additive_bowl_from_overlaps(tiles_r, pos_r, modality=MODALITY_QUANTITATIVE_PHASE)
    assert float(np.ptp(prof_r.additive_background)) > 0.70 * float(np.ptp(true_bowl))

    # B: 3×4，视野 96×96，周期 == 步距 == 72 px，register=True 引入亚像素偏差；旧版误扣 1.210 mRIU
    y_b, x_b = np.mgrid[:96, :96].astype(np.float64)
    p = 2.0 * np.pi / 72.0
    mod_b = np.cos(p * y_b + 1.1) * np.cos(p * x_b + 1.1) + 0.3 * np.cos(2.0 * p * x_b + 1.1)
    tile_b = (1.333 + 0.00122 * mod_b).astype(np.float32)
    pos_b = np.array([(72 * r, 72 * c) for r in range(3) for c in range(4)], dtype=float)
    tiles_b = [tile_b.copy() for _ in pos_b]
    res_b = run_tile_stitching(tiles_b, positions=pos_b, register=True, **opts)
    diag_b = res_b["diagnostics"]
    assert float(diag_b["vignetting"]["bowl_ptp"]) == 0.0, (
        f"周期==步距样本在亚像素偏差下被误扣碗面: ptp={1000 * diag_b['vignetting']['bowl_ptp']:.3f} mRIU"
    )
    assert float(np.ptp(res_b["outputs"]["image"])) > 0.90 * float(np.ptp(tile_b))


def test_periodic_riesz_per_axis_gate_one_sided_rejection_and_11px_overlap() -> None:
    """[P1/P2 回归] 逐轴独立门控保护真实左边界细丝、拒识单侧边脉冲，并支持 96 px 视野 11 px 重叠验证。"""
    from image_stitcher.tile_stitching import (
        detect_periodic_riesz_boundary_artifact,
        evaluate_and_build_periodic_riesz_plan,
    )

    h, w, step = 192, 192, 144
    pos = np.array([[0.0, 0.0], [0.0, float(step)], [float(step), 0.0], [float(step), float(step)]], dtype=float)
    yy, xx = np.mgrid[: h + step, : w + step].astype(np.float32)
    world = (1.333 + 0.0003 * np.sin(0.11 * yy) * np.cos(0.13 * xx)).astype(np.float32)
    # 在整幅画布最左外边界（未重叠区 x=0..2）放一条真实 4.0 mRIU 细丝
    world[:, 0] += 0.0040
    world[:, 1] += 0.0025

    # 仅注入上下（TB）周期卷绕误差，绝不注入左右（LR）卷绕
    amps_y = [0.014, -0.013, -0.011, 0.012]
    tiles = [
        (
            world[int(py) : int(py) + h, int(px) : int(px) + w]
            + _make_dpc_boundary_wrap_error(h, w, amp_y=ay, amp_x=0.0)
        ).astype(np.float32)
        for (py, px), ay in zip(pos, amps_y, strict=True)
    ]
    plan, cleaned, diag = evaluate_and_build_periodic_riesz_plan(tiles, pos, border_crop_px=0, device="cpu")
    assert plan is not None and cleaned is not None
    assert diag["active_axes_tb_lr"] == [True, False], f"单轴 TB 卷绕误启用了 LR 轴: {diag}"
    # 验证最左外边界真实细丝（相对真值 4.0 mRIU）峰值未被削弱（旧版由 4.00 降至 1.78 mRIU）
    true_fil = float(np.median(world[32 : h - 32, 0] - 1.333))
    clean_fil = float(np.median(cleaned[0][32:-32, 0] - 1.333))
    assert clean_fil > 0.90 * true_fil, (
        f"左边界真实细丝被误削弱: true={true_fil * 1000:.2f} -> {clean_fil * 1000:.2f} mRIU"
    )

    # 单侧脉冲（仅 y=0 处非零，y=H-1 干净）必须被双侧同号门控 1 拒绝
    one_sided = np.full((192, 192), 1.333, dtype=np.float32)
    one_sided[0, :] += 0.010
    one_sided[1, :] += 0.004
    hit_one, info_one = detect_periodic_riesz_boundary_artifact([one_sided, one_sided])
    assert hit_one is False, f"单侧脉冲不应通过门控 1: {info_one}"

    # 96×96 图块 + 11 px 重叠（step=85）：门控 2 不得判为 no_overlaps
    pos_96 = np.array([[0.0, 0.0], [0.0, 85.0], [85.0, 0.0], [85.0, 85.0]], dtype=float)
    tiles_96 = [
        (1.333 + _make_dpc_boundary_wrap_error(96, 96, amp_y=0.015 * s, amp_x=-0.012 * s)).astype(np.float32)
        for s in (1.0, -1.0, -0.8, 1.1)
    ]
    _, _, diag_96 = evaluate_and_build_periodic_riesz_plan(tiles_96, pos_96, border_crop_px=0, device="cpu")
    assert diag_96.get("overlap_pairs", 0) >= 2
    assert diag_96["enabled"] is True


def test_periodic_riesz_per_z_slice_alternating_clean_outer_and_sparse_parity(tmp_path) -> None:
    """[P1 回归] 逐 Z 层门控：反号卷绕不抵消、干净端层零修改、24 层局部卷绕内存与流式判定一致。"""
    import tifffile

    from image_stitcher.tile_stitching import run_streaming_3d_stitching, run_tile_stitching

    h, w, step, crop = 128, 128, 96, 8
    pos = np.array([[0.0, 0.0], [0.0, float(step)], [float(step), 0.0], [float(step), float(step)]], dtype=float)
    yy, xx = np.mgrid[: h + step, : w + step].astype(np.float32)
    base_2d = (1.333 + 0.0004 * np.sin(0.15 * yy) * np.cos(0.13 * xx)).astype(np.float32)
    base_errs = [
        _make_dpc_boundary_wrap_error(h, w, amp_y=ay, amp_x=ax)
        for ay, ax in [(0.012, 0.010), (-0.011, 0.009), (-0.010, -0.012), (0.013, -0.008)]
    ]

    def _run_both(tag: str, z_scales: list[float]) -> tuple[dict, dict, np.ndarray, np.ndarray, list[np.ndarray]]:
        d = tmp_path / tag
        d.mkdir()
        vols: list[np.ndarray] = []
        paths = []
        for k, (py, px) in enumerate(pos.astype(int)):
            patch = base_2d[py : py + h, px : px + w]
            vol = np.stack([(patch + sc * base_errs[k]).astype(np.float32) for sc in z_scales], axis=0)
            vols.append(vol)
            p = d / f"t_{k}.tif"
            tifffile.imwrite(str(p), vol, photometric="minisblack", metadata={"axes": "ZYX"})
            paths.append(p)
        common = dict(
            positions=pos,
            modality=MODALITY_QUANTITATIVE_PHASE,
            border_crop_px=crop,
            register=False,
            align_z=False,
            equalize_exposure=False,
            blend_mode="feather",
            crop_to_valid=False,
            device="cpu",
        )
        rm = run_tile_stitching(vols, **common)
        out_p = d / "stream.tif"
        rs = run_streaming_3d_stitching(paths, out_p, **common)
        return rm["diagnostics"], rs["diagnostics"], rm["outputs"]["image"], tifffile.imread(str(out_p)), vols

    # (a) 反号卷绕 [-1, 1, -2, 2, 0]（Z 均值严格为 0）：两条路径都必须启用 0..3 层、跳过第 4 层
    dm_a, ds_a, vm_a, vs_a, _ = _run_both("alt", [-1.0, 1.0, -2.0, 2.0, 0.0])
    assert dm_a["periodic_riesz_dewrap"]["enabled_z_ranges"] == [[0, 3]]
    assert ds_a["periodic_riesz_dewrap"]["enabled_z_ranges"] == [[0, 3]]
    np.testing.assert_allclose(vs_a, vm_a, atol=2e-5, rtol=0.0)

    # (b) 中间 5 层有卷绕、首尾层干净：两条路径首尾层必须保持零修改
    dm_b, ds_b, vm_b, vs_b, vols_b = _run_both("outer_clean", [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    assert dm_b["periodic_riesz_dewrap"]["enabled_z_ranges"] == [[1, 5]]
    assert ds_b["periodic_riesz_dewrap"]["enabled_z_ranges"] == [[1, 5]]
    ref_clean = run_tile_stitching(
        vols_b,
        positions=pos,
        modality=MODALITY_QUANTITATIVE_PHASE,
        border_crop_px=crop,
        vignetting_mode="none",
        register=False,
        align_z=False,
        equalize_exposure=False,
        blend_mode="feather",
        crop_to_valid=False,
        device="cpu",
    )["outputs"]["image"]
    np.testing.assert_allclose(vm_b[0], ref_clean[0], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(vm_b[-1], ref_clean[-1], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(vs_b[0], ref_clean[0], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(vs_b[-1], ref_clean[-1], atol=1e-6, rtol=0.0)

    # (c) 24 层仅 Z=3 存在卷绕：内存与流式路径必须同样仅在第 3 层启用
    scales_24 = [0.0] * 24
    scales_24[3] = 1.5
    dm_c, ds_c, _, _, _ = _run_both("sparse24", scales_24)
    assert dm_c["periodic_riesz_dewrap"]["enabled_z_ranges"] == [[3, 3]]
    assert ds_c["periodic_riesz_dewrap"]["enabled_z_ranges"] == [[3, 3]]


def test_z_boundary_no_zero_pixels_and_cross_engine_parity_all_modes(tmp_path) -> None:
    """[P1 回归] ΔZ=2、ΔX=48.49 恒值双视野：overlap_cosine/multiband/poisson 首末层零归零像元且跨引擎一致。"""
    import tifffile

    from image_stitcher.tile_stitching import run_streaming_3d_stitching, run_tile_stitching

    vol0 = np.full((5, 96, 96), 100.0, dtype=np.float32)
    vol1 = np.full((5, 96, 96), 900.0, dtype=np.float32)
    p0 = tmp_path / "c0.tif"
    p1 = tmp_path / "c1.tif"
    tifffile.imwrite(str(p0), vol0, photometric="minisblack", metadata={"axes": "ZYX"})
    tifffile.imwrite(str(p1), vol1, photometric="minisblack", metadata={"axes": "ZYX"})

    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 48.49]], dtype=np.float64)
    for mode in ("overlap_cosine", "multiband", "poisson"):
        common = dict(
            positions=pos,
            modality="brightfield",
            vignetting_mode="none",
            photometry_mode="none",
            equalize_exposure=False,
            register=False,
            align_z=True,
            blend_mode=mode,
            fill_mode="zero",
            crop_to_valid=False,
            device="cpu",
        )
        vol_mem = run_tile_stitching([vol0, vol1], **common)["outputs"]["image"]
        out_p = tmp_path / f"st_{mode}.tif"
        run_streaming_3d_stitching([p0, p1], out_p, **common)
        vol_str = tifffile.imread(str(out_p))

        assert vol_mem.shape == vol_str.shape
        # 首末层不得出现因 1e-3 * 1e-4 <= 1e-7 除法阈值导致的 0 像元（旧版出现 96 / 78 个零像元）
        assert int(np.count_nonzero(vol_mem[0] <= 1.0)) == 0, f"{mode} mem z=0 出现归零像元"
        assert int(np.count_nonzero(vol_mem[-1] <= 1.0)) == 0, f"{mode} mem z=-1 出现归零像元"
        assert int(np.count_nonzero(vol_str[0] <= 1.0)) == 0, f"{mode} stream z=0 出现归零像元"
        assert int(np.count_nonzero(vol_str[-1] <= 1.0)) == 0, f"{mode} stream z=-1 出现归零像元"

        # 内存与流式引擎对 Z 有效性权重（1.0 vs 1e-3）必须完全一致（旧版泊松首层 501.7 vs 320.7）
        np.testing.assert_allclose(vol_str, vol_mem, atol=0.1, rtol=0.0)
        # z=0 时 tile 1 越界（z_src=-1），重叠区应以在界内的 tile 0（100.0）为主
        assert float(np.mean(vol_mem[0, 24:72, 56:88])) < 350.0


def test_modality_low_contrast_brightfield_and_ri_encoding_invariance() -> None:
    """[P1 回归] 4.9% 低对比度明场（float32/uint16）判为明场；3.5% 下尾 RI 及其 (RI-1)*65535 编码均判为定量相位。"""
    from image_stitcher.tile_stitching import MODALITY_BRIGHTFIELD, detect_imaging_modality

    # 1. 4.9% 低对比度明场（float32 [0,1] 与 uint16）
    bf_f32 = np.full((100, 100), 0.80, dtype=np.float32)
    bf_f32[:10, :20] = 0.80 * (1.0 - 0.049)  # 2% 像素构成 4.9% 暗下尾，无亮上尾
    m_f32, s_f32 = detect_imaging_modality([bf_f32])
    assert m_f32 == MODALITY_BRIGHTFIELD, f"4.9% float32 明场误判: {m_f32}, {s_f32}"
    assert s_f32["confidence"] == "low"

    bf_u16 = np.rint(bf_f32 * 50000.0).astype(np.uint16)
    m_u16, s_u16 = detect_imaging_modality([bf_u16])
    assert m_u16 == MODALITY_BRIGHTFIELD, f"4.9% uint16 明场误判: {m_u16}, {s_u16}"
    assert s_u16["confidence"] == "low"

    # 2. 同一物理 RI 样本（3.5% 浮点下尾 + 双侧上下尾），经 (RI - 1.0) * 65535 量化前后必须同判 quantitative_phase
    ri_f32 = np.full((100, 100), 1.333, dtype=np.float32)
    ri_f32[:5, :20] = 1.333 * (1.0 - 0.035)  # 1.286 RIU 暗下尾（1% 像素）
    ri_f32[5:10, :20] = 1.333 * (1.0 + 0.020)  # 1.360 RIU 亮上尾（细胞核/脂滴）
    ri_u16 = np.clip(np.rint((ri_f32 - 1.0) * 65535.0), 0, 65535).astype(np.uint16)

    m_ri_f, s_ri_f = detect_imaging_modality([ri_f32])
    m_ri_u, s_ri_u = detect_imaging_modality([ri_u16])
    m_ri_hint, _ = detect_imaging_modality([ri_u16], encoding_hint="ri_uint16")
    assert m_ri_f == MODALITY_QUANTITATIVE_PHASE, f"float32 RI 误判: {m_ri_f}, {s_ri_f}"
    assert m_ri_u == MODALITY_QUANTITATIVE_PHASE, f"uint16 编码 RI 误判: {m_ri_u}, {s_ri_u}"
    assert m_ri_hint == MODALITY_QUANTITATIVE_PHASE


def test_nan_isolation_decoupled_explicit_bowl_and_auto_chunk_z(tmp_path) -> None:
    """[P1/P2 回归] 单点 NaN 严格隔离、显式坐标下无卷绕真碗面独立精修、自适应 chunk_z 严控显存。"""
    import tifffile

    from image_stitcher.tile_stitching import (
        PeriodicRieszDewrapPlan,
        estimate_additive_bowl_from_overlaps,
        evaluate_and_build_periodic_riesz_plan,
        run_streaming_3d_stitching,
        run_tile_stitching,
    )
    from image_stitcher.tile_stitching.periodic_dewrap import _auto_chunk_z

    # 1. 单点 NaN 在 dewrap_batch_tensor 中绝不扩散到整幅 55,296 像元或同批正常切片
    plan = PeriodicRieszDewrapPlan(192, 288, device="cpu")
    clean_p = (1.333 + _make_dpc_boundary_wrap_error(192, 288, 0.008, -0.006)).astype(np.float32)
    bad_p = clean_p.copy()
    bad_p[90, 140] = np.nan
    out_batch = plan.dewrap_batch_tensor(torch.from_numpy(np.stack([bad_p, clean_p], axis=0))).numpy()
    assert int(np.isnan(out_batch[0]).sum()) == 1
    assert np.all(np.isfinite(out_batch[1]))

    # 2. 重叠区含单个 NaN 时 Gate 2 返回有限评分并记录 nonfinite_overlap_samples；碗面求解全有限
    pos = np.array([[0.0, 0.0], [0.0, 200.0], [140.0, 0.0], [140.0, 200.0]], dtype=float)
    t_list = [clean_p.copy() for _ in range(4)]
    t_list[0][100, 220] = np.nan
    _, _, diag_nan = evaluate_and_build_periodic_riesz_plan(t_list, pos, border_crop_px=0, device="cpu")
    assert np.isfinite(diag_nan.get("overlap_lf_huber_ratio", 0.0))
    assert diag_nan.get("nonfinite_overlap_samples", 0) >= 1
    bowl_nan = estimate_additive_bowl_from_overlaps(t_list, pos, modality=MODALITY_QUANTITATIVE_PHASE)
    assert np.all(np.isfinite(bowl_nan.additive_background))

    # 3. register=False + 显式 positions，无周期卷绕的光滑真碗面在两条路径均应执行阶段 3.5 精修
    h_b, w_b, step_b = 128, 128, 92
    u = np.linspace(-1.0, 1.0, h_b, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, w_b, dtype=np.float32)[None, :]
    true_bowl = (0.0018 * (u * u + v * v)).astype(np.float32)
    true_bowl -= float(np.mean(true_bowl))
    pos_b = np.array([[0.0, 0.0], [0.0, float(step_b)], [float(step_b), 0.0], [float(step_b), float(step_b)]])
    gy, gx = np.mgrid[: h_b + step_b, : w_b + step_b].astype(np.float32)
    world_b = (1.333 + 0.0004 * np.sin(0.14 * gy) * np.cos(0.12 * gx)).astype(np.float32)
    vols_b: list[np.ndarray] = []
    paths_b = []
    for k, (py, px) in enumerate(pos_b.astype(int)):
        pl = (world_b[py : py + h_b, px : px + w_b] + true_bowl).astype(np.float32)
        vol = np.repeat(pl[None, :, :], 3, axis=0)
        vols_b.append(vol)
        p = tmp_path / f"bowl_{k}.tif"
        tifffile.imwrite(str(p), vol, photometric="minisblack", metadata={"axes": "ZYX"})
        paths_b.append(p)
    rm = run_tile_stitching(
        vols_b,
        positions=pos_b,
        modality=MODALITY_QUANTITATIVE_PHASE,
        register=False,
        align_z=False,
        equalize_exposure=False,
        device="cpu",
    )
    rs = run_streaming_3d_stitching(
        paths_b,
        tmp_path / "bowl_stream.tif",
        positions=pos_b,
        modality=MODALITY_QUANTITATIVE_PHASE,
        register=False,
        align_z=False,
        equalize_exposure=False,
        device="cpu",
    )
    assert rm["diagnostics"]["periodic_riesz_dewrap"]["enabled"] is False
    assert rs["diagnostics"]["periodic_riesz_dewrap"]["enabled"] is False
    assert float(rm["diagnostics"]["vignetting"]["bowl_ptp"]) > 0.70 * float(np.ptp(true_bowl))
    assert float(rs["diagnostics"]["vignetting"]["bowl_ptp"]) > 0.70 * float(np.ptp(true_bowl))

    # 4. 1920×1920 默认自适应分块深度应为 1，严控 RTX 显存峰值增量（<< 400 MiB，旧版 chunk_z=8 为 1352 MiB）
    assert _auto_chunk_z(1920, 1920) == 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        plan_big = PeriodicRieszDewrapPlan(1920, 1920, device="cuda")
        dummy = np.full((3, 1920, 1920), 1.333, dtype=np.float32)
        _ = plan_big.dewrap_volume_and_crop(dummy, border_crop_px=96)
        peak_delta_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0)
        del plan_big
        torch.cuda.empty_cache()
        assert peak_delta_mib < 400.0, f"1920×1920 默认去卷绕显存峰值过高: {peak_delta_mib:.1f} MiB"
