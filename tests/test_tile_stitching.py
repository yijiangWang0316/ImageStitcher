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

    # 单视野保留高频，重叠处按独立观测的理论加权方差降噪。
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
    from image_stitcher.tile_stitching import seam_blending as blend

    frac = blend._estimate_overlap_feather_fraction(pos_frac, 128, 128, 0.20)
    w = blend.build_raised_cosine_weights(128, 128, feather_fraction=frac, min_weight=0.0).numpy()
    lft, rgt = w[12:116, 102:122], w[12:116, 6:26]
    expected = np.sqrt(np.mean((lft**2 + rgt**2) / (lft + rgt) ** 2))
    assert std_m / std_l == pytest.approx(expected, rel=0.10)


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


def _phase_grid(rows, cols, step):
    return np.array([(i * step, j * step) for i in range(rows) for j in range(cols)], dtype=float)


def _phase_engines(tmp_path, tiles, positions, **overrides):
    import tifffile

    from image_stitcher.tile_stitching import run_streaming_3d_stitching, run_tile_stitching

    options = dict(
        modality=MODALITY_QUANTITATIVE_PHASE,
        register=False,
        equalize_exposure=False,
        device="cpu",
        crop_to_valid=False,
        blend_mode="overlap_cosine",
        positions=positions,
    )
    options.update(overrides)
    paths = []
    for k, tile in enumerate(tiles):
        path = tmp_path / f"视野{k}.tif"
        tifffile.imwrite(path, tile, photometric="minisblack", metadata={"axes": "ZYX"})
        paths.append(path)
    ram = run_tile_stitching(tiles, **options)
    out = tmp_path / "stream.tif"
    stream = run_streaming_3d_stitching(paths, out, **options)
    return ram["outputs"]["image"], tifffile.imread(out), ram["diagnostics"], stream["diagnostics"]


def test_phase1_periodic_object_on_true_bowl_and_strong_ramp():
    from image_stitcher.tile_stitching import estimate_additive_bowl_from_overlaps as fit

    p = _phase_grid(3, 4, 178)
    y, x = np.mgrid[:200, :200]
    u = np.linspace(-1, 1, 200)
    bowl = 0.0012 * (u[:, None] ** 2 + u**2)
    bowl -= bowl.mean()
    obj = 0.004 * np.exp(-((y - 99.5) ** 2 + (x - 99.5) ** 2) / 200)
    tile = (1.333 + bowl + obj).astype("f")
    for n in (11, 12):
        result = stitch_tiles(
            [tile] * n,
            positions=p[:n],
            modality=MODALITY_QUANTITATIVE_PHASE,
            register=False,
            equalize_exposure=False,
            blend_mode="feather",
        )
        im = result["outputs"]["image"]
        assert (im[100, 100] - im[100, 140]) / (obj[100, 100] - obj[100, 140]) == pytest.approx(1, abs=0.05)
        assert np.std(result["diagnostics"]["additive_background"] - bowl) < 2e-5
    for amplitude in (0, 0.01):
        tiles = [
            (1.333 + bowl + 0.02 * (x + j) / 200 + amplitude * np.cos(6 * np.pi * (x + j) / 178)).astype("f")
            for _, j in p[:8]
        ]
        est = fit(tiles, p[:8]).additive_background
        assert np.std(est - bowl) < 0.1 * np.std(bowl)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("overlap", [10, 32])
def test_phase1_only_observable_curvature(vertical, overlap):
    from image_stitcher.tile_stitching import estimate_additive_bowl_from_overlaps as fit

    p = _phase_grid(1, 2, 128 - overlap)
    u = np.linspace(-1, 1, 128)
    t = np.broadcast_to(1.333 + 0.0012 * (u * u - (u * u).mean()), (128, 128)).astype("f")
    if vertical:
        p, t = p[:, ::-1], t.T
    b = fit([t, t], p).additive_background
    if vertical:
        b = b.T
    assert np.ptp(b[:, 0]) < 2e-5
    assert np.ptp(b[0]) == pytest.approx(0.0012, rel=0.05)


def test_phase1_registered_pair_with_noisy_texture_uses_identifiable_subspace():
    g = np.random.default_rng(7).normal(1.333, 0.0005, (128, 224))
    u = np.linspace(-1, 1, 128)
    bowl = 0.0012 * (u**2 - np.mean(u**2))
    tiles = [(g[:, i : i + 128] + bowl).astype("f") for i in (0, 96)]
    d = stitch_tiles(
        tiles,
        positions=_phase_grid(1, 2, 96),
        register=True,
        modality=MODALITY_QUANTITATIVE_PHASE,
        equalize_exposure=False,
    )["diagnostics"]
    assert d["registered_pairs"] == 1
    assert d["vignetting"]["rank"] == 2
    assert np.ptp(d["additive_background"][:, 0]) < 2e-5
    assert np.ptp(d["additive_background"][0]) == pytest.approx(0.0012, rel=0.05)


def test_phase1_pose_uncertainty_and_forced_periodic_jitter():
    from image_stitcher.tile_stitching.axial_correction import pose_radius_px
    from image_stitcher.tile_stitching.flatfield_correction import _fit_overlap_bowl
    from image_stitcher.tile_stitching.registration_3d import PairRegistration

    link = PairRegistration(0, 1, 0, 72, 0, 0, 0.97, 2304, True, psr=10.0)
    assert pose_radius_px(False, 10, []) == 0.25
    assert [pose_radius_px(True, rms, [link]) for rms in (0.0, 0.3, 2.0)] == [0.25, 0.6, 1.0]
    y, x = np.mgrid[:96, :96].astype("f")
    u = np.cos(2 * np.pi * y / 72 + 1.1) * np.cos(2 * np.pi * x / 72 + 1.1) + 0.3 * np.cos(4 * np.pi * x / 72 + 1.1)
    t = (1.333 + 0.00122 * u).astype("f")
    p = _phase_grid(3, 4, 72)
    jitter = np.random.default_rng(3).normal(0, 0.5, p.shape)
    # Exercise the guard even if the new peak selector eliminates the drift.
    d = _fit_overlap_bowl([t] * 12, p + jitter, pose_radius=1.0).diagnostics
    assert d["bowl_ptp"] == 0 and d["rejected_reason"] == "unidentifiable_under_pose_perturbation"


def test_phase1_z_bowl_clean_endpoints(tmp_path):
    u = np.linspace(-1, 1, 128)
    bowl = 0.0018 * (u[:, None] ** 2 + u**2)
    bowl -= bowl.mean()
    v = np.stack([1.333 + s * bowl for s in [0, 1, 1, 1, 1, 1, 0]]).astype("f")
    ref = v.copy()
    a, b, _, _ = _phase_engines(tmp_path, [v] * 4, _phase_grid(2, 2, 96))
    np.testing.assert_array_equal(v, ref)
    for image in (a, b):
        assert np.ptp(image[[0, -1]]) < 0.00005
        assert np.ptp(image[1:-1]) < 0.05 * np.ptp(bowl)
    np.testing.assert_allclose(a, b, atol=2e-6, rtol=0)


@pytest.mark.parametrize("sigma", [0.0, 0.0001, 0.0002])
def test_phase1_riesz_filament(sigma):
    from image_stitcher.tile_stitching import evaluate_and_build_periodic_riesz_plan as gate

    y, x = np.mgrid[:336, :504]
    p = np.array([[0, 0], [0, 216], [144, 0], [144, 216]])
    corrected = []
    for amp in (0, 0.004):
        rng = np.random.default_rng(9)
        world = (1.333 + 0.0004 * np.sin(0.14 * y) * np.cos(0.12 * x) + amp * np.exp(-0.5 * (y / 0.45) ** 2)).astype(
            "f"
        )
        tiles = [
            world[i : i + 192, j : j + 288]
            + _make_dpc_boundary_wrap_error(192, 288, ay, 0)
            + rng.normal(0, sigma, (192, 288)).astype("f")
            for (i, j), ay in zip(p, [0.013, -0.012, -0.010, 0.014], strict=True)
        ]
        _, clean, diag = gate(tiles, p)
        assert diag["active_axes_tb_lr"] == [True, False]
        corrected.append(clean[0])
    assert np.median((corrected[1] - corrected[0])[0, 32:-32]) >= 0.0036
    # The same observation transposed must protect the left edge as well.
    _, transposed, info = gate([t.T for t in tiles], p[:, ::-1])
    assert info["active_axes_tb_lr"] == [False, True]
    assert np.median((transposed[0].T - corrected[0])[0, 32:-32]) >= 0.0036


def test_phase1_double_sided_wrap_power_and_dc():
    from image_stitcher.tile_stitching import PeriodicRieszDewrapPlan

    plan = PeriodicRieszDewrapPlan(192, 288)
    for ax in (0.0, -0.005):
        error = _make_dpc_boundary_wrap_error(192, 288, 0.008, ax)
        plane = np.float32(1.333) + error
        clean = plan.dewrap_plane(plane)
        assert np.var(clean) <= 0.01 * np.var(error)
        assert abs(clean.mean(dtype=np.float64) - plane.mean(dtype=np.float64)) < 1e-6


def test_phase1_permutation():
    from image_stitcher.tile_stitching import evaluate_and_build_periodic_riesz_plan as gate

    p = _phase_grid(5, 5, 96).astype(int)
    y, x = np.mgrid[:512, :512]
    world = (1.333 + 0.0003 * np.sin(0.13 * y) * np.cos(0.11 * x)).astype("f")
    tiles = [
        world[i : i + 128, j : j + 128]
        + (_make_dpc_boundary_wrap_error(128, 128, 0.013 * (-1) ** k, 0) if k < 9 else 0)
        for k, (i, j) in enumerate(p)
    ]
    for count in (9, 25):
        if count == 25:
            for k in range(9, 25):
                tiles[k] += _make_dpc_boundary_wrap_error(128, 128, 0.013 * (-1) ** k, 0)
        ref = gate(tiles, p)[2]
        for idx in (np.arange(25)[::-1], np.random.default_rng(4).permutation(25)):
            diag = gate([tiles[k] for k in idx], p[idx])[2]
            assert diag["sampled_tiles"] == 25
            assert diag["active_axes_tb_lr"] == ref["active_axes_tb_lr"]
            assert diag.get("overlap_lf_huber_ratio") == ref.get("overlap_lf_huber_ratio")


def test_phase1_z_extrapolated_wrap_cannot_vote(tmp_path):
    p = np.c_[[0, 0, 2, 2], _phase_grid(2, 2, 96)]
    v = [np.full((5, 128, 128), 1.333, "f") for _ in p]
    v[0][1, :2, :80] += np.array([[0.004], [0.00032]], "f")
    for i in (2, 3):
        v[i][0] += _make_dpc_boundary_wrap_error(128, 128, 0.014 * (-1) ** i, 0)
    a, b, d, e = _phase_engines(tmp_path, v, p)
    for im, diag in ((a, d), (b, e)):
        assert np.median(im[0, 0, 10:70] - 1.333) >= 0.0036
        assert all(start > 0 for start, _ in diag["periodic_riesz_dewrap"]["enabled_z_ranges"])


def test_phase1_axial_gradient_is_not_exposure(tmp_path):
    g = 1.333 + 0.001 * gaussian_filter(np.random.default_rng(3).normal(size=(128, 224)), 1)
    p = np.array([[0, 0, 0], [2, 0, 96]])
    v = [np.stack([g[:, j : j + 128] + 0.002 * (k + z) for k in range(7)]).astype("f") for z, _, j in p]
    a, b, d, e = _phase_engines(tmp_path, v, p, equalize_exposure=True)
    assert d["registered_pairs"] == e["registered_pairs"] == 1
    assert np.max(abs(a - b)) < 5e-5
    for im in (a, b):
        np.testing.assert_allclose(im[3], g + 0.008, atol=5e-5, rtol=0)


@pytest.mark.parametrize("mode", ["feather", "linear", "overlap_cosine", "multiband", "poisson"])
def test_phase1_finite_support_before_interpolation_and_fusion(mode):
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch as fuse

    v = [np.full((96, 96), 1.333, "f") for _ in range(4)]
    v[0][40, 80] = np.nan
    p = _phase_grid(2, 2, 72)
    for shift in (0, 0.45):
        p[1, 1] = 72 + shift
        a, w = fuse(v, p, mode=mode)
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a[w > 1e-6], 1.333, atol=2e-5, rtol=0)
    v[1][40, 8] = np.inf
    a, _ = fuse(v, _phase_grid(2, 2, 72), mode=mode)
    valid = np.ones_like(a, dtype=bool)
    valid[40, 80] = False
    np.testing.assert_allclose(a[valid], 1.333, atol=2e-5, rtol=0)


def test_phase1_poisson_islands_and_large_fractional_support():
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch as fuse

    p = np.array([[0, 0], [0, 72], [0, 180]])
    v = [np.full((96, 96), 1.333, "f") for _ in p]
    ref = fuse(v, p, mode="poisson")[0]
    v[1][:] = 1.343
    a, w = fuse(v, p, mode="poisson")
    np.testing.assert_array_equal(a[:, -96:], ref[:, -96:])
    assert np.all(w[:, 168:180] == 0)
    a, w = fuse([v[0]] * 121, _phase_grid(11, 11, 90.55), mode="poisson")
    assert np.all(w > 1e-6)
    np.testing.assert_allclose(a, 1.333, atol=2e-5, rtol=0)


@pytest.mark.parametrize("weights", [(1.0, 1.0), (1.0, 3.0)])
def test_phase1_poisson_photon_noise(weights):
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch as fuse

    rng = np.random.default_rng(73)
    for mean in (1, 4, 20):
        tiles = [rng.poisson(mean, (192, 192)).astype("f") for _ in range(2)]
        a = fuse(tiles, np.zeros((2, 2)), mode="poisson", tile_weights=weights)[0][24:-24, 24:-24]
        variance = mean * np.dot(weights, weights) / sum(weights) ** 2
        assert np.std(a) == pytest.approx(np.sqrt(variance), rel=0.1)
        assert np.var(a) == pytest.approx(variance, rel=0.1)
        assert abs(float(np.mean(a)) - mean) < 0.05
        assert np.mean(a < 0) < 0.001


def test_phase1_crop_hole_and_subpixel_bbox(tmp_path):
    from image_stitcher.tile_stitching.grid_layout import largest_inscribed_valid_bbox

    mask = np.ones((240, 240), dtype=bool)
    mask[96:144, 96:144] = False
    y0, y1, x0, x1 = largest_inscribed_valid_bbox(mask)
    assert mask[y0:y1, x0:x1].all()
    assert (y1 - y0) * (x1 - x0) == 96 * 240
    v = np.full((3, 96, 96), 1.333, "f")
    p = np.delete(_phase_grid(3, 3, 72), 4, axis=0)
    for positions in (p, np.array([[0, 0], [0, 48.49]])):
        a, b, d, e = _phase_engines(
            tmp_path,
            [v] * len(positions),
            positions,
            crop_to_valid=True,
            fill_mode="zero",
            vignetting_mode="none",
        )
        assert d["valid_bbox"] == e["valid_bbox"]
        assert a.shape == b.shape
        assert a[0].size == (96 * 240 if len(positions) == 8 else 96 * 145)
        np.testing.assert_allclose(a, 1.333, atol=1e-5)
        np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("period", [8, 9, 12, 16, 24])
def test_phase1_periodic_registration_keeps_stage(period):
    from image_stitcher.tile_stitching.registration_3d import register_pair_3d_rbncc

    y, x = np.mgrid[:192, :192]
    v = (1.333 + 0.001 * (np.cos(2 * np.pi * x / period) + 0.7 * np.cos(2 * np.pi * y / period))).astype("f")
    edge = register_pair_3d_rbncc(v, v, 0, 144, modality=MODALITY_QUANTITATIVE_PHASE)
    assert edge[-1] and np.hypot(edge[1], edge[2]) < 0.25
    p = _phase_grid(2, 2, 144)
    d = stitch_tiles(
        [v] * 4,
        positions=p,
        modality=MODALITY_QUANTITATIVE_PHASE,
        vignetting_mode="none",
        equalize_exposure=False,
    )["diagnostics"]
    assert np.max(abs(d["positions"] - p)) < 0.25
    assert any(link["ambiguous"] for link in d["links"])


def test_phase1_nonquadratic_increment_on_8x6_grid():
    """Known non-polynomial rim and independent fine texture on an 8×6 phantom."""
    from image_stitcher.tile_stitching import estimate_additive_bowl_from_overlaps as fit

    p = _phase_grid(8, 6, 112).astype(int)
    u = np.linspace(-1, 1, 128)
    radius = np.maximum(abs(u[:, None]), abs(u))
    rim = 0.0018 * np.clip((radius - 0.78) / 0.22, 0, 1) ** 2
    rim -= rim.mean()
    g = np.random.default_rng(32).normal(1.333, 0.00025, (1024, 768))
    tiles = [(g[i : i + 128, j : j + 128] + rim).astype("f") for i, j in p]
    profile = fit(tiles, p)
    assert profile.diagnostics["source"] == "centrosymmetric_median_increment"
    assert np.std(profile.additive_background - rim) < 0.20 * np.std(rim)


def test_phase1_sparse_anchors_bounded_io_and_interpolation(tmp_path, monkeypatch):
    import image_stitcher.tile_stitching.streaming_pipeline as stream

    calls = []
    read = stream._SingleTileZAccessor.read_plane_raw

    def count(self, z_idx):
        calls.append(int(z_idx))
        return read(self, z_idx)

    monkeypatch.setattr(stream._SingleTileZAccessor, "read_plane_raw", count)
    short = np.full((7, 64, 64), 1.333, "f")
    _phase_engines(tmp_path, [short] * 2, _phase_grid(1, 2, 48))
    assert len(calls) == 2 * 7  # The registration slab already contains all seven anchors.
    isolated = np.full((17, 64, 64), 1.333, "f")
    isolated[2] += 0.001 * (-1.0) ** np.indices((64, 64)).sum(axis=0)
    _, _, d, e = _phase_engines(tmp_path, [isolated] * 2, _phase_grid(1, 2, 48))
    for diag in (d, e):
        assert diag["vignetting"]["focus_z"] == 2
        assert 2 in {entry["z"] for entry in diag["vignetting"]["z_anchors"]}
    depth = 65
    u = np.linspace(-1, 1, 64)
    f = 0.0012 * (u[:, None] ** 2 + u**2)
    f -= f.mean()
    p = _phase_grid(2, 2, 48)
    for amplitude in (np.ones(depth), np.linspace(0.75, 1.25, depth)):
        calls.clear()
        v = (1.333 + amplitude[:, None, None] * f).astype("f")
        a, b, d, e = _phase_engines(tmp_path, [v] * 4, p, equalize_exposure=True)
        for diag in (d, e):
            anchors = diag["vignetting"]["z_anchors"]
            assert 2 <= len(anchors) <= 7
            assert [anchors[0]["z"], anchors[-1]["z"]] == [0, depth - 1]
            assert diag["vignetting"]["focus_z"] in {k["z"] for k in anchors}
        # Per view: focus probes, registration window, anchors, one fusion pass,
        # plus at most one full-Z fallback scan of a single representative tile on flat stacks.
        assert len(calls) <= 4 * (16 + 11 + 7 + depth) + (depth - 16)
        assert calls[-4 * depth :] == np.repeat(np.arange(depth), 4).tolist()
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=0)
        assert np.ptp(a, axis=(1, 2)).max() < 0.00005


def test_phase1_poisson_masked_islands_and_signed_phase():
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch as fuse

    tiles = [np.full((96, 96), -0.002, "f") for _ in range(2)]
    for t in tiles:
        t[:, 36:48] = np.nan
    pos = np.zeros((2, 2))
    a, _ = fuse(tiles, pos, mode="poisson")
    tiles[0][:, :36] += 0.01
    b, _ = fuse(tiles, pos, mode="poisson")
    np.testing.assert_array_equal(a[:, 48:], b[:, 48:])
    np.testing.assert_allclose(a[:, 48:], -0.002, atol=1e-7)
    assert np.isfinite(b).all()


@pytest.mark.parametrize("mode", ["overlap_cosine", "multiband", "poisson"])
def test_phase1_nonfinite_fractional_zyx_parity(tmp_path, mode):
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch as fuse

    pos = np.array([[0, 0, 0], [1, 0, 48.4]])
    tiles = [np.full((4, 64, 64), 1.333, "f") for _ in pos]
    tiles[1][2, 25, 12] = np.nan
    tiles[0][3, 48, 5] = np.inf
    direct, _ = fuse(tiles, pos, mode=mode)
    a, b, _, _ = _phase_engines(
        tmp_path,
        tiles,
        pos,
        blend_mode=mode,
        vignetting_mode="none",
        crop_to_valid=True,
        fill_mode="zero",
    )
    expected = np.full_like(direct, 1.333)
    # At z=2 valid interpolation support remains. At z=3 the sole covering
    # tile is clamped to an invalid endpoint and must contribute no signal.
    expected[3, 48, 5] = 0
    for result in (direct, a, b):
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, expected, atol=2e-5, rtol=0)
    assert np.isnan(tiles[1][2, 25, 12]) and np.isinf(tiles[0][3, 48, 5])


def test_phase1_maximum_rectangle_matches_exhaustive_search():
    from image_stitcher.tile_stitching.grid_layout import largest_inscribed_valid_bbox

    rng = np.random.default_rng(31)
    for mask in [np.zeros((5, 7), bool), *(rng.random((5, 7)) > 0.3 for _ in range(20))]:
        y0, y1, x0, x1 = largest_inscribed_valid_bbox(mask)
        area = max(
            (
                (j - i) * (end - k)
                for i in range(5)
                for j in range(i + 1, 6)
                for k in range(7)
                for end in range(k + 1, 8)
                if mask[i:j, k:end].all()
            ),
            default=0,
        )
        assert (y1 - y0) * (x1 - x0) == area and mask[y0:y1, x0:x1].all()


def test_spinning_disk_2d_stray_light_dark_field_and_coregistered_stage35():
    """Spinning-disk off-center 2D stray light must be removed even with register=False,
    while periodic fluorescence and pure exposure drift must not trigger false 2D dark subtraction."""
    from image_stitcher.tile_stitching import run_tile_stitching

    h, w, step = 128, 128, 96
    rows, cols = 3, 5
    pos = np.array([(r * step, c * step) for r in range(rows) for c in range(cols)], dtype=np.float64)
    full_h = (rows - 1) * step + h
    full_w = (cols - 1) * step + w

    # 1. Realistic sparse fluorescence specimen in middle band + off-center crescent stray light
    rng = np.random.default_rng(77)
    yy, xx = np.mgrid[:full_h, :full_w].astype(np.float64)
    specimen = np.zeros((full_h, full_w), dtype=np.float64)
    for _ in range(28):
        cy = rng.uniform(115.0, full_h - 115.0)
        cx = rng.uniform(30.0, full_w - 30.0)
        amp = rng.uniform(250.0, 900.0)
        sig = rng.uniform(6.0, 18.0)
        specimen += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig * sig))

    u = np.linspace(-1.0, 1.0, h)[:, None]
    v = np.linspace(-1.0, 1.0, w)[None, :]
    # Strongly non-centrosymmetric off-center crescent stray light (~85 counts ptp)
    stray = 85.0 * np.exp(-((u + 0.55) ** 2 / 0.45 + (v - 0.60) ** 2 / 0.35))
    stray -= float(np.min(stray))
    tiles = []
    for r, c in pos.astype(int):
        clean = 100.0 + stray + specimen[r : r + h, c : c + w]
        noisy = clean + rng.normal(0.0, 2.5, size=(h, w))
        tiles.append(np.clip(noisy, 0.0, 65535.0).astype(np.float32))

    res = run_tile_stitching(
        tiles,
        positions=pos,
        register=False,
        modality="fluorescence",
        equalize_exposure=True,
        blend_mode="overlap_cosine",
        crop_to_valid=False,
        device="cpu",
    )
    vig = res["diagnostics"]["vignetting"]
    s2d = vig.get("stray_light_2d", {})
    assert s2d.get("enabled") is True, f"Expected stray_light_2d enabled, got {s2d}"
    assert float(s2d.get("ptp_counts", 0.0)) > 55.0
    out = res["outputs"]["image"]
    # Top empty glass row should be smooth and free of 85-count checkerboard steps
    top_bg_std = float(np.std(out[12:76, 20 : full_w - 20]))
    assert top_bg_std < 8.0, f"Residual checkerboard too high: std={top_bg_std:.2f}"
    # Photometry gains must stay well-behaved (no 19-column multiplicative runaway)
    gains = np.asarray(res["diagnostics"]["gains"], dtype=np.float64)
    assert float(np.max(gains) / max(np.min(gains), 1e-6)) < 1.15

    # 2. Periodic fluorescence with period == step and ZERO stray light must NOT trigger stray_light_2d
    py, px = np.mgrid[:h, :w].astype(np.float64)
    p = 2.0 * np.pi / float(step)
    periodic_sig = 300.0 * (0.5 + 0.5 * np.cos(p * py + 0.4) * np.cos(p * px + 0.7))
    tiles_per = [
        (100.0 + periodic_sig + rng.normal(0.0, 2.0, size=(h, w))).astype(np.float32)
        for _ in range(len(pos))
    ]
    res_per = run_tile_stitching(
        tiles_per,
        positions=pos,
        register=False,
        modality="fluorescence",
        equalize_exposure=False,
        blend_mode="overlap_cosine",
        crop_to_valid=False,
        device="cpu",
    )
    assert res_per["diagnostics"]["vignetting"].get("stray_light_2d", {}).get("enabled") is False

    # 3. Pure monotonic per-column exposure drift (ZERO stray light) must NOT trigger stray_light_2d
    tiles_drift = []
    for idx, (r, c) in enumerate(pos.astype(int)):
        col_idx = idx % cols
        col_gain = 1.0 + 0.06 * col_idx
        clean = 100.0 + col_gain * specimen[r : r + h, c : c + w]
        tiles_drift.append((clean + rng.normal(0.0, 2.0, size=(h, w))).astype(np.float32))
    res_drift = run_tile_stitching(
        tiles_drift,
        positions=pos,
        register=False,
        modality="fluorescence",
        equalize_exposure=False,
        blend_mode="overlap_cosine",
        crop_to_valid=False,
        device="cpu",
    )
    assert res_drift["diagnostics"]["vignetting"].get("stray_light_2d", {}).get("enabled") is False


def test_bidirectional_temporal_tilt_separates_optical_tilt_from_bleaching_and_drift():
    """On spiral/snake scans, bidirectional (fwd/bwd) overlap ordering must recover real
    spatial illumination tilt even under overlap photobleaching, while returning zero under
    pure temporal exposure drift or monotonic raster scans."""
    from image_stitcher.tile_stitching.flatfield_correction import estimate_vignetting_from_overlaps
    from image_stitcher.tile_stitching.grid_layout import build_nominal_grid_positions

    h, w, ov = 128, 128, 0.25
    rows, cols = 4, 5
    pos_snake = build_nominal_grid_positions((rows, cols), (h, w), overlap=ov, scan_order="snake")
    full_h = int(np.max(pos_snake[:, 0])) + h
    full_w = int(np.max(pos_snake[:, 1])) + w

    yy, xx = np.mgrid[:full_h, :full_w].astype(np.float64)
    specimen = 180.0 + 120.0 * np.sin(0.05 * yy) * np.cos(0.04 * xx) + 80.0 * np.cos(0.09 * yy + 0.07 * xx)

    ty, tx = np.mgrid[:h, :w].astype(np.float64)
    yc, xc = 0.5 * (h - 1.0), 0.5 * (w - 1.0)
    rad = float(np.hypot(yc, xc))
    v = (tx - xc) / rad
    true_cv = 0.12
    true_shading = np.exp(true_cv * v)
    true_shading /= float(np.max(true_shading))

    # Case 1: Snake scan with real optical tilt (c_v=0.12) PLUS 3%/step temporal decay (photobleaching)
    tiles_both = []
    for k, (r, c) in enumerate(pos_snake.astype(int)):
        decay = float(np.exp(-0.025 * k))
        tiles_both.append((decay * true_shading * specimen[r : r + h, c : c + w]).astype(np.float32))
    prof_both = estimate_vignetting_from_overlaps(
        tiles_both, pos_snake, mode="polynomial", modality="fluorescence", include_linear_tilt=False
    )
    assert prof_both.diagnostics["linear_tilt_source"] == "bidirectional_temporal"
    cu_est, cv_est = prof_both.diagnostics["linear_tilt_uv"]
    assert abs(cv_est - true_cv) < 0.025, f"Expected c_v≈{true_cv}, got {cv_est}"
    assert abs(cu_est) < 0.02

    # Case 2: Snake scan with FLAT illumination + monotonic temporal exposure decay -> MUST reject tilt
    tiles_decay = []
    for k, (r, c) in enumerate(pos_snake.astype(int)):
        decay = float(np.exp(-0.03 * k))
        tiles_decay.append((decay * specimen[r : r + h, c : c + w]).astype(np.float32))
    prof_decay = estimate_vignetting_from_overlaps(
        tiles_decay, pos_snake, mode="polynomial", modality="fluorescence", include_linear_tilt=False
    )
    assert prof_decay.diagnostics["linear_tilt_uv"] == [0.0, 0.0]
    assert prof_decay.diagnostics["linear_tilt_source"] == "disabled"


def test_dense_and_periodic_fluorescence_dark_field(tmp_path):
    from image_stitcher.tile_stitching.flatfield_correction import estimate_vignetting_from_overlaps as fit

    pos = np.array([(96 * i, 96 * j) for i in range(3) for j in range(5)])
    y, x = np.mgrid[:128, :128]
    halo = 85 * np.exp(-((y / 63.5 - 0.45) ** 2 / 0.45 + (x / 63.5 - 1.6) ** 2 / 0.35))
    halo -= halo.min()
    periodic = 100 * np.cos(2 * np.pi * y / 96 + 0.4) * np.cos(2 * np.pi * x / 96 + 0.7)
    texture = gaussian_filter(np.random.default_rng(77).normal(size=(320, 512)), 2) * 80
    for repeated in (True, False):
        rng = np.random.default_rng(17)
        tiles = [
            (
                100
                + halo
                + (200 + periodic if repeated else 450 + texture[i : i + 128, j : j + 128])
                + rng.normal(size=x.shape)
            ).astype("f")
            for i, j in pos
        ]
        profile = fit(tiles, pos, dark_offset=np.full_like(x, 100, dtype="f"))
        dark = profile.dark_offset
        assert profile.diagnostics["stray_light_2d"]["enabled"]
        assert dark.min() == 100
        assert np.std(dark - halo) < 4.0  # Pure L-row-space Chebyshev avoids ker(L) leakage (~3.1 counts floor)
        if repeated:
            assert np.sum((tiles[0] - dark) * periodic) / np.sum(periodic**2) > 0.95
        dirty = [t.copy() for t in tiles]
        dirty[1][30, 16], dirty[4][44, 12] = np.nan, np.inf
        other = fit(dirty, pos, dark_offset=np.full_like(dark, 100))
        assert np.isfinite(other.shading).all()
        assert np.std(other.dark_offset - dark) < 0.1
    calibrated = (100 + halo).astype("f")
    np.testing.assert_array_equal(fit(tiles, pos, dark_offset=calibrated).dark_offset, calibrated)
    volumes = [
        np.stack([(t + (z - 7) ** 2 * 0.4 * texture[i : i + 128, j : j + 128]).astype("f") for z in range(15)])
        for (i, j), t in zip(pos, tiles, strict=True)
    ]
    a, b, d, e = _phase_engines(tmp_path, volumes, pos, modality="fluorescence", equalize_exposure=True)
    for diag in (d, e):
        assert diag["vignetting"]["stray_light_2d"]["enabled"]
    np.testing.assert_array_equal(d["dark_offset"], e["dark_offset"])
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=0)


def test_temporal_tilt_unequal_acquisition_intervals():
    from image_stitcher.tile_stitching.flatfield_correction import estimate_vignetting_from_overlaps as fit

    order = [0, 1, 2, 3] + [i * 4 + j for j in (3, 2, 1, 0) for i in range(1, 5)]
    pos = np.array([(i * 72, j * 72) for i in range(5) for j in range(4)])[order]
    sample = np.random.default_rng(9).uniform(100, 240, (420, 320))
    v = (np.arange(96) - 47.5) / np.hypot(47.5, 47.5)
    for c in (0.0, 0.12):
        tiles = [
            (sample[i : i + 96, j : j + 96] * np.exp(-0.035 * k + c * v)).astype("f") for k, (i, j) in enumerate(pos)
        ]
        diag = fit(tiles, pos, include_linear_tilt=False).diagnostics
        assert abs(diag["linear_tilt_uv"][1] - c) < 0.003


def test_noise_floor_sparse_focus_and_periodic_hole_fill():
    from image_stitcher.tile_stitching.photometry_equalizer import _estimate_hf_noise_sigma as sigma
    from image_stitcher.tile_stitching.seam_blending import _fill_uncovered
    from image_stitcher.tile_stitching.streaming_pipeline import _select_focus_slab_generic

    y, x = np.mgrid[:128, :128]
    assert sigma([np.ones_like(x)]) == 0
    assert sigma([0.8 + 0.04 * np.cos(0.1 * y) * np.sin(0.2 * x)]) < 0.001
    p = np.random.default_rng(9).poisson(1, x.shape).astype("f")
    p[0, 0] = np.nan
    assert abs(sigma([p]) - 1.0) < 0.1
    for photons in (0.1, 4.0, 20.0):
        counts = np.random.default_rng(32).poisson(photons, (256, 256)).astype(np.uint16)
        assert abs(sigma([counts]) / np.sqrt(photons) - 1.0) < 0.12
    for tid in (0, 2):

        def score(k, zs, dim, tid=tid):
            return np.array([float(k == tid and z == 2) for z in zs])

        start, stop, fallback = _select_focus_slab_generic(4, 64, score)
        assert not fallback and start <= 2 < stop

    base = torch.zeros(1, 2048, 2048)
    base[:, ::2, ::2] = 100
    covered = torch.ones_like(base[0], dtype=torch.bool)
    covered[100:140, 200:240] = False
    _fill_uncovered(base, covered)
    assert base[0, 120, 220] == 0


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_blocked_real_dct_and_screened_solution(device, monkeypatch):
    from scipy.fft import dct

    from image_stitcher.tile_stitching import seam_blending as blend

    rng = np.random.default_rng(4)
    for n in (1, 2, 7, 22, 95, 128):
        x = rng.normal(size=(3, 5, n)).astype("f")
        t = torch.from_numpy(x).to(device)
        spec = blend._dct1d_type2(t)
        np.testing.assert_allclose(spec.cpu(), dct(x, type=2) / 2, atol=2e-5, rtol=0)
        np.testing.assert_allclose(blend._idct1d_type2(spec).cpu(), x, atol=2e-6, rtol=0)

    monkeypatch.setattr(blend, "_DCT_BLOCK_ELEMENTS", 2048)
    u = torch.from_numpy(rng.normal(1.33, 0.002, (2, 97, 136)).astype("f")).to(device)
    snapshot = u.clone()
    result = blend._solve_screened_poisson_2d(u.diff(dim=1), u.diff(dim=2), u, screen_len_px=128)
    torch.testing.assert_close(result, snapshot, atol=2e-5, rtol=0)
    assert torch.equal(u, snapshot)


@pytest.mark.parametrize("device", _DEVICES)
def test_striped_poisson_halo_mask_and_z_weight(device, monkeypatch):
    from image_stitcher.tile_stitching import seam_blending as blend

    rng = np.random.default_rng(11)
    pos = np.array([[0, 0], [0, 78.4], [71.75, 0], [71.75, 78.4]])
    tiles = [rng.poisson(4, (3, 96, 112)).astype("f") for _ in pos]
    tiles[1][0, 32, 12] = np.nan
    tiles[3][2, 53, 62] = np.inf
    weights = np.ones((3, len(pos)))
    weights[0, 0] = weights[-1, -1] = 1e-3
    options = dict(mode="poisson", device=device, tile_weights_per_z=weights)
    reference, cov = blend.assemble_tiles_stitch(tiles, pos, **options)
    monkeypatch.setattr(blend, "_POISSON_STRIPE_THRESHOLD", 0)
    monkeypatch.setattr(blend, "_POISSON_STRIPE_ELEMENTS", 6000)
    actual, coverage = blend.assemble_tiles_stitch(tiles, pos, **options)
    np.testing.assert_array_equal(coverage, cov)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=0)
    assert actual.min() >= 0


def test_multiband_local_pyramids_match_global_lattice():
    from image_stitcher.tile_stitching import seam_blending as blend

    pos = np.array([(87.25 * i, 100.25 * j) for i in range(4) for j in range(4)])
    h, w = 359, 413
    ctx = blend._prepare_multiband_context(
        len(pos),
        (97, 112),
        pos,
        h,
        w,
        feather_fraction=0.2,
        pyramid_levels=4,
        device=torch.device("cpu"),
    )
    assert sum(p[0].numel() for p in ctx.m_pyrs) < len(pos) * h * w / 3
    for k, origin in enumerate(ctx.origins):
        for level in range(ctx.n_levels):
            fine, coarse = ctx.m_pyrs[k][level : level + 2]
            full = torch.zeros((1, 1, *ctx.level_hws[level + 1]))
            blend._pyramid_patch(full, origin, level + 1, coarse).copy_(coarse)
            up = blend._upsample_to(full, ctx.level_hws[level])
            ref = blend._pyramid_patch(up, origin, level, fine)
            local = blend._upsample_patch(coarse, fine, ctx.level_hws[level], origin, level)
            torch.testing.assert_close(local, ref, atol=1e-6, rtol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_riesz_boundary_reuse_fft_calls_and_integrity(monkeypatch, device):
    import hashlib

    from image_stitcher.tile_stitching import periodic_dewrap as riesz

    y, x = np.mgrid[:336, :504]
    scene = (1.333 + 0.0004 * np.sin(0.14 * y) * np.cos(0.12 * x) + 0.004 * np.exp(-0.5 * (y / 0.45) ** 2)).astype("f")
    pos = np.array([[0, 0], [0, 216], [144, 0], [144, 216]])
    amps = [(0.014, 0.009), (-0.012, 0.011), (-0.010, -0.013), (0.013, -0.008)]
    raw = [
        scene[i : i + 192, j : j + 288] + _make_dpc_boundary_wrap_error(192, 288, a, b)
        for (i, j), (a, b) in zip(pos, amps, strict=True)
    ]
    before = hashlib.sha256(np.stack(raw).tobytes()).digest()
    plan = riesz.PeriodicRieszDewrapPlan(192, 288, device=device)
    calls = []

    def count(op):
        def hook(v, *args, **kwargs):
            calls.append(v.shape)
            return op(v, *args, **kwargs)

        return hook

    for name in ("rfft2", "irfft2"):
        monkeypatch.setattr(torch.fft, name, count(getattr(torch.fft, name)))
    tb, lr, cleaned, _ = riesz.evaluate_slice_periodic_riesz(raw, pos, plan=plan)
    assert tb and lr and len(calls) <= 0.65 * 60
    for k, (p, (y, x)) in enumerate(zip(raw, pos, strict=True)):
        probe = riesz._protect_outer_ridge(p, (y == 0, y == 144, x == 0, x == 216))
        ref = plan.dewrap_plane(probe) + (p - probe)
        np.testing.assert_allclose(cleaned[k], ref, atol=1e-6, rtol=0)
    assert hashlib.sha256(np.stack(raw).tobytes()).digest() == before


def test_streamed_bidir_tilt_and_striped_poisson_release_calibration(tmp_path, monkeypatch):
    import inspect

    from image_stitcher.tile_stitching import seam_blending as blend
    from image_stitcher.tile_stitching import streaming_pipeline as stream

    pos = build_nominal_grid_positions((3, 4), (96, 96), overlap=0.25, scan_order="snake")
    sample = np.random.default_rng(91).uniform(100, 250, (240, 312))
    v = (np.arange(96) - 47.5) / np.hypot(47.5, 47.5)
    volumes = [
        (
            sample[i : i + 96, j : j + 96] * np.exp(-0.025 * k + 0.12 * v) * np.linspace(0.9, 1.1, 5)[:, None, None]
        ).astype("f")
        for k, (i, j) in enumerate(pos.astype(int))
    ]
    monkeypatch.setattr(blend, "_POISSON_STRIPE_THRESHOLD", 0)
    seen = []

    def audit(*args, **kwargs):
        names = inspect.currentframe().f_back.f_locals.keys()
        assert not set(names).intersection(
            {
                "slab_tiles",
                "slab_means",
                "z_aligned_means",
                "raw_z",
                "cleaned_c",
                "pages",
                "plane",
                "z_aligned_corr",
            }
        )
        seen.append(True)
        return blend.assemble_tiles_stitch(*args, **kwargs)

    monkeypatch.setattr(stream, "assemble_tiles_stitch", audit)
    a, b, d, e = _phase_engines(
        tmp_path,
        volumes,
        pos,
        modality="fluorescence",
        estimate_dark=False,
        blend_mode="poisson",
        equalize_exposure=True,
        vignetting_mode="polynomial",
    )
    assert len(seen) == 5
    for diag in (d, e):
        assert diag["vignetting"]["linear_tilt_source"] == "bidirectional_temporal"
        assert abs(diag["vignetting"]["linear_tilt_uv"][1] - 0.12) < 0.01
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=0)


def test_phase21_periodic_stray_with_tile_baseline_shift_retains_signal():
    """R-01: Per-tile additive baseline drift a*(k-7) must not bypass periodic specimen protection."""
    from image_stitcher.tile_stitching import run_tile_stitching

    h, w, step = 128, 128, 96
    pos = np.array([(r * step, c * step) for r in range(3) for c in range(5)], dtype=np.float64)
    y, x = np.mgrid[:h, :w].astype(np.float64)
    u = np.linspace(-1.0, 1.0, h)[:, None]
    v = np.linspace(-1.0, 1.0, w)[None, :]
    stray = 85.0 * np.exp(-((u + 0.55) ** 2 / 0.45 + (v - 0.60) ** 2 / 0.35))
    stray -= float(stray.min())
    p = 2.0 * np.pi / float(step)
    periodic = 100.0 * np.cos(p * y + 0.4) * np.cos(p * x + 0.7)
    periodic_zm = periodic - float(periodic.mean())

    for a in (0.0, 5.0, 10.0):
        tiles = [(100.0 + 250.0 + periodic + stray + a * (k - 7.0)).astype(np.float32) for k in range(len(pos))]
        res = run_tile_stitching(
            tiles,
            positions=pos,
            register=False,
            modality="fluorescence",
            equalize_exposure=False,
            blend_mode="overlap_cosine",
            crop_to_valid=False,
            device="cpu",
        )
        dark = res["diagnostics"]["dark_offset"]
        # Projection of remaining signal onto periodic_zm must stay >= 90%
        kept = (tiles[7] - dark).astype(np.float64)
        kept -= float(kept.mean())
        retention = float(np.sum(kept * periodic_zm) / np.sum(periodic_zm * periodic_zm))
        assert retention >= 0.90, f"a={a}: periodic signal retention dropped to {retention:.3f}"


def test_phase21_dense_tissue_bright_spots_preserve_unknown_dc():
    """R-02: Bright puncta on a uniform dense fluorescent sheet must not trigger fake DC pedestal subtraction."""
    from image_stitcher.tile_stitching.flatfield_correction import estimate_vignetting

    h, w = 128, 128
    u = np.linspace(-1.0, 1.0, h)[:, None]
    v = np.linspace(-1.0, 1.0, w)[None, :]
    stray = 85.0 * np.exp(-((u + 0.55) ** 2 / 0.45 + (v - 0.60) ** 2 / 0.35))
    stray -= float(stray.min())
    rng = np.random.default_rng(2026)

    for spot_amp in (0.0, 100.0, 200.0, 400.0):
        tiles = []
        for _ in range(15):
            img = 100.0 + 450.0 + stray + rng.normal(0.0, 2.0, size=(h, w))
            if spot_amp > 0.0:
                cy, cx = rng.uniform(20, h - 20), rng.uniform(20, w - 20)
                yy, xx = np.mgrid[:h, :w]
                img += spot_amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0)
            tiles.append(img.astype(np.float32))
        prof = estimate_vignetting(tiles, mode="auto", modality="fluorescence")
        assert float(np.mean(prof.dark_offset)) == 0.0, (
            f"spot_amp={spot_amp}: expected unknown DC preserved (0.0), got {float(np.mean(prof.dark_offset)):.2f}"
        )


def test_phase21_z_filtering_preserves_original_acquisition_time_indices(tmp_path):
    """R-03: Filtering Z-out-of-bounds tiles must keep original acquisition indices so pure decay yields zero tilt."""
    h, w = 96, 96
    # 4x5 snake body (20 tiles) with 6 auxiliary Z-shifted tiles interleaved in acquisition order
    from image_stitcher.tile_stitching.grid_layout import build_nominal_grid_positions

    body_xy = build_nominal_grid_positions((4, 5), (h, w), overlap=0.25, scan_order="snake")
    pos_list = []
    # Interleave 6 auxiliary tiles shifted by z=+/-3 so they drop out of observed_z
    aux_slots = {2, 6, 10, 14, 18, 22}
    bi = 0
    for k in range(26):
        if k in aux_slots:
            z_off = 3.0 if k % 4 == 2 else -3.0
            ref_xy = body_xy[min(bi, 19)]
            pos_list.append([z_off, float(ref_xy[0]), float(ref_xy[1])])
        else:
            pos_list.append([0.0, float(body_xy[bi, 0]), float(body_xy[bi, 1])])
            bi += 1
    pos = np.asarray(pos_list, dtype=np.float64)
    full_h = int(np.max(pos[:, 1])) + h
    full_w = int(np.max(pos[:, 2])) + w
    rng_w = np.random.default_rng(303)
    world = 200.0 + 40.0 * gaussian_filter(rng_w.normal(size=(full_h, full_w)), sigma=2.5)

    volumes = []
    for k, (_, r, c) in enumerate(pos):
        decay = float(np.exp(-0.035 * k))
        plane = (decay * world[int(r) : int(r) + h, int(c) : int(c) + w]).astype(np.float32)
        volumes.append(np.repeat(plane[None, :, :], 5, axis=0))

    _, _, d, e = _phase_engines(
        tmp_path,
        volumes,
        pos,
        modality="fluorescence",
        estimate_dark=False,
        blend_mode="overlap_cosine",
        equalize_exposure=False,
        vignetting_mode="polynomial",
    )
    for diag in (d, e):
        tilt_uv = diag["vignetting"]["linear_tilt_uv"]
        assert abs(tilt_uv[1]) < 1e-4, f"Spurious X tilt from Z-filtered time compression: {tilt_uv}"


def test_phase21_poisson_nonnegativity_parity_across_engines_and_single_slice_nan(tmp_path):
    """R-04: Signed quantitative phase must keep identical non-negativity across RAM, Streaming, and NaN."""
    rng = np.random.default_rng(404)
    h, w, step = 96, 112, 72
    pos = np.array([[0.0, 0.0], [0.0, float(step)], [float(step), 0.0], [float(step), float(step)]], dtype=np.float64)
    full_h, full_w = step + h, step + w
    base = rng.poisson(3.0, size=(5, full_h, full_w)).astype(np.float32) * 0.002
    base[2] -= 0.004  # Only middle slice negative; outer slices touch 0.0
    pos_sub = pos + np.array([[0.0, 0.0], [0.25, 0.35], [0.15, 0.45], [0.35, 0.25]])
    vols = [base[:, int(r) : int(r) + h, int(c) : int(c) + w].copy() for r, c in pos]

    a, b, _, _ = _phase_engines(
        tmp_path,
        vols,
        pos_sub,
        modality="quantitative_phase",
        vignetting_mode="none",
        equalize_exposure=False,
        blend_mode="poisson",
    )
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=0)

    # Also verify direct assemble_tiles_stitch: a single NaN on z=0 must not alter z=1..4!
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch

    clean_out, _ = assemble_tiles_stitch(vols, pos_sub, mode="poisson", device="cpu")
    dirty_vols = [v.copy() for v in vols]
    dirty_vols[0][0, 10, 10] = np.nan
    dirty_out, _ = assemble_tiles_stitch(dirty_vols, pos_sub, mode="poisson", device="cpu")
    np.testing.assert_allclose(dirty_out[1:], clean_out[1:], atol=1e-6, rtol=0)


def test_phase21_ultra_low_photon_haar_noise_and_bounded_resident_budget(tmp_path):
    """R-05, R-06, R-09: Ultra-low-photon sigma != 0, bounded compressed-TIFF LRU, and no coarse focus regression."""
    import tifffile

    from image_stitcher.tile_stitching.photometry_equalizer import _estimate_hf_noise_sigma
    from image_stitcher.tile_stitching.streaming_pipeline import (
        LazyZTileReader,
        _select_focus_z_slab_with_info,
    )

    rng = np.random.default_rng(909)
    for lam in (0.003, 0.01, 0.02):
        planes = [rng.poisson(lam, size=(256, 256)).astype(np.float32) for _ in range(4)]
        est = _estimate_hf_noise_sigma(planes)
        theory = float(np.sqrt(lam))
        assert abs(est - theory) / theory < 0.20, f"lam={lam}: est={est:.4f} vs theory={theory:.4f}"

    # R-05 / P1-07: True single-IFD compressed volumetric TIFFs share ONE global budget across calibration & fusion,
    # and a single volume exceeding budget is never retained.
    from image_stitcher.tile_stitching.streaming_pipeline import (
        SingleIfdBudgetCache,
        _calibration_reader,
    )

    paths = []
    for k in range(3):
        p = tmp_path / f"comp_{k}.tif"
        vol = np.full((16, 64, 64), k + 1, dtype=np.uint16)
        tifffile.imwrite(
            str(p),
            vol,
            volumetric=True,
            compression="deflate",
            photometric="minisblack",
            metadata={"axes": "ZYX"},
        )
        with tifffile.TiffFile(str(p)) as tf:
            assert len(tf.pages) == 1
        paths.append(p)
    one_vol_bytes = 16 * 64 * 64 * 2
    shared = SingleIfdBudgetCache(budget_bytes=one_vol_bytes)
    with _calibration_reader(paths[0], 16, shared) as read0:
        _ = read0(0)
    assert len(shared) == 1 and shared.total_bytes == one_vol_bytes
    with LazyZTileReader(paths, z_dim=16, shared_resident=shared) as reader:
        for k in range(3):
            _ = reader.get_slice(k, 0)
            assert shared.total_bytes <= one_vol_bytes
            assert all(acc._decoded_vol is None for acc in reader._accessors)
        assert len(shared) <= 1
    # Oversized single volume (budget < one_vol_bytes) must NEVER stay pinned in cache
    tiny_budget = SingleIfdBudgetCache(budget_bytes=one_vol_bytes // 2)
    with LazyZTileReader(paths[:1], z_dim=16, shared_resident=tiny_budget) as reader:
        s0 = reader.get_slice(0, 0)
        assert float(s0[0, 0]) == 1.0
        assert tiny_budget.total_bytes == 0 and len(tiny_budget) == 0
        assert reader._accessors[0]._decoded_vol is None

    # R-06: Staggered coarse focus preserves original baseline hits (Z=14 on 208-slice stack)
    fpaths = []
    for k in range(4):
        p = tmp_path / f"focus_{k}.tif"
        vol = np.zeros((208, 48, 48), dtype=np.float32)
        if k != 2:  # rep_pos=2 is blank; others peak at Z=14
            yy, xx = np.mgrid[:48, :48].astype(np.float32)
            vol[14] = np.sin(0.5 * yy) * np.cos(0.5 * xx)
        tifffile.imwrite(str(p), vol, photometric="minisblack", metadata={"axes": "ZYX"})
        fpaths.append(p)
    z0, z1, fallback = _select_focus_z_slab_with_info(fpaths, z_dim=208, max_reg_slices=11)
    assert not fallback and z0 <= 14 < z1, f"Missed Z=14: got [{z0}, {z1})"


def test_phase22_identifiable_stray_dc_nonneg_focus_haar_fill_and_cufft(tmp_path):
    """Phase 2.2: Weak periodic stray retention, flat-DC guard, explicit fluor nonneg parity,
    scalar dark field, 208/208 sparse focus, non-unit Haar gain, per-slice fill parity, and cuFFT bound."""
    from image_stitcher.tile_stitching import run_tile_stitching
    from image_stitcher.tile_stitching.photometry_equalizer import _estimate_hf_noise_sigma
    from image_stitcher.tile_stitching.seam_blending import assemble_tiles_stitch
    from image_stitcher.tile_stitching.streaming_pipeline import _select_focus_slab_generic

    # 1. P1-01: Weak (A=10), medium (A=25), strong (A=100) periodic signal paired retention >= 95%
    pos = np.array([(96 * i, 96 * j) for i in range(3) for j in range(5)], dtype=np.float64)
    y, x = np.mgrid[:128, :128].astype(np.float64)
    halo = 85.0 * np.exp(-((y / 63.5 - 0.45) ** 2 / 0.45 + (x / 63.5 - 1.6) ** 2 / 0.35))
    halo -= float(halo.min())

    def _pat(hh: int, ww: int) -> np.ndarray:
        yy, xx = np.mgrid[:hh, :ww].astype(np.float64)
        return np.cos(2.0 * np.pi * yy / 96.0 + 0.4) * np.cos(2.0 * np.pi * xx / 96.0 + 0.7)

    def _run_amp(amp: float) -> np.ndarray:
        tiles = [(350.0 + halo + amp * _pat(128, 128) + 5.0 * k).astype(np.float32) for k in range(-7, 8)]
        return run_tile_stitching(tiles, pos, register=False, modality="fluorescence", device="cpu")["outputs"]["image"]

    base_out = _run_amp(0.0)
    u = _pat(*base_out.shape)
    u -= float(u.mean())
    for amp in (10.0, 25.0, 100.0):
        out_a = _run_amp(amp)
        ret = float(np.sum((out_a - base_out) * u) / (amp * np.sum(u * u)))
        assert ret >= 0.95, f"Periodic retention failed for A={amp}: {ret:.4f}"

    # 2. P1-02: Unknown DC preserved on flat dense tissue (15 tiles with single bright tile, and 4 tiles)
    dense15 = [np.full((128, 128), 550.0, dtype=np.float32) for _ in range(len(pos))]
    dense15[0][40:80, 40:80] += 850.0
    res15 = run_tile_stitching(dense15, pos, register=False, modality="fluorescence", device="cpu")
    assert float(res15["diagnostics"]["dark_offset"].min()) == 0.0

    pos4 = np.array([[0.0, 0.0], [0.0, 96.0], [96.0, 0.0], [96.0, 96.0]], dtype=np.float64)
    dense4 = [np.full((128, 128), 550.0, dtype=np.float32) for _ in range(4)]
    res4 = run_tile_stitching(dense4, pos4, register=False, modality="fluorescence", device="cpu")
    assert float(res4["diagnostics"]["dark_offset"].min()) == 0.0

    # Scalar dark_field supported cleanly in Python API (float and 0-D ndarray)
    for sc in (10.0, np.array(10.0)):
        r_sc = run_tile_stitching(dense4, pos4, register=False, modality="fluorescence", dark_field=sc, device="cpu")
        np.testing.assert_allclose(r_sc["diagnostics"]["dark_offset"], 10.0, atol=1e-5)

    # 3. P1-03: Explicit fluorescence non-negativity parity between RAM and Streaming
    p103_dir = tmp_path / "p103"
    p103_dir.mkdir()
    v_fl = np.full((5, 96, 112), 100.0, dtype=np.float32)
    v_fl[:, :23, :32] = 97.0
    v_fl[:, 43:46, 41:46] = 0.0
    pos_fl = np.array([[0.0, 0.0], [0.0, 78.4], [71.75, 0.0], [71.75, 78.4]], dtype=np.float64)
    ram_fl, str_fl, _, _ = _phase_engines(
        p103_dir,
        [v_fl.copy() for _ in range(4)],
        pos_fl,
        modality="fluorescence",
        vignetting_mode="none",
        equalize_exposure=False,
        blend_mode="poisson",
    )
    assert float(ram_fl.min()) >= 0.0 and float(str_fl.min()) >= 0.0
    np.testing.assert_allclose(ram_fl, str_fl, atol=1e-5, rtol=0)

    # 4. P2-05: Uncovered fill parity across RAM and Streaming for Z-varying baseline phase
    p205_dir = tmp_path / "p205"
    p205_dir.mkdir()
    vols_ramp = [np.stack([np.full((64, 64), 1.333 + 0.001 * z, dtype=np.float32) for z in range(5)]) for _ in range(2)]
    pos_diag = np.array([[0.0, 0.0], [20.0, 48.0]], dtype=np.float64)
    ram_u, str_u, _, _ = _phase_engines(
        p205_dir,
        vols_ramp,
        pos_diag,
        modality="quantitative_phase",
        vignetting_mode="none",
        equalize_exposure=False,
        blend_mode="overlap_cosine",
        crop_to_valid=False,
    )
    np.testing.assert_allclose(ram_u, str_u, atol=1e-5, rtol=0)

    # 5. P2-02: Exhaustive 208-slice sparse focus hit rate when representative tile 2 is blank
    hits = 0
    for tz in range(208):

        def _cb(tid: int, zs, _dim: int, target: int = tz) -> np.ndarray:
            if tid == 2:
                return np.zeros(len(zs), dtype=np.float64)
            return np.array([10.0 if int(z) == target else 0.0 for z in zs], dtype=np.float64)

        s0, s1, fb = _select_focus_slab_generic(4, 208, _cb, max_reg_slices=11)
        if (not fb) and s0 <= tz < s1:
            hits += 1
    assert hits == 208, f"Expected 208/208 sparse focus hits, got {hits}/208"

    # 6. P2-03: Non-unit digital gain ultra-low-photon Haar noise scale
    rng = np.random.default_rng(2026)
    for gain in (0.1, 1.0, 10.0, 256.0):
        planes = [(gain * rng.poisson(0.01, size=(256, 256))).astype(np.float32) for _ in range(4)]
        est = _estimate_hf_noise_sigma(planes)
        theory = gain * 0.1
        assert abs(est - theory) / theory < 0.15, f"gain={gain}: est={est:.4f} vs theory={theory:.4f}"

    # 7. P1-08: Dynamic moving NaN islands on large canvas must not accumulate cuFFT plans
    if torch.cuda.is_available():
        torch.backends.cuda.cufft_plan_cache.clear()
        pos2 = np.array([[0.0, 0.0], [0.0, 512.0]], dtype=np.float64)
        a0 = np.full((256, 512), 10.0, dtype=np.float32)
        a1 = np.full((256, 512), 20.0, dtype=np.float32)
        for z in range(24):
            m0 = a0.copy()
            m0[:, 50 + z * 8 : 53 + z * 8] = np.nan
            assemble_tiles_stitch([m0, a1], pos2, mode="poisson", device="cuda:0")
        assert torch.backends.cuda.cufft_plan_cache.size == 0


@pytest.mark.parametrize("rows,cols", [(2, 2), (3, 5)])
def test_periodic_dense_dark_details_survive_uncalibrated_floor(rows, cols):
    y, x = np.mgrid[:128, :128]
    radius = np.hypot((y - 64 + 48) % 96 - 48, (x - 64 + 48) % 96 - 48)
    tile = np.where(radius < 40, 1400, 550).astype("f")
    tile[radius < 2.5] = 5
    pos = np.array([(96 * i, 96 * j) for i in range(rows) for j in range(cols)])
    result = stitch_tiles(
        [tile.copy() for _ in pos], positions=pos, register=False, modality="fluorescence", device="cpu"
    )
    np.testing.assert_allclose(result["diagnostics"]["dark_offset"], 0, atol=1e-5)
    np.testing.assert_allclose(result["outputs"]["image"][:128, :128], tile, atol=0.001, rtol=0)


def test_single_ifd_eviction_releases_volume_behind_focus_slab(tmp_path, monkeypatch):
    import weakref

    import tifffile

    from image_stitcher.tile_stitching import streaming_pipeline as stream

    vol = np.broadcast_to(np.arange(24, dtype=np.uint16)[:, None, None], (24, 64, 64)).copy()
    paths = [tmp_path / f"v{i}.tif" for i in range(4)]
    for i, path in enumerate(paths):
        tifffile.imwrite(path, vol + i, volumetric=True, compression="deflate", photometric="minisblack")
    monkeypatch.setattr(stream, "_DEFAULT_RESIDENT_BUDGET_BYTES", 3 * vol.nbytes)
    store = stream.SingleIfdBudgetCache.store
    estimate = stream.estimate_vignetting
    volumes = []
    at_calibration = []

    def watch_store(cache, path, array):
        volumes.append(weakref.ref(array))
        return store(cache, path, array)

    def watch_calibration(*args, **kwargs):
        at_calibration.append(sum(ref() is not None for ref in volumes))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(stream.SingleIfdBudgetCache, "store", watch_store)
    monkeypatch.setattr(stream, "estimate_vignetting", watch_calibration)
    out = tmp_path / "mosaic.tif"
    stream.run_streaming_3d_stitching(
        paths, out, positions=[[0, 0], [0, 48], [48, 0], [48, 48]], register=False, device="cpu",
        modality="fluorescence", vignetting_mode="none", equalize_exposure=False, blend_mode="overlap_cosine",
    )
    assert at_calibration and 0 < max(at_calibration) <= 3
    assert all(ref() is None for ref in volumes)
    assert len(volumes) < 2 * len(paths) + 2 * len(vol)
    np.testing.assert_array_equal(tifffile.imread(out)[:, 0, 0], np.arange(len(vol)))


def test_sparse_focus_survives_fixed_pattern_and_read_noise(tmp_path):
    import tifffile

    from image_stitcher.tile_stitching import streaming_pipeline as stream

    rng = np.random.default_rng(22)
    y, x = np.mgrid[:96, :96]
    peak = (100 * np.sin(0.5 * y) * np.cos(0.5 * x)).astype("f")
    volumes = [rng.normal(100, 0.01, (208, 96, 96)).astype("f") for _ in range(4)]
    for k in (0, 1, 3):
        volumes[k][17] += peak
    paths = [tmp_path / f"focus{i}.tif" for i in range(4)]
    for path, v in zip(paths, volumes, strict=True):
        tifffile.imwrite(path, v, photometric="minisblack")
    slab = stream.select_focus_z_slab_from_volumes(volumes, border_crop_px=0)
    assert slab == stream._select_focus_z_slab_with_info(paths, z_dim=208)
    assert not slab[2] and slab[0] <= 17 < slab[1]

    # 同一固定图案覆盖每个视野，唯一空白视野从中间换到首位仍须命中。
    fixed = rng.normal(100, 0.01, (96, 96)).astype("f")
    for k, volume in enumerate(volumes):
        volume[:] = fixed
        if k != 0:
            volume[17] += peak
    start, stop, fallback = stream.select_focus_z_slab_from_volumes(volumes)
    assert not fallback and start <= 17 < stop

    for background, blank in (((0.01,) * 4, 0), ((0.01,) * 4, 2), ((0.0, 0.0, 0.01, 0.0), 2)):
        for target in range(208):

            def score(tid, zs, dim, target=target, background=background, blank=blank):
                return np.array([background[tid] + 100 * float(tid != blank and z == target) for z in zs])

            start, stop, fallback = stream._select_focus_slab_generic(4, 208, score)
            assert not fallback and start <= target < stop

    _, _, fallback = stream._select_focus_slab_generic(4, 208, lambda tid, zs, dim: np.full(len(zs), 0.01))
    assert fallback


def test_stationary_field_uses_area_resize_pixel_centers():
    """非正方形视野缩至 192² 后，两个采集步距都恰为 144 个缩略像素。"""
    import cv2

    from image_stitcher.tile_stitching.flatfield_correction import _stationary_contrast_field

    y, x = np.mgrid[:320, :512]
    sample = 100 * np.cos(2 * np.pi * y / 240 + 0.4) * np.cos(2 * np.pi * x / 384 + 0.7)
    stray = 85 * np.exp(-((y / 160 - 0.45) ** 2 / 0.45 + (x / 256 - 1.6) ** 2 / 0.35))
    positions = np.array([[0, 0], [0, 384], [240, 0], [240, 384]])

    def estimate(field):
        small = cv2.resize(field, (192, 192), interpolation=cv2.INTER_AREA)
        return _stationary_contrast_field(small, positions, field.shape)

    baseline = estimate(stray)
    assert np.ptp(baseline) > 10
    np.testing.assert_allclose(estimate(stray + sample), baseline, atol=1e-4, rtol=0)
