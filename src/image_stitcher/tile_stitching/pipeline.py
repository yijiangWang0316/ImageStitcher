"""2D/3D 全模态显微图像物理拼接主流程编排器。

完整串联 6 个物理阶段（零神经网络权重、全透明诊断输出）：
- 阶段 0：边缘伪影预裁切、成像模态自动判别、四向扫描拓扑自动判别（光栅/蛇形/逆顺螺旋）；
- 阶段 1：多模态平场暗角（手动/自动多项式/对数极坐标）或加性背景碗面初估计；
- 阶段 2：GPU/CPU 尺度不变 2D/3D DoG/梯度 FFT-NCC + 解析 Legendre 亚像素 RBNCC 配准；
- 阶段 3：2D/3D 各向异性多尺度 Huber IRLS 弹簧网络全局位姿平差；
- 阶段 3.5：基于精确亚像素重叠几何的样本无关暗角比值 / 加性偶基底碗面二次精修；
- 阶段 4：模态感知全局乘性对数增益或三维 Z 平滑逐层加性基线均衡；
- 阶段 5：升余弦羽化 / 多频段金字塔 / 幺正傅里叶能量守恒 C² 屏蔽泊松无缝融合与智能边角回填。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .flatfield_correction import (
    apply_vignetting_correction,
    estimate_additive_bowl_from_overlaps,
    estimate_vignetting,
    estimate_vignetting_from_overlaps,
)
from .grid_layout import (
    SUPPORTED_SCAN_ORDERS,
    build_nominal_grid_positions,
    cast_to_target_dtype,
    infer_grid_shape,
    largest_inscribed_valid_bbox,
    unpack_tiles,
)
from .modality import (
    MODALITY_FLUORESCENCE,
    MODALITY_QUANTITATIVE_PHASE,
    detect_imaging_modality,
    get_modality_policy,
    resolve_blend_mode,
)
from .periodic_dewrap import (
    PeriodicRieszDewrapPlan,
    aggregate_per_slice_riesz_diagnostics,
    evaluate_and_build_periodic_riesz_plan,
    evaluate_slice_periodic_riesz,
)
from .photometry_equalizer import apply_photometry, equalize_photometry
from .pose_optimization import optimize_pose_graph
from .registration_3d import register_overlapping_tiles, resolve_auto_scan_order, score_scan_topology
from .seam_blending import assemble_tiles_stitch
from .streaming_pipeline import select_focus_z_slab_from_volumes


def _interp_volume_slice(vol: np.ndarray, z_src: float) -> tuple[np.ndarray, bool]:
    """按连续实数层坐标 `z_src` 线性插值抽取 3D 体栈单层，返回 `(plane_f32, in_bounds)`。

    边界有效性规则 `-0.5 <= z_src <= (z_dim - 1) + 0.5` 与 `LazyZTileReader.get_interpolated_slice` 严格一致。
    """
    z_dim = int(vol.shape[0])
    in_bounds = (-0.5 <= float(z_src)) and (float(z_src) <= float(z_dim - 1) + 0.5)
    z_clamped = float(np.clip(z_src, 0.0, float(z_dim - 1)))
    z0 = int(np.floor(z_clamped))
    z1 = min(z0 + 1, z_dim - 1)
    wz = z_clamped - float(z0)
    if wz < 1e-4 or z1 == z0:
        return np.asarray(vol[z0], dtype=np.float32), in_bounds
    p0 = np.asarray(vol[z0], dtype=np.float32)
    p1 = np.asarray(vol[z1], dtype=np.float32)
    return ((1.0 - wz) * p0 + wz * p1).astype(np.float32), in_bounds


def run_tile_stitching(
    tiles: Sequence[np.ndarray] | np.ndarray,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    *,
    grid_shape: tuple[int, int] | None = None,
    grid_cols: int = 0,
    overlap: float | tuple[float, float] = 0.15,
    step_hw: tuple[float, float] | None = None,
    scan_order: str = "raster",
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
    max_shift_px: float = 24.0,
    max_shift_z: int = 4,
    min_overlap_px: int = 10,
    min_rbncc: float = 0.25,
    min_psr: float = 6.0,
    stage_prior_weight: float = 1e-3,
    huber_clip_px: float = 2.5,
    huber_clip_z: float = 1.0,
    equalize_exposure: bool = True,
    photometry_mode: str = "auto",
    blend_mode: str = "feather",
    feather_fraction: float = 0.20,
    pyramid_levels: int = 5,
    baseline_mode: str = "preserve",
    fill_mode: str = "auto",
    crop_to_valid: bool = False,
    output_dtype: str | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """执行完整 2D/3D 全模态多视野显微图像物理拼接流程，返回拼接图、标量指标与详尽诊断信息。"""
    if baseline_mode not in {"preserve", "zero"}:
        raise ValueError(f"不支持的暗底基线模式 baseline_mode={baseline_mode!r}")
    if fill_mode not in {"auto", "zero", "median"}:
        raise ValueError(f"不支持的边角填充模式 fill_mode={fill_mode!r}")
    if scan_order not in SUPPORTED_SCAN_ORDERS:
        raise ValueError(f"不支持的扫描顺序 scan_order={scan_order!r}")

    raw_tiles, orig_dtype = unpack_tiles(tiles)
    n_tiles = len(raw_tiles)
    is_3d = raw_tiles[0].ndim == 3
    raw_h, raw_w = raw_tiles[0].shape[-2], raw_tiles[0].shape[-1]

    # 阶段 0a：可选外缘裁边（用于剔除 3D PGT / ODT 断层重建边界卷绕伪影）
    crop = int(border_crop_px)
    if crop < 0 or 2 * crop >= min(raw_h, raw_w) - 16:
        raise ValueError(f"裁边宽度 border_crop_px={crop} 超出单视野尺寸 ({raw_h}, {raw_w}) 合法范围")
    if crop > 0:
        if is_3d:
            tile_list = [t[:, crop:-crop, crop:-crop] for t in raw_tiles]
        else:
            tile_list = [t[crop:-crop, crop:-crop] for t in raw_tiles]
    else:
        tile_list = raw_tiles
    tile_hw = (tile_list[0].shape[-2], tile_list[0].shape[-1])

    # 阶段 0b：自动识别成像模态，并取出该模态对应的显式物理策略配置（详见 modality.py）
    resolved_modality, mod_stats = detect_imaging_modality(tile_list) if modality == "auto" else (modality, {})
    modality_policy = get_modality_policy(resolved_modality)

    # 阶段 0c：构建标称载物台坐标，并在 scan_order="auto" 时执行四向拓扑互相关竞争判别
    topology_check: dict[str, Any] = {"requested_scan_order": scan_order}
    resolved_scan_order = scan_order
    if positions is None:
        resolved_grid = grid_shape if grid_shape is not None else infer_grid_shape(n_tiles, grid_cols=grid_cols)
        if resolved_grid[0] * resolved_grid[1] != n_tiles:
            raise ValueError(f"网格尺寸 grid_shape={resolved_grid} 与输入视野数 {n_tiles} 不匹配")

        # 若启用了边界预裁切且未显式传入步距，仍以原始视野物理尺寸换算载物台步进距离
        eff_step_hw = step_hw
        if eff_step_hw is None and crop > 0:
            if isinstance(overlap, (tuple, list)):
                ov_y, ov_x = float(overlap[0]), float(overlap[1])
            else:
                ov_y = ov_x = float(overlap)
            eff_step_hw = (raw_h * (1.0 - ov_y), raw_w * (1.0 - ov_x))

        if scan_order == "auto" and resolved_grid[0] >= 2 and resolved_grid[1] >= 2:
            resolved_scan_order, nominal_xy, auto_info = resolve_auto_scan_order(
                tile_list,
                resolved_grid,
                tile_hw,
                overlap=overlap,
                step_hw=eff_step_hw,
                modality=resolved_modality,
                max_shift_px=max_shift_px,
                device=device,
            )
            topology_check.update(auto_info)
        else:
            resolved_scan_order = "raster" if scan_order == "auto" else scan_order
            nominal_xy = build_nominal_grid_positions(
                resolved_grid, tile_hw, overlap=overlap, scan_order=resolved_scan_order, step_hw=eff_step_hw
            )
            topology_check["resolved_scan_order"] = resolved_scan_order
        nominal_pos = (
            np.column_stack([np.zeros(n_tiles, dtype=np.float64), nominal_xy]) if (is_3d and align_z) else nominal_xy
        )
    else:
        pos_in = np.asarray(positions, dtype=np.float64)
        if pos_in.ndim != 2 or pos_in.shape[0] != n_tiles or pos_in.shape[1] not in (2, 3):
            raise ValueError(f"positions 形状必须为 ({n_tiles}, 2) 或 ({n_tiles}, 3)，当前为 {pos_in.shape}")
        if is_3d and align_z and pos_in.shape[1] == 2:
            nominal_pos = np.column_stack([np.zeros(n_tiles, dtype=np.float64), pos_in])
        elif (not is_3d or not align_z) and pos_in.shape[1] == 3:
            nominal_pos = pos_in[:, 1:3]
        else:
            nominal_pos = pos_in
        topology_check["resolved_scan_order"] = "explicit_positions"

    # 阶段 1：多模态平场暗角与加性背景碗面初校正
    vig_profile = estimate_vignetting(
        tile_list,
        mode=vignetting_mode,
        modality=resolved_modality,
        normalization=shading_normalization,
        bounds=shading_bounds,
        estimate_dark=estimate_dark,
        flat_field=flat_field,
        dark_field=dark_field,
    )
    corrected_tiles = [apply_vignetting_correction(t, vig_profile) for t in tile_list]

    # 阶段 2 与阶段 3：GPU/CPU 2D/3D 尺度不变 RBNCC 相邻配准 + 多尺度 Huber 弹簧网络位姿图平差
    if register and n_tiles > 1:
        links = register_overlapping_tiles(
            corrected_tiles,
            nominal_pos,
            modality=resolved_modality,
            align_z=(is_3d and align_z),
            max_shift_px=max_shift_px,
            max_shift_z=max_shift_z,
            min_overlap_px=min_overlap_px,
            min_rbncc=min_rbncc,
            min_psr=min_psr,
            device=device,
        )
        # 若用户显式指定的扫描拓扑得分极低，自动对比其他拓扑并写入诊断建议（不擅自覆盖用户选择）
        if (
            positions is None
            and scan_order in {"raster", "snake", "spiral", "spiral_ccw", "spiral_cw"}
            and resolved_grid[0] >= 2
            and resolved_grid[1] >= 2
        ):
            mean_curr = float(np.mean([lk.rbncc for lk in links])) if links else 0.0
            if mean_curr < 0.15:
                alt_pool = (
                    ("raster", "snake", "spiral_ccw", "spiral_cw")
                    if (resolved_grid[0] >= 3 or resolved_grid[1] >= 3)
                    else ("raster", "snake")
                )
                norm_req = "spiral_ccw" if scan_order == "spiral" else scan_order
                best_alt_order = None
                best_alt_score = 0.0
                for alt_order in alt_pool:
                    if alt_order == norm_req:
                        continue
                    alt_pos = build_nominal_grid_positions(
                        resolved_grid, tile_hw, overlap=overlap, scan_order=alt_order, step_hw=eff_step_hw
                    )
                    alt_score = score_scan_topology(
                        corrected_tiles, alt_pos, modality=resolved_modality, max_shift_px=max_shift_px, device=device
                    )
                    if alt_score > best_alt_score:
                        best_alt_score = alt_score
                        best_alt_order = alt_order
                if best_alt_order is not None and best_alt_score > max(3.0 * mean_curr, 0.25):
                    topology_check["warning"] = (
                        f"指定的 scan_order={scan_order!r} 平均互相关仅 {mean_curr:.3f}，"
                        f"而 {best_alt_order!r} 达到 {best_alt_score:.3f}，建议改用 {best_alt_order!r} 或 'auto'。"
                    )
                    topology_check["alternate_scan_order"] = best_alt_order
                    topology_check["alternate_score"] = best_alt_score

        pose = optimize_pose_graph(
            nominal_pos,
            links,
            stage_prior_weight=stage_prior_weight,
            huber_clip_px=huber_clip_px,
            huber_clip_z=huber_clip_z,
        )
        opt_positions = pose.positions
        loop_rms = pose.loop_residual_rms
        loop_rms_xy = pose.loop_residual_rms_xy
        loop_rms_z = pose.loop_residual_rms_z
        clipped_links = pose.clipped_links
        pose_diag = pose.diagnostics
    else:
        links = (
            register_overlapping_tiles(
                corrected_tiles,
                nominal_pos,
                modality=resolved_modality,
                align_z=False,
                max_shift_px=max_shift_px,
                min_overlap_px=min_overlap_px,
                min_rbncc=min_rbncc,
                min_psr=min_psr,
                device=device,
            )
            if (equalize_exposure and n_tiles > 1)
            else []
        )
        opt_positions = nominal_pos.copy()
        loop_rms = loop_rms_xy = loop_rms_z = 0.0
        clipped_links = 0
        pose_diag = {"num_links": len(links), "valid_links": sum(1 for lk in links if lk.valid)}

    # 阶段 3.5：利用精确亚像素重叠几何，对荧光暗角与无标记定量相位做样本无关精修
    # - 荧光宽场连续背景大拼图开启经验贝叶斯线性灯源偏心斜坡估计；
    # - 定量相位（有效配准边 >= 2 或 register=False 且传入显式 positions）执行逐轴、逐 Z 层 2D Riesz 门控，
    #   并在已拥有的去卷绕缓冲区内就地扣除重叠精修碗面（与去卷绕启用状态彻底解耦，绝不修改调用方原数组）。
    riesz_diag: dict[str, Any] = {"enabled": False, "active_axes_tb_lr": [False, False], "reason": "not_applicable"}
    valid_link_count = sum(1 for lk in links if lk.valid)
    has_trusted_phase_geom = bool((register and valid_link_count >= 2) or ((not register) and (positions is not None)))
    pre_z_aligned = False
    tile_weights_per_z: np.ndarray | None = None

    if (
        resolved_modality == MODALITY_FLUORESCENCE
        and flat_field is None
        and vignetting_mode != "none"
        and register
        and valid_link_count >= 2
    ):
        is_sparse_bg = bool(vig_profile.diagnostics.get("sparse_dark_bg", False))
        vig_profile = estimate_vignetting_from_overlaps(
            tile_list,
            opt_positions,
            dark_offset=vig_profile.dark_offset,
            mode=vig_profile.mode,
            modality=resolved_modality,
            normalization=shading_normalization,
            bounds=shading_bounds,
            include_linear_tilt=(not is_sparse_bg),
        )
        # 先释放旧副本再重新校正，避免两份大三维体同时驻留主内存
        del corrected_tiles
        corrected_tiles = [apply_vignetting_correction(t, vig_profile) for t in tile_list]
    elif (
        resolved_modality == MODALITY_QUANTITATIVE_PHASE
        and vig_profile.correction_kind == "additive"
        and flat_field is None
        and vignetting_mode != "none"
        and n_tiles >= 2
        and has_trusted_phase_geom
    ):
        del corrected_tiles
        if not is_3d:
            riesz_plan, dewrapped_2d, riesz_diag = evaluate_and_build_periodic_riesz_plan(
                raw_tiles, opt_positions, border_crop_px=crop, device=device
            )
            if riesz_plan is not None and dewrapped_2d is not None:
                vig_profile = estimate_additive_bowl_from_overlaps(
                    dewrapped_2d,
                    opt_positions,
                    modality=resolved_modality,
                    normalization=shading_normalization,
                )
                corrected_tiles = [
                    apply_vignetting_correction(p, vig_profile, inplace=True) for p in dewrapped_2d
                ]
            else:
                vig_profile = estimate_additive_bowl_from_overlaps(
                    tile_list,
                    opt_positions,
                    modality=resolved_modality,
                    normalization=shading_normalization,
                )
                corrected_tiles = [apply_vignetting_correction(t, vig_profile) for t in tile_list]
        else:
            z_dim = int(raw_tiles[0].shape[0])
            slab_start, slab_end, _ = select_focus_z_slab_from_volumes(
                raw_tiles, border_crop_px=crop, max_reg_slices=11
            )
            slab_depth = max(1, slab_end - slab_start)
            n_avg = min(5, slab_depth)
            mid_start = slab_start + (slab_depth - n_avg) // 2
            mid_end = mid_start + n_avg

            if align_z and opt_positions.shape[1] == 3:
                pos_z_c = opt_positions[:, 0] - float(np.median(opt_positions[:, 0]))
            else:
                pos_z_c = np.zeros(n_tiles, dtype=np.float64)
            has_z_shift_eff = bool(np.max(np.abs(pos_z_c)) >= 1e-4)

            z_aligned_means = [np.zeros(tile_hw, dtype=np.float32) for _ in range(n_tiles)]
            owned_tiles: list[np.ndarray] | None = None
            if min(raw_h, raw_w) >= 64:
                shared_plan = PeriodicRieszDewrapPlan(raw_h, raw_w, device=device)
                slice_records: list[tuple[int, dict[str, Any]]] = []
                tw_z_mat = np.ones((z_dim, n_tiles), dtype=np.float32) if has_z_shift_eff else None

                for z_out in range(z_dim):
                    raw_z: list[np.ndarray] = []
                    for k in range(n_tiles):
                        if has_z_shift_eff:
                            pk, in_b = _interp_volume_slice(raw_tiles[k], float(z_out) - float(pos_z_c[k]))
                            assert tw_z_mat is not None
                            tw_z_mat[z_out, k] = 1.0 if in_b else 1e-3
                        else:
                            pk = np.asarray(raw_tiles[k][z_out], dtype=np.float32)
                        raw_z.append(pk)

                    use_tb, use_lr, cleaned_c, s_diag = evaluate_slice_periodic_riesz(
                        raw_z, opt_positions, border_crop_px=crop, plan=shared_plan
                    )
                    slice_records.append((z_out, s_diag))

                    if (use_tb or use_lr) and cleaned_c is not None:
                        if owned_tiles is None:
                            # 仅在确实有 Z 层启用去卷绕时才惰性分配整卷缓冲，干净体栈零额外拷贝
                            owned_tiles = [
                                np.empty((z_dim, tile_hw[0], tile_hw[1]), dtype=np.float32) for _ in range(n_tiles)
                            ]
                            for zp in range(z_out):
                                for k in range(n_tiles):
                                    if has_z_shift_eff:
                                        prev_p, _ = _interp_volume_slice(raw_tiles[k], float(zp) - float(pos_z_c[k]))
                                        owned_tiles[k][zp] = prev_p[crop:-crop, crop:-crop] if crop > 0 else prev_p
                                    else:
                                        owned_tiles[k][zp] = np.asarray(tile_list[k][zp], dtype=np.float32)
                        for k in range(n_tiles):
                            owned_tiles[k][z_out] = cleaned_c[k]
                        if mid_start <= z_out < mid_end:
                            for k in range(n_tiles):
                                z_aligned_means[k] += cleaned_c[k]
                    else:
                        if owned_tiles is not None:
                            for k in range(n_tiles):
                                owned_tiles[k][z_out] = raw_z[k][crop:-crop, crop:-crop] if crop > 0 else raw_z[k]
                        if mid_start <= z_out < mid_end:
                            for k in range(n_tiles):
                                z_aligned_means[k] += raw_z[k][crop:-crop, crop:-crop] if crop > 0 else raw_z[k]

                riesz_diag = aggregate_per_slice_riesz_diagnostics(
                    slice_records, total_z_slices=z_dim, band_px=shared_plan.band_px
                )
            else:
                tw_z_mat = None
                riesz_diag = {
                    "enabled": False,
                    "scope": "per_z_slice",
                    "active_axes_tb_lr": [False, False],
                    "reason": "tile_too_small",
                }
                for z_out in range(mid_start, mid_end):
                    for k in range(n_tiles):
                        if has_z_shift_eff:
                            pk, _ = _interp_volume_slice(tile_list[k], float(z_out) - float(pos_z_c[k]))
                        else:
                            pk = np.asarray(tile_list[k][z_out], dtype=np.float32)
                        z_aligned_means[k] += pk

            for k in range(n_tiles):
                z_aligned_means[k] /= float(n_avg)

            vig_profile = estimate_additive_bowl_from_overlaps(
                z_aligned_means,
                opt_positions,
                modality=resolved_modality,
                normalization=shading_normalization,
            )
            del z_aligned_means

            if owned_tiles is not None:
                # 在独占的去卷绕三维缓冲区内就地扣除碗面，避免两份完整三维体同时驻留内存
                corrected_tiles = [
                    apply_vignetting_correction(vol, vig_profile, inplace=True) for vol in owned_tiles
                ]
                if has_z_shift_eff and tw_z_mat is not None:
                    pre_z_aligned = True
                    tile_weights_per_z = tw_z_mat
            else:
                corrected_tiles = [apply_vignetting_correction(t, vig_profile) for t in tile_list]

    pos_for_stage45 = opt_positions[:, 1:3] if (pre_z_aligned and opt_positions.shape[1] == 3) else opt_positions

    # 阶段 4：模态感知全局光度增益或加性逐层基线均衡（就地修改内部副本，绝不修改调用方原数组且省去整卷内存拷贝）
    if equalize_exposure and n_tiles > 1:
        phot = equalize_photometry(
            corrected_tiles,
            pos_for_stage45,
            links,
            mode=photometry_mode,
            modality=resolved_modality,
        )
        equalized_tiles = apply_photometry(corrected_tiles, phot, inplace=True)
        gains = phot.gains
        offsets = phot.offsets
        phot_rms = phot.residual_rms
        phot_mode_used = phot.mode
    else:
        equalized_tiles = corrected_tiles
        gains = np.ones(n_tiles, dtype=np.float32)
        offsets = np.zeros(n_tiles, dtype=np.float32)
        phot_rms = 0.0
        phot_mode_used = "none"

    # 阶段 5：GPU/CPU 2D/3D 亚像素接缝融合
    resolved_blend_mode = resolve_blend_mode(
        blend_mode,
        resolved_modality,
        n_tiles=n_tiles,
        is_sparse_bg=bool(vig_profile.diagnostics.get("sparse_dark_bg", False)),
    )
    canvas_float, weight_map = assemble_tiles_stitch(
        equalized_tiles,
        pos_for_stage45,
        feather_fraction=feather_fraction,
        mode=resolved_blend_mode,
        pyramid_levels=pyramid_levels,
        tile_weights_per_z=tile_weights_per_z,
        device=device,
    )
    del equalized_tiles, corrected_tiles

    covered = weight_map > 1e-6
    # 荧光乘性模式下按需加回估计的相机暗底基座
    if (
        baseline_mode == "preserve"
        and vig_profile.correction_kind == "multiplicative"
        and float(np.max(np.abs(vig_profile.dark_offset))) > 0.0
    ):
        pedestal_scalar = float(np.mean(vig_profile.dark_offset))
        if canvas_float.ndim == 3:
            canvas_float = np.where(covered[None, :, :], canvas_float + pedestal_scalar, canvas_float)
        else:
            canvas_float = np.where(covered, canvas_float + pedestal_scalar, canvas_float)

    # 按模态策略决定未覆盖边角的默认填充（定量折射率与明场填中位数避免黑边悬崖，荧光填 0）
    use_median_fill = (fill_mode == "median") or (
        fill_mode == "auto" and modality_policy.default_fill_mode == "median"
    )
    if use_median_fill and not bool(covered.all()):
        sample_plane = canvas_float[canvas_float.shape[0] // 2] if canvas_float.ndim == 3 else canvas_float
        bg_fill = float(np.median(sample_plane[covered])) if bool(covered.any()) else 0.0
        if canvas_float.ndim == 3:
            canvas_float = np.where(covered[None, :, :], canvas_float, bg_fill)
        else:
            canvas_float = np.where(covered, canvas_float, bg_fill)

    valid_bbox = (0, canvas_float.shape[-2], 0, canvas_float.shape[-1])
    if crop_to_valid:
        y0, y1, x0, x1 = largest_inscribed_valid_bbox(covered)
        valid_bbox = (y0, y1, x0, x1)
        if canvas_float.ndim == 3:
            canvas_float = canvas_float[:, y0:y1, x0:x1]
        else:
            canvas_float = canvas_float[y0:y1, x0:x1]

    stitched = cast_to_target_dtype(canvas_float, orig_dtype, output_dtype)

    valid_links = [lk for lk in links if lk.valid]
    mean_rbncc = float(np.mean([lk.rbncc for lk in valid_links])) if valid_links else 0.0
    mean_psr = float(np.mean([lk.psr for lk in valid_links])) if valid_links else 0.0

    return {
        "outputs": {
            "image": stitched,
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
            "device": device,
            "modality": resolved_modality,
            "modality_label": modality_policy.label,
            "modality_stats": mod_stats,
            "border_crop_px": crop,
            "topology_check": topology_check,
            "nominal_positions": nominal_pos.copy(),
            "positions": opt_positions.copy(),
            "gains": gains.copy(),
            "offsets": offsets.copy(),
            "photometry_mode": phot_mode_used,
            "blend_mode": resolved_blend_mode,
            "requested_blend_mode": blend_mode,
            "vignetting_mode": vig_profile.mode,
            "vignetting_kind": vig_profile.correction_kind,
            "shading": vig_profile.shading.copy(),
            "dark_offset": vig_profile.dark_offset.copy(),
            "additive_background": vig_profile.additive_background.copy(),
            "loop_residual_rms": float(loop_rms),
            "loop_residual_rms_xy": float(loop_rms_xy),
            "loop_residual_rms_z": float(loop_rms_z),
            "clipped_links": int(clipped_links),
            "photometric_rms": float(phot_rms),
            "mean_psr": float(mean_psr),
            "num_candidate_links": int(len(links)),
            "registered_pairs": int(len(valid_links)),
            "valid_bbox": valid_bbox,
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
                    "valid": lk.valid,
                }
                for lk in links
            ],
        },
    }
