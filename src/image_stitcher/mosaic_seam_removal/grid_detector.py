"""单图周期性拼接网格节距、裁切相位偏移、黑边信箱与接缝羽化宽度自动检测模块。

用于“仅有已合并大图、缺失原始单视野”的后处理场景：
1. 自动识别并剥离图像上下/左右的纯黑查看器信箱留边（letterbox），同时保留真实暗生物区；
2. 在对数强度域构建多尺度差分接缝剖面，使暗区与亮区的乘性暗角跳变具有一致响应幅值；
3. 结合自相关与梳状滤波（comb filter）搜索基频周期，并通过倍频/亚谐波消歧精准锁定亚像素节距与裁切起点。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


@dataclass(frozen=True)
class MosaicGridGeometry:
    """检测得到的有效画布边界、亚像素周期网格节距与内部接缝坐标集合。"""

    active_y0: int
    active_y1: int
    active_x0: int
    active_x1: int
    pitch_y: float
    pitch_x: float
    offset_y: float
    offset_x: float
    seam_sigma_y: float
    seam_sigma_x: float
    seams_y: np.ndarray
    seams_x: np.ndarray
    confidence_y: float
    confidence_x: float


def detect_active_canvas(plane: np.ndarray) -> tuple[int, int, int, int]:
    """剥离纯黑或近零查看器信箱边框，同时完整保留真实的暗生物视野区域。"""
    h, w = plane.shape
    dyn = float(np.percentile(plane, 99.0) - np.percentile(plane, 1.0))
    if dyn <= 1e-6:
        return 0, h, 0, w

    thresh = float(np.min(plane)) + max(0.008 * dyn, 1e-4)
    row_p95 = np.percentile(plane, 95.0, axis=1)
    col_p95 = np.percentile(plane, 95.0, axis=0)

    active_rows = np.where(row_p95 > thresh)[0]
    active_cols = np.where(col_p95 > thresh)[0]

    y0 = int(active_rows[0]) if active_rows.size > 0 else 0
    y1 = int(active_rows[-1]) + 1 if active_rows.size > 0 else h
    x0 = int(active_cols[0]) if active_cols.size > 0 else 0
    x1 = int(active_cols[-1]) + 1 if active_cols.size > 0 else w

    if y0 < 2:
        y0 = 0
    if (h - y1) < 2:
        y1 = h
    if (y1 - y0) < max(32, int(0.55 * h)):
        y0, y1 = 0, h
    if x0 < 2:
        x0 = 0
    if (w - x1) < 2:
        x1 = w
    if (x1 - x0) < max(32, int(0.55 * w)):
        x0, x1 = 0, w
    return y0, y1, x0, x1


def _build_1d_seam_profile(active_plane: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """构建对宏观亮度变化不变的对数域多尺度一维接缝能量剖面（无符号高通 + 有符号高通）。"""
    other_axis = 1 - axis
    pedestal = float(np.percentile(active_plane, 2.0))
    p90 = float(np.percentile(active_plane, 90.0))
    soft_eps = max(0.08 * (p90 - pedestal), 1.0)
    # 对数域将乘性暗角跳变转化为与样本绝对亮度无关的恒定加性阶跃
    log_plane = np.log(np.maximum(active_plane - pedestal, 0.0) + soft_eps)

    if axis == 0:
        d1_log = np.abs(log_plane[1:, :] - log_plane[:-1, :]).mean(axis=other_axis)
        s1_log = np.mean(log_plane[1:, :] - log_plane[:-1, :], axis=other_axis)
        if log_plane.shape[0] > 6:
            d3_log = np.abs(log_plane[3:, :] - log_plane[:-3, :]).mean(axis=other_axis) / 2.2
            raw = 0.58 * d1_log + 0.42 * np.pad(d3_log, (1, 1), mode="edge")
        else:
            raw = d1_log
    else:
        d1_log = np.abs(log_plane[:, 1:] - log_plane[:, :-1]).mean(axis=other_axis)
        s1_log = np.mean(log_plane[:, 1:] - log_plane[:, :-1], axis=other_axis)
        if log_plane.shape[1] > 6:
            d3_log = np.abs(log_plane[:, 3:] - log_plane[:, :-3]).mean(axis=other_axis) / 2.2
            raw = 0.58 * d1_log + 0.42 * np.pad(d3_log, (1, 1), mode="edge")
        else:
            raw = d1_log

    win = max(11, int(min(raw.size // 3, 25)) | 1)
    baseline = median_filter(raw, size=win, mode="reflect")
    hp = np.maximum(raw - baseline, 0.0).astype(np.float64)
    if hp.size > 8:
        hp[:2] = 0.0
        hp[-2:] = 0.0
    signed_hp = (s1_log - gaussian_filter1d(s1_log.astype(np.float64), sigma=max(win / 3.0, 3.0))).astype(np.float64)
    return hp, signed_hp


def _interp_comb_values(signal: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """在亚像素梳齿坐标上线性插值采样一维接缝信号。"""
    valid = positions[(positions >= 2.0) & (positions <= signal.size - 3.0)]
    if valid.size == 0:
        return np.empty(0, dtype=np.float64)
    idx0 = np.floor(valid).astype(np.int64)
    frac = valid - idx0
    return (1.0 - frac) * signal[idx0] + frac * signal[idx0 + 1]


def _interp_comb_mean(signal: np.ndarray, positions: np.ndarray) -> float:
    """计算梳状采样点上的平均接缝响应。"""
    vals = _interp_comb_values(signal, positions)
    return float(np.mean(vals)) if vals.size > 0 else 0.0


def _estimate_1d_pitch_and_offset(
    hp_signal: np.ndarray,
    signed_signal: np.ndarray,
    *,
    min_pitch: int = 24,
    max_pitch: int | None = None,
    reference_pitch: float | None = None,
) -> tuple[float, float, float, float]:
    """估计一维接缝脉冲剖面的基频节距、首缝相位偏移、接缝高斯半宽与检测置信度。"""
    length = hp_signal.size + 1
    lo_p = max(16, int(min_pitch))
    hi_p = min(int(max_pitch) if max_pitch is not None else max(length // 2, lo_p + 4), int(0.55 * length))
    if hi_p <= lo_p:
        fallback = float(max(min(length // 2, 64), 16))
        return fallback, fallback, 0.5, 0.0

    smooth_hp = gaussian_filter1d(hp_signal, sigma=1.0)
    med = float(np.median(smooth_hp))
    mad = float(np.median(np.abs(smooth_hp - med))) * 1.4826 + 1e-8
    pos_hp = np.maximum(smooth_hp - med, 0.0)
    # 按 96% 分位接缝尺度（而非极小背景 MAD）做软饱和压缩，防止生物组织斜坡被放大成假尖峰
    peak_scale = max(float(np.percentile(pos_hp, 96.0)), mad * 4.0, 1e-8)
    capped_hp = 6.0 * np.tanh((pos_hp / peak_scale) * 2.4)

    z_u = capped_hp - np.mean(capped_hp)
    z_s = signed_signal - np.mean(signed_signal)
    n_fft = int(2 ** np.ceil(np.log2(max(2 * capped_hp.size, 64))))
    acf_u = np.fft.irfft(np.abs(np.fft.rfft(z_u, n=n_fft)) ** 2, n=n_fft)[: capped_hp.size]
    acf_s = np.fft.irfft(np.abs(np.fft.rfft(z_s, n=n_fft)) ** 2, n=n_fft)[: capped_hp.size]
    acf_u = acf_u / max(float(acf_u[0]), 1e-8)
    acf_s = acf_s / max(float(acf_s[0]), 1e-8)
    acf = 0.65 * acf_u + 0.35 * acf_s

    int_pitches = np.arange(lo_p, min(hi_p + 1, capped_hp.size - 2), dtype=np.float64)
    if int_pitches.size == 0:
        fallback = float(lo_p)
        return fallback, fallback, 0.5, 0.0

    coarse_scores = np.zeros_like(int_pitches)
    coarse_offsets = np.zeros_like(int_pitches)

    for idx, p in enumerate(int_pitches):
        n_steps = int(max(p, 16))
        trial_offsets = np.linspace(0.0, p, n_steps, endpoint=False)
        best_c = 0.0
        best_off = 0.0
        best_k = 1
        for off in trial_offsets:
            k_max = int(np.floor((capped_hp.size - 1 - off) / p)) + 1
            teeth = off + np.arange(max(k_max, 1), dtype=np.float64) * p
            vals = _interp_comb_values(capped_hp, teeth)
            if vals.size == 0:
                continue
            val = float(np.mean(vals))
            if val > best_c:
                best_c = val
                best_off = float(off)
                best_k = int(vals.size)
        lag = int(round(p))
        acf_bonus = max(float(acf[lag]), 0.0) if lag < acf.size else 0.0
        # 抑制仅命中 1~2 条线的偶然重合，对 3 条以上周期网格赋予平稳支撑度
        if best_k <= 1:
            support = 0.45
        elif best_k == 2:
            support = 0.78
        else:
            support = 1.0 + 0.03 * min(best_k - 3, 6)
        coarse_scores[idx] = best_c * support * (1.0 + 0.65 * acf_bonus)
        coarse_offsets[idx] = best_off

    # 倍频与亚谐波消歧：区分真实基频 P0 与 m*P0（2..8 倍频）及 P0/2（半周期）
    adjusted = coarse_scores.copy()
    for idx, p in enumerate(int_pitches):
        off = coarse_offsets[idx]
        k_max = int(np.floor((capped_hp.size - 1 - off) / p)) + 1
        teeth = off + np.arange(max(k_max, 1), dtype=np.float64) * p
        main_val = max(_interp_comb_mean(capped_hp, teeth), 1e-6)

        # 若 P 实为 m * P0，则插在两齿之间的 P0 位置也会呈现明显接缝峰 -> 压制倍频候选
        for mult in range(2, 9):
            p0 = p / float(mult)
            if p0 < lo_p:
                break
            k0_max = int(np.floor((capped_hp.size - 1 - (off % p0)) / p0)) + 1
            all_p0_teeth = (off % p0) + np.arange(max(k0_max, 1), dtype=np.float64) * p0
            inter_teeth = np.array([t for t in all_p0_teeth if np.min(np.abs(teeth - t)) > 0.25 * p0])
            if inter_teeth.size > 0:
                inter_val = _interp_comb_mean(capped_hp, inter_teeth)
                if inter_val > 0.20 * main_val and inter_val > 0.42:
                    adjusted[idx] *= 0.32
                    break

        # 亚谐波检测：真实周期的奇偶齿强度应基本一致，若 P/2 一半齿落在视野内部则奇偶差异极大
        vals = _interp_comb_values(capped_hp, teeth)
        if vals.size >= 3:
            even_val = float(np.mean(vals[::2]))
            odd_val = float(np.mean(vals[1::2]))
            if min(even_val, odd_val) < 0.52 * max(even_val, odd_val):
                adjusted[idx] *= 0.35

        # 短轴跨度不足 6.5 个周期时，利用长轴参考节距辅助稳健消歧
        if reference_pitch is not None and length < 6.5 * reference_pitch:
            rel_diff = abs(p - reference_pitch) / max(reference_pitch, 1.0)
            if rel_diff < 0.08:
                adjusted[idx] *= 1.30

    top_indices = np.argsort(adjusted)[-5:][::-1]
    best_score = -1.0
    best_pitch = float(int_pitches[top_indices[0]])
    best_offset = float(coarse_offsets[top_indices[0]])

    # 亚像素节距与相位精细搜索（+-0.85 px，步长 0.05 px）
    raw_pos = gaussian_filter1d(np.maximum(hp_signal - np.median(hp_signal), 0.0), sigma=0.55)
    sharp_scale = max(float(np.percentile(raw_pos, 96.0)), mad * 4.0, 1e-8)
    sharp_hp = 6.0 * np.tanh((raw_pos / sharp_scale) * 2.4)
    for idx in top_indices:
        p0 = float(int_pitches[idx])
        harm_factor = adjusted[idx] / max(coarse_scores[idx], 1e-8)
        for dp in np.linspace(-0.85, 0.85, 35):
            p_try = p0 + float(dp)
            if p_try < lo_p or p_try > hi_p:
                continue
            acf_val = max(float(np.interp(p_try, np.arange(acf.size, dtype=np.float64), acf)), 0.0)
            n_phi = max(int(round(p_try * 2)), 32)
            for phi in np.linspace(0.0, p_try, n_phi, endpoint=False):
                k_max = int(np.floor((sharp_hp.size - 1 - phi) / p_try)) + 1
                teeth = phi + np.arange(max(k_max, 1), dtype=np.float64) * p_try
                vals = _interp_comb_values(sharp_hp, teeth)
                if vals.size == 0:
                    continue
                k_cnt = int(vals.size)
                supp = 0.45 if k_cnt <= 1 else (0.78 if k_cnt == 2 else 1.0 + 0.03 * min(k_cnt - 3, 6))
                sc = float(np.mean(vals)) * supp * (1.0 + 0.65 * acf_val) * harm_factor
                if sc > best_score:
                    best_score = sc
                    best_pitch = p_try
                    best_offset = float(phi)

    seam_offset = (best_offset + 1.0) % best_pitch
    if seam_offset < 1.5 or abs(seam_offset - best_pitch) < 1.5:
        seam_offset = 0.0

    # 从聚合接缝轮廓的半高全宽（FWHM）反推原图接缝羽化平滑半宽 sigma
    k_max = int(np.floor((hp_signal.size - 1 - best_offset) / best_pitch)) + 1
    teeth = best_offset + np.arange(max(k_max, 1), dtype=np.float64) * best_pitch
    valid_teeth = teeth[(teeth >= 6.0) & (teeth <= hp_signal.size - 7.0)]
    if valid_teeth.size > 0:
        offsets_win = np.arange(-5, 6, dtype=np.float64)
        prof = np.array([_interp_comb_mean(hp_signal, valid_teeth + d) for d in offsets_win])
        prof = np.maximum(prof - np.min(prof), 0.0)
        peak = float(np.max(prof))
        if peak > 1e-8:
            fwhm_bins = int(np.sum(prof >= 0.45 * peak))
            seam_sigma = float(np.clip((fwhm_bins - 1) * 0.55, 0.0, 3.2))
        else:
            seam_sigma = 0.5
    else:
        seam_sigma = 0.5

    confidence = float(np.clip(best_score / (best_score + 2.5), 0.0, 1.0))
    return best_pitch, seam_offset, seam_sigma, confidence


def _refine_known_pitch(hp_signal: np.ndarray, pitch: float) -> tuple[float, float, float, float]:
    """当用户手动指定精确图块节距时，仅搜索最优接缝相位偏移与羽化宽度。"""
    n_phi = max(int(round(pitch * 2)), 32)
    best_sc = -1.0
    best_phi = 0.0
    for phi in np.linspace(0.0, pitch, n_phi, endpoint=False):
        k_max = int(np.floor((hp_signal.size - 1 - phi) / pitch)) + 1
        teeth = phi + np.arange(max(k_max, 1), dtype=np.float64) * pitch
        sc = _interp_comb_mean(hp_signal, teeth)
        if sc > best_sc:
            best_sc = sc
            best_phi = float(phi)
    seam_offset = (best_phi + 1.0) % pitch
    if seam_offset < 1.5 or abs(seam_offset - pitch) < 1.5:
        seam_offset = 0.0
    k_max = int(np.floor((hp_signal.size - 1 - best_phi) / pitch)) + 1
    teeth = best_phi + np.arange(max(k_max, 1), dtype=np.float64) * pitch
    valid_teeth = teeth[(teeth >= 6.0) & (teeth <= hp_signal.size - 7.0)]
    seam_sigma = 0.0
    if valid_teeth.size > 0:
        prof = np.array([_interp_comb_mean(hp_signal, valid_teeth + d) for d in np.arange(-4, 5)])
        prof = np.maximum(prof - np.min(prof), 0.0)
        if np.max(prof) > 1e-8:
            fwhm = int(np.sum(prof >= 0.45 * np.max(prof)))
            seam_sigma = float(np.clip((fwhm - 1) * 0.55, 0.0, 3.0))
    return float(pitch), float(seam_offset), seam_sigma, 1.0


def _enumerate_internal_seams(length: int, pitch: float, offset: float) -> np.ndarray:
    """按检测到的周期节距与相位起点枚举有效画布内部的全部接缝位置。"""
    start = offset if offset >= 2.0 else offset + pitch
    seams = []
    pos = start
    while pos <= length - 2.5:
        seams.append(float(pos))
        pos += pitch
    return np.array(seams, dtype=np.float64)


def detect_mosaic_grid(
    image: np.ndarray,
    *,
    tile_height: int = 0,
    tile_width: int = 0,
    offset_y: int = -1,
    offset_x: int = -1,
    min_pitch: int = 24,
    strip_letterbox: bool = True,
) -> MosaicGridGeometry:
    """检测已拼接单图的有效画布范围、周期性图块节距 `(pitch_y, pitch_x)` 与所有内部接缝坐标。"""
    plane = np.asarray(image, dtype=np.float32)
    if plane.ndim == 3:
        plane = plane.mean(axis=-1, dtype=np.float32)

    if strip_letterbox:
        ay0, ay1, ax0, ax1 = detect_active_canvas(plane)
    else:
        ay0, ay1, ax0, ax1 = 0, plane.shape[0], 0, plane.shape[1]

    active = plane[ay0:ay1, ax0:ax1]
    ah, aw = active.shape

    hp_y, sig_y = _build_1d_seam_profile(active, axis=0)
    hp_x, sig_x = _build_1d_seam_profile(active, axis=1)

    # 先估计较长轴（包含更多完整图块周期），再将其作为短轴的参考节距辅助消歧
    if aw >= ah:
        if tile_width > 0:
            px, ox_auto, sx, cx = _refine_known_pitch(hp_x, float(tile_width))
        else:
            px, ox_auto, sx, cx = _estimate_1d_pitch_and_offset(hp_x, sig_x, min_pitch=min_pitch)
        if tile_height > 0:
            py, oy_auto, sy, cy = _refine_known_pitch(hp_y, float(tile_height))
        else:
            py, oy_auto, sy, cy = _estimate_1d_pitch_and_offset(
                hp_y, sig_y, min_pitch=min_pitch, reference_pitch=px
            )
    else:
        if tile_height > 0:
            py, oy_auto, sy, cy = _refine_known_pitch(hp_y, float(tile_height))
        else:
            py, oy_auto, sy, cy = _estimate_1d_pitch_and_offset(hp_y, sig_y, min_pitch=min_pitch)
        if tile_width > 0:
            px, ox_auto, sx, cx = _refine_known_pitch(hp_x, float(tile_width))
        else:
            px, ox_auto, sx, cx = _estimate_1d_pitch_and_offset(
                hp_x, sig_x, min_pitch=min_pitch, reference_pitch=py
            )

    oy = float(offset_y) if offset_y >= 0 else oy_auto
    ox = float(offset_x) if offset_x >= 0 else ox_auto

    seams_y = _enumerate_internal_seams(ah, py, oy)
    seams_x = _enumerate_internal_seams(aw, px, ox)

    return MosaicGridGeometry(
        active_y0=ay0,
        active_y1=ay1,
        active_x0=ax0,
        active_x1=ax1,
        pitch_y=float(py),
        pitch_x=float(px),
        offset_y=float(oy),
        offset_x=float(ox),
        seam_sigma_y=float(sy),
        seam_sigma_x=float(sx),
        seams_y=seams_y,
        seams_x=seams_x,
        confidence_y=float(cy),
        confidence_x=float(cx),
    )
