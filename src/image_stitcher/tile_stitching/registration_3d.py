"""阶段 2：GPU/CPU 2D 与 3D 尺度不变相干配准（DoG/梯度 FFT-NCC + 固定孔径亚像素 RBNCC）。

核心物理统一与数值设计：
1. 荧光与明场在对数强度域预处理（线性化乘性暗角与朗伯-比尔光密度），暗背景稀疏荧光自动抬升对数底噪避免 0->1 光子放大；
2. 无标记定量相位/折射率保留线性双极性 Δn 域，不截断负值；
3. 采用 2D Immerkaer 拉普拉斯绝对中位差（MAD）精确估计高频噪声，消除细胞边缘斜率对噪声底的误估；
4. 亚像素精配准采用解析正交 Legendre 二次去趋势 + 优化/门控解耦的 RBNCC（消除方差牵引偏移），
   并通过 2D 二次 Hessian 顶点与 1D 抛物线插值收敛至 < 0.05 像素精度。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .modality import get_modality_policy


@dataclass(frozen=True)
class PairRegistration:
    """一对重叠视野 (i, j) 之间的 2D/3D 标称位移、配准残差与双门控置信度。"""

    i: int
    j: int
    nominal_dy: float
    nominal_dx: float
    shift_dy: float
    shift_dx: float
    rbncc: float
    overlap_area: int
    valid: bool
    nominal_dz: float = 0.0
    shift_dz: float = 0.0
    psr: float = 0.0
    ambiguous: bool = False

    @property
    def measured_dz(self) -> float:
        return self.nominal_dz + self.shift_dz

    @property
    def measured_dy(self) -> float:
        return self.nominal_dy + self.shift_dy

    @property
    def measured_dx(self) -> float:
        return self.nominal_dx + self.shift_dx


def _gauss_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    """生成归一化的 1D 高斯卷积核（半径 3*sigma）。"""
    radius = max(1, int(np.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    return k / k.sum()


def _gaussian_blur_2d_batch(vol_zyx: torch.Tensor, sigma: float) -> torch.Tensor:
    """对三维体 `(Z, H, W)` 沿各 Z 层并行执行反射边界可分离 2D 高斯滤波。"""
    if sigma < 0.25:
        return vol_zyx
    k = _gauss_kernel_1d(sigma, vol_zyx.device)
    r = k.numel() // 2
    x = vol_zyx.unsqueeze(1)  # (Z, 1, H, W)
    ry = min(r, max(vol_zyx.shape[1] - 1, 0))
    rx = min(r, max(vol_zyx.shape[2] - 1, 0))
    if rx > 0:
        kx = k[r - rx : r + rx + 1]
        kx = kx / kx.sum()
        x = F.pad(x, (rx, rx, 0, 0), mode="reflect")
        x = F.conv2d(x, kx.view(1, 1, 1, -1))
    if ry > 0:
        ky = k[r - ry : r + ry + 1]
        ky = ky / ky.sum()
        x = F.pad(x, (0, 0, ry, ry), mode="reflect")
        x = F.conv2d(x, ky.view(1, 1, -1, 1))
    return x.squeeze(1)


def _as_zyx_float32(tile: np.ndarray) -> np.ndarray:
    """将 2D `(Y, X)` 或 3D `(Z, Y, X)` 视野统一为 `(Z, Y, X)` float32 张量视图。"""
    arr = np.asarray(tile, dtype=np.float32)
    if arr.ndim == 2:
        return arr[None, :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"输入视野维度必须为 2D (Y, X) 或 3D (Z, Y, X)，当前为 {arr.shape}")


def _extract_strip_features(
    vol_zyx: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    modality: str,
    sigma_fine: float,
    sigma_coarse: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """在重叠条带上提取无边界晕轮的细尺度特征、1-px 中心差分梯度 (gy, gx)、粗 DoG 与噪声标准差。"""
    _, h, w = vol_zyx.shape
    # 向外扩充上下文边带用于滤波，再裁回严格重叠区，彻底杜绝卷积边界反射伪影
    pad_ctx = int(min(max(int(np.ceil(2.5 * sigma_coarse)), 4), 36))
    py0, py1 = max(0, y0 - pad_ctx), min(h, y1 + pad_ctx)
    px0, px1 = max(0, x0 - pad_ctx), min(w, x1 + pad_ctx)

    sub = torch.from_numpy(np.ascontiguousarray(vol_zyx[:, py0:py1, px0:px1])).to(device=device, dtype=torch.float32)
    finite = torch.isfinite(sub)
    if not finite.all():
        fill = sub[finite].median() if finite.any() else 0.0
        sub = torch.where(finite, sub, fill)
    # 根据显式模态策略决定是否转换至对数域（荧光线性化乘性暗角，明场线性化光密度；定量相位保持线性双极性）
    if get_modality_policy(modality).use_log_registration:
        flat = sub.reshape(-1)
        stride = max(1, flat.numel() // 131072)
        sample = flat[::stride]
        p99 = float(torch.quantile(sample, 0.99).item())
        p90 = float(torch.quantile(sample, 0.90).item())
        p10 = float(torch.quantile(sample, 0.10).item())
        span = max(p90 - p10, abs(p90), 1e-6)
        if p10 < 0.05 * max(p99, 1e-6):
            # 暗背景稀疏荧光（共聚焦/STED）：将对数底噪抬升至读出/散粒噪声之上，防止 0->1 光子被放大成假纹理
            soft_floor = max(0.08 * max(p99 - p10, p99, 1e-6), 0.03 * span, 1e-6)
        else:
            soft_floor = max(0.03 * span, 1e-6)
        sub = torch.log(torch.clamp(sub, min=0.0) + soft_floor)

    fine_full = _gaussian_blur_2d_batch(sub, sigma_fine)
    coarse_full = _gaussian_blur_2d_batch(sub, sigma_coarse)
    dog_full = fine_full - coarse_full

    # 1 像素中心差分梯度（模板半径仅 1 px，在极窄重叠带上也无边界晕轮）
    gy_full = torch.zeros_like(fine_full)
    gx_full = torch.zeros_like(fine_full)
    if fine_full.shape[1] >= 3:
        gy_full[:, 1:-1, :] = 0.5 * (fine_full[:, 2:, :] - fine_full[:, :-2, :])
    if fine_full.shape[2] >= 3:
        gx_full[:, :, 1:-1] = 0.5 * (fine_full[:, :, 2:] - fine_full[:, :, :-2])

    sy = slice(y0 - py0, y1 - py0)
    sx = slice(x0 - px0, x1 - px0)
    feat = fine_full[:, sy, sx].contiguous()
    gy = gy_full[:, sy, sx].contiguous()
    gx = gx_full[:, sy, sx].contiguous()
    dog = dog_full[:, sy, sx].contiguous()

    # 2D Immerkaer 拉普拉斯算子 [1,-2,1; -2,4,-2; 1,-2,1] 精确相消光滑细胞斜率，稳健估计高频噪声底
    if feat.shape[1] >= 4 and feat.shape[2] >= 4:
        lap = (
            feat[:, :-2, :-2]
            - 2.0 * feat[:, :-2, 1:-1]
            + feat[:, :-2, 2:]
            - 2.0 * feat[:, 1:-1, :-2]
            + 4.0 * feat[:, 1:-1, 1:-1]
            - 2.0 * feat[:, 1:-1, 2:]
            + feat[:, 2:, :-2]
            - 2.0 * feat[:, 2:, 1:-1]
            + feat[:, 2:, 2:]
        )
        d_flat = lap.reshape(-1)
        step = max(1, d_flat.numel() // 65536)
        d_s = d_flat[::step]
        med = torch.median(d_s)
        mad = float(torch.median(torch.abs(d_s - med)).item()) * 1.4826 / 6.0
    elif feat.shape[2] >= 4:
        diff2 = feat[:, :, 2:] - 2.0 * feat[:, :, 1:-1] + feat[:, :, :-2]
        d_flat = diff2.reshape(-1)
        step = max(1, d_flat.numel() // 65536)
        d_s = d_flat[::step]
        med = torch.median(d_s)
        mad = float(torch.median(torch.abs(d_s - med)).item()) * 1.4826 / float(np.sqrt(6.0))
    else:
        mad = 0.0
    std = float(dog.std().item())
    noise_sigma = max(mad, 1e-8 * max(std, 1e-12))
    return feat, gy, gx, dog, noise_sigma


def _fft_exact_ncc_3d(
    search_vol: torch.Tensor,
    tmpl_vol: torch.Tensor,
    eps_var: float,
    align_z: bool,
) -> torch.Tensor:
    """利用 FFT 加速计算所有合法整像素位移上的精确固定模板 2D/3D 正则化归一化互相关（NCC）。"""
    zs, hs, ws = search_vol.shape
    zt, ht, wt = tmpl_vol.shape
    out_z = zs - zt + 1
    out_y = hs - ht + 1
    out_x = ws - wt + 1
    dev = search_vol.device

    t_zero = tmpl_vol - tmpl_vol.mean()
    n_vox = float(zt * ht * wt)
    var_t = float((t_zero * t_zero).sum().item())
    if var_t <= 1e-18:
        return torch.zeros((out_z, out_y, out_x), device=dev, dtype=torch.float32)

    fft_h = int(2 ** np.ceil(np.log2(max(hs, 16))))
    fft_w = int(2 ** np.ceil(np.log2(max(ws, 16))))

    # 锁定 Z 或二维数据时仅做 2D FFT 沿 Z 聚合，显著降低显存与耗时
    if not align_z or (out_z == 1 and zs == zt):
        fs = torch.fft.rfft2(search_vol, s=(fft_h, fft_w))
        ft = torch.fft.rfft2(t_zero, s=(fft_h, fft_w))
        cc = torch.fft.irfft2((fs * torch.conj(ft)).sum(dim=0), s=(fft_h, fft_w))[:out_y, :out_x]

        ones_t = torch.ones((1, ht, wt), device=dev, dtype=torch.float32)
        f_one = torch.fft.rfft2(ones_t, s=(fft_h, fft_w))[0]
        sum_b = torch.fft.irfft2(fs.sum(dim=0) * torch.conj(f_one), s=(fft_h, fft_w))[:out_y, :out_x]
        fs2 = torch.fft.rfft2((search_vol * search_vol).sum(dim=0), s=(fft_h, fft_w))
        sum_b2 = torch.fft.irfft2(fs2 * torch.conj(f_one), s=(fft_h, fft_w))[:out_y, :out_x]
        var_b = torch.clamp(sum_b2 - (sum_b * sum_b) / n_vox, min=0.0)
        denom = torch.sqrt(var_t * var_b + eps_var * (var_t + var_b + eps_var))
        return (cc / torch.clamp(denom, min=1e-12)).unsqueeze(0)

    fft_z = int(2 ** np.ceil(np.log2(max(zs, 4))))
    fs = torch.fft.rfftn(search_vol, s=(fft_z, fft_h, fft_w))
    ft = torch.fft.rfftn(t_zero, s=(fft_z, fft_h, fft_w))
    cc = torch.fft.irfftn(fs * torch.conj(ft), s=(fft_z, fft_h, fft_w))[:out_z, :out_y, :out_x]

    ones_t = torch.ones((zt, ht, wt), device=dev, dtype=torch.float32)
    f_one = torch.fft.rfftn(ones_t, s=(fft_z, fft_h, fft_w))
    sum_b = torch.fft.irfftn(fs * torch.conj(f_one), s=(fft_z, fft_h, fft_w))[:out_z, :out_y, :out_x]
    fs2 = torch.fft.rfftn(search_vol * search_vol, s=(fft_z, fft_h, fft_w))
    sum_b2 = torch.fft.irfftn(fs2 * torch.conj(f_one), s=(fft_z, fft_h, fft_w))[:out_z, :out_y, :out_x]
    var_b = torch.clamp(sum_b2 - (sum_b * sum_b) / n_vox, min=0.0)
    denom = torch.sqrt(var_t * var_b + eps_var * (var_t + var_b + eps_var))
    return cc / torch.clamp(denom, min=1e-12)


def _compute_psr(score_map: torch.Tensor, pz: int, py: int, px: int) -> float:
    """计算相关峰的峰旁瓣比（Peak-to-Sidelobe Ratio），用于抑制弱纹理区的伪相关峰。"""
    peak = float(score_map[pz, py, px].item())
    mask = torch.ones_like(score_map, dtype=torch.bool)
    z0, z1 = max(0, pz - 2), min(score_map.shape[0], pz + 3)
    y0, y1 = max(0, py - 3), min(score_map.shape[1], py + 4)
    x0, x1 = max(0, px - 3), min(score_map.shape[2], px + 4)
    mask[z0:z1, y0:y1, x0:x1] = False
    sidelobe = score_map[mask & (score_map > -1.5)]
    if sidelobe.numel() < 8:
        return 0.0
    s_mean = float(sidelobe.mean().item())
    s_std = float(sidelobe.std().item())
    if s_std <= 1e-8:
        return 0.0
    return float(max((peak - s_mean) / s_std, 0.0))


def _quadratic_1d_offset(v_m: float, v_0: float, v_p: float, clamp: float = 0.65) -> float:
    """三点抛物线顶点公式，求取一维亚像素/亚层位移偏移量。"""
    denom = v_m - 2.0 * v_0 + v_p
    if denom >= -1e-9:
        return 0.0
    return float(np.clip(0.5 * (v_m - v_p) / denom, -clamp, clamp))


def _quadratic_2d_vertex(patch_3x3: np.ndarray, clamp: float = 0.70) -> tuple[float, float]:
    """在 3x3 网格上拟合含交叉项 y*x 的精确二维二次曲面并解析求解极大值顶点。"""
    gy = float(np.mean(patch_3x3[2, :] - patch_3x3[0, :]) * 0.5)
    gx = float(np.mean(patch_3x3[:, 2] - patch_3x3[:, 0]) * 0.5)
    hyy = float(np.mean(patch_3x3[2, :] - 2.0 * patch_3x3[1, :] + patch_3x3[0, :]))
    hxx = float(np.mean(patch_3x3[:, 2] - 2.0 * patch_3x3[:, 1] + patch_3x3[:, 0]))
    hyx = float(0.25 * (patch_3x3[2, 2] - patch_3x3[2, 0] - patch_3x3[0, 2] + patch_3x3[0, 0]))

    # 仅当 Hessian 严格负定时接受二维联立极大值，否则退化为可分离一维抛物线顶点
    det = hyy * hxx - hyx * hyx
    if hyy < -1e-9 and hxx < -1e-9 and det > 1e-12:
        dy = -(hxx * gy - hyx * gx) / det
        dx = -(-hyx * gy + hyy * gx) / det
        return float(np.clip(dy, -clamp, clamp)), float(np.clip(dx, -clamp, clamp))

    dy = _quadratic_1d_offset(float(patch_3x3[0, 1]), float(patch_3x3[1, 1]), float(patch_3x3[2, 1]), clamp=clamp)
    dx = _quadratic_1d_offset(float(patch_3x3[1, 0]), float(patch_3x3[1, 1]), float(patch_3x3[1, 2]), clamp=clamp)
    return dy, dx


def _subpixel_refine_fixed_aperture(
    feat_a: torch.Tensor,
    gy_a: torch.Tensor,
    gx_a: torch.Tensor,
    feat_b: torch.Tensor,
    gy_b: torch.Tensor,
    gx_b: torch.Tensor,
    base_y_a: int,
    base_x_a: int,
    base_y_b: int,
    base_x_b: int,
    init_dz: float,
    init_dy: float,
    init_dx: float,
    *,
    align_z: bool,
    noise_sigma: float,
    use_grad_hybrid: bool = True,
    fixed: bool = False,
) -> tuple[float, float, float, float, int]:
    """在固定物理孔径内利用解析正交 Legendre 二次去趋势与解耦 RBNCC 将位移细化至 < 0.05 px。"""
    za, ha, wa = feat_a.shape
    zb, hb, wb = feat_b.shape
    dev = feat_a.device

    off_y = float(base_y_a - base_y_b) - init_dy
    off_x = float(base_x_a - base_x_b) - init_dx

    rem_h = min(float(ha), float(hb) - off_y) - max(0.0, -off_y)
    rem_w = min(float(wa), float(wb) - off_x) - max(0.0, -off_x)
    margin_y = min(3.0, max(1.0, (rem_h - 6.0) * 0.25))
    margin_x = min(3.0, max(1.0, (rem_w - 6.0) * 0.25))

    ya0 = max(1, int(np.ceil(max(0.0, -off_y) + margin_y)))
    ya1 = min(ha - 1, int(np.floor(min(float(ha), float(hb) - off_y) - margin_y)))
    xa0 = max(1, int(np.ceil(max(0.0, -off_x) + margin_x)))
    xa1 = min(wa - 1, int(np.floor(min(float(wa), float(wb) - off_x) - margin_x)))
    if (ya1 - ya0) < 5 or (xa1 - xa0) < 5:
        return init_dz, init_dy, init_dx, 0.0, 0

    if align_z and za >= 3:
        mz = 1
        za0 = max(0, int(np.ceil(max(0.0, init_dz) + mz)))
        za1 = min(za, int(np.floor(min(float(za), float(zb) + init_dz) - mz)))
        if za1 - za0 < 2:
            za0, za1 = 0, za
    else:
        za0, za1 = 0, za

    ap_f = feat_a[za0:za1, ya0:ya1, xa0:xa1]
    ap_gy = gy_a[za0:za1, ya0:ya1, xa0:xa1]
    ap_gx = gx_a[za0:za1, ya0:ya1, xa0:xa1]
    z_ap, h_ap, w_ap = ap_f.shape
    n_pix = int(h_ap * w_ap)
    n_vox = int(z_ap * n_pix)

    # 对称张量积网格上的解析正交 Legendre 基 {1, uy, ux, uy*ux, P2(uy), P2(ux)}，零 QR 分解开销
    uy = torch.linspace(-1.0, 1.0, h_ap, device=dev, dtype=torch.float32)[:, None]
    ux = torch.linspace(-1.0, 1.0, w_ap, device=dev, dtype=torch.float32)[None, :]
    p2y = uy * uy - (uy * uy).mean()
    p2x = ux * ux - (ux * ux).mean()
    uy_n = max(float((uy * uy).sum().item() * w_ap), 1e-9)
    ux_n = max(float((ux * ux).sum().item() * h_ap), 1e-9)
    uyx = uy * ux
    uyx_n = max(float((uyx * uyx).sum().item()), 1e-9)
    p2y_n = max(float((p2y * p2y).sum().item() * w_ap), 1e-9)
    p2x_n = max(float((p2x * p2x).sum().item() * h_ap), 1e-9)

    def _detrend_lin(vol_zhw: torch.Tensor) -> torch.Tensor:
        v = vol_zhw - vol_zhw.mean(dim=(1, 2), keepdim=True)
        cy = (v * uy[None, :, :]).sum(dim=(1, 2), keepdim=True) / uy_n
        cx = (v * ux[None, :, :]).sum(dim=(1, 2), keepdim=True) / ux_n
        return v - cy * uy[None, :, :] - cx * ux[None, :, :]

    def _detrend_quad(vol_zhw: torch.Tensor) -> torch.Tensor:
        v = _detrend_lin(vol_zhw)
        cxy = (v * uyx[None, :, :]).sum(dim=(1, 2), keepdim=True) / uyx_n
        cy2 = (v * p2y[None, :, :]).sum(dim=(1, 2), keepdim=True) / p2y_n
        cx2 = (v * p2x[None, :, :]).sum(dim=(1, 2), keepdim=True) / p2x_n
        return v - cxy * uyx[None, :, :] - cy2 * p2y[None, :, :] - cx2 * p2x[None, :, :]

    zf_a = _detrend_quad(ap_f)
    var_f_a = float((zf_a * zf_a).sum().item())
    # 优化阶段使用极小正则项消除空间方差牵引偏差；最终读数阶段恢复全额噪声门控用于真伪判别
    eps_f_opt = float(n_vox) * float(max(0.25 * noise_sigma, 1e-7)) ** 2
    eps_f_gate = float(n_vox) * float(max(2.0 * noise_sigma, 1e-7)) ** 2

    if use_grad_hybrid:
        zgy_a = _detrend_lin(ap_gy)
        zgx_a = _detrend_lin(ap_gx)
        var_g_a = float((zgy_a * zgy_a).sum().item() + (zgx_a * zgx_a).sum().item())
        eps_g_opt = float(2 * n_vox) * float(max(0.20 * noise_sigma, 1e-7)) ** 2
        eps_g_gate = float(2 * n_vox) * float(max(1.5 * noise_sigma, 1e-7)) ** 2
        b_packed = torch.stack([feat_b, gy_b, gx_b], dim=1)
    else:
        b_packed = feat_b.unsqueeze(1)
        zgy_a = zgx_a = None
        var_g_a = eps_g_opt = eps_g_gate = 0.0

    ys_a = torch.arange(ya0, ya1, device=dev, dtype=torch.float32) + float(base_y_a - base_y_b)
    xs_a = torch.arange(xa0, xa1, device=dev, dtype=torch.float32) + float(base_x_a - base_x_b)
    yy_base, xx_base = torch.meshgrid(ys_a, xs_a, indexing="ij")
    zs_a = torch.arange(za0, za1, device=dev, dtype=torch.float32)
    interp_mode = "bicubic" if (z_ap <= 4 and n_pix <= 120000) else "bilinear"

    def _eval_rbncc(rel_dz: float, rel_dy: float, rel_dx: float, *, gated: bool = False) -> float:
        gy_c = 2.0 * ((yy_base - rel_dy) / max(hb - 1, 1)) - 1.0
        gx_c = 2.0 * ((xx_base - rel_dx) / max(wb - 1, 1)) - 1.0
        grid_2d = torch.stack([gx_c, gy_c], dim=-1)
        grid_b = grid_2d.unsqueeze(0).expand(z_ap, -1, -1, -1)

        if not align_z or zb == 1 or abs(rel_dz) < 1e-5:
            z_idx = torch.clamp(torch.round(zs_a - rel_dz).long(), 0, zb - 1)
            sampled = F.grid_sample(
                b_packed[z_idx], grid_b, mode=interp_mode, padding_mode="border", align_corners=True
            )
        else:
            zf = torch.clamp(zs_a - rel_dz, 0.0, float(zb - 1))
            z0 = torch.floor(zf).long()
            z1 = torch.clamp(z0 + 1, max=zb - 1)
            wz = (zf - z0.float()).view(-1, 1, 1, 1)
            s0 = F.grid_sample(b_packed[z0], grid_b, mode="bilinear", padding_mode="border", align_corners=True)
            s1 = F.grid_sample(b_packed[z1], grid_b, mode="bilinear", padding_mode="border", align_corners=True)
            sampled = (1.0 - wz) * s0 + wz * s1

        ef = eps_f_gate if gated else eps_f_opt
        zf_b = _detrend_quad(sampled[:, 0])
        var_f_b = float((zf_b * zf_b).sum().item())
        den_f = float(np.sqrt(var_f_a * var_f_b + ef * (var_f_a + var_f_b + ef)))
        ncc_f = float((zf_a * zf_b).sum().item() / max(den_f, 1e-12))

        if not use_grad_hybrid:
            return ncc_f

        eg = eps_g_gate if gated else eps_g_opt
        zgy_b = _detrend_lin(sampled[:, 1])
        zgx_b = _detrend_lin(sampled[:, 2])
        var_g_b = float((zgy_b * zgy_b).sum().item() + (zgx_b * zgx_b).sum().item())
        den_g = float(np.sqrt(var_g_a * var_g_b + eg * (var_g_a + var_g_b + eg)))
        ncc_g = float(((zgy_a * zgy_b).sum().item() + (zgx_a * zgx_b).sum().item()) / max(den_g, 1e-12))
        return 0.55 * ncc_g + 0.45 * ncc_f

    # 第 1 步：围绕粗配准种子点进行全分辨率局部整像素锁定
    cur_z, cur_y, cur_x = float(init_dz), float(init_dy), float(init_dx)
    if fixed:
        return cur_z, cur_y, cur_x, _eval_rbncc(cur_z, cur_y, cur_x, gated=True), n_pix
    loc_r = 2 if (z_ap <= 2 and n_pix <= 80000) else 1
    best_y, best_x, cur_score = cur_y, cur_x, -2.0
    for ddy in range(-loc_r, loc_r + 1):
        for ddx in range(-loc_r, loc_r + 1):
            sc = _eval_rbncc(cur_z, cur_y + float(ddy), cur_x + float(ddx))
            if sc > cur_score:
                cur_score = sc
                best_y = cur_y + float(ddy)
                best_x = cur_x + float(ddx)
    cur_y, cur_x = best_y, best_x

    # 第 2 步：若开启三维 Z 轴配准，先检查相邻整层位移
    if align_z and zb >= 3:
        best_z = cur_z
        for ddz in (-1.0, 1.0):
            sc = _eval_rbncc(cur_z + ddz, cur_y, cur_x)
            if sc > cur_score:
                cur_score = sc
                best_z = cur_z + ddz
        cur_z = best_z

    # 第 3 步：两级粗到细（1.0 px -> 0.25 px）二维二次 Hessian + 轴向 Z 抛物线亚像素收敛
    for step in (1.0, 0.25):
        p3 = np.empty((3, 3), dtype=np.float64)
        for iy_o, ddy in enumerate((-step, 0.0, step)):
            for ix_o, ddx in enumerate((-step, 0.0, step)):
                p3[iy_o, ix_o] = (
                    cur_score if (iy_o == 1 and ix_o == 1) else _eval_rbncc(cur_z, cur_y + ddy, cur_x + ddx)
                )
        vy, vx = _quadratic_2d_vertex(p3, clamp=0.70)
        cand_y = cur_y + vy * step
        cand_x = cur_x + vx * step
        cand_s = _eval_rbncc(cur_z, cand_y, cand_x)
        if cand_s >= cur_score:
            cur_y, cur_x, cur_score = cand_y, cand_x, cand_s
        else:
            mi, mj = divmod(int(np.argmax(p3)), 3)
            if float(p3[mi, mj]) > cur_score:
                cur_y += (mi - 1) * step
                cur_x += (mj - 1) * step
                cur_score = float(p3[mi, mj])

        if align_z and zb >= 3:
            sz_m = _eval_rbncc(cur_z - step, cur_y, cur_x)
            sz_p = _eval_rbncc(cur_z + step, cur_y, cur_x)
            off_sz = _quadratic_1d_offset(sz_m, cur_score, sz_p, clamp=0.65) * step
            if abs(off_sz) > 1e-4:
                csz = _eval_rbncc(cur_z + off_sz, cur_y, cur_x)
                if csz >= cur_score:
                    cur_z += off_sz
                    cur_score = csz

    gated_score = _eval_rbncc(cur_z, cur_y, cur_x, gated=True)
    return cur_z, cur_y, cur_x, float(np.clip(gated_score, 0.0, 1.0)), n_pix


def register_pair_3d_rbncc(
    tile_i: np.ndarray,
    tile_j: np.ndarray,
    nominal_dy: float,
    nominal_dx: float,
    *,
    nominal_dz: float = 0.0,
    modality: str = "fluorescence",
    align_z: bool = True,
    max_shift_px: float = 24.0,
    max_shift_z: int = 4,
    min_overlap_px: int = 10,
    min_rbncc: float = 0.25,
    min_psr: float = 6.0,
    device: str = "cpu",
) -> tuple[float, float, float, float, float, int, bool]:
    """估计相邻视野对 `(tile_i, tile_j)` 围绕标称步距的亚像素三维残差位移 `(shift_dz, shift_dy, shift_dx)`。"""
    return _register_pair(
        tile_i,
        tile_j,
        nominal_dy,
        nominal_dx,
        nominal_dz=nominal_dz,
        modality=modality,
        align_z=align_z,
        max_shift_px=max_shift_px,
        max_shift_z=max_shift_z,
        min_overlap_px=min_overlap_px,
        min_rbncc=min_rbncc,
        min_psr=min_psr,
        device=device,
    )[:-1]


def _register_pair(
    tile_i,
    tile_j,
    nominal_dy,
    nominal_dx,
    *,
    nominal_dz,
    modality,
    align_z,
    max_shift_px,
    max_shift_z,
    min_overlap_px,
    min_rbncc,
    min_psr,
    device,
) -> tuple[float, float, float, float, float, int, bool, bool]:
    vi = _as_zyx_float32(tile_i)
    vj = _as_zyx_float32(tile_j)
    z_dim, h, w = vi.shape
    do_z = bool(align_z and z_dim >= 3 and max_shift_z > 0)

    w0_y = int(round(max(0.0, nominal_dy)))
    w0_x = int(round(max(0.0, nominal_dx)))
    w1_y = int(round(min(float(h), float(h) + nominal_dy)))
    w1_x = int(round(min(float(w), float(w) + nominal_dx)))
    ov_h = w1_y - w0_y
    ov_w = w1_x - w0_x
    if ov_h < min_overlap_px or ov_w < min_overlap_px:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0, False, False

    rad_xy = int(np.ceil(max_shift_px))
    rad_z = min(int(max_shift_z), max(0, (z_dim - 2) // 3)) if do_z else 0

    yi0, yi1 = w0_y, w1_y
    xi0, xi1 = w0_x, w1_x

    nom_yj0 = int(round(w0_y - nominal_dy))
    nom_xj0 = int(round(w0_x - nominal_dx))
    yj0 = max(0, nom_yj0 - rad_xy)
    yj1 = min(h, nom_yj0 + ov_h + rad_xy)
    xj0 = max(0, nom_xj0 - rad_xy)
    xj1 = min(w, nom_xj0 + ov_w + rad_xy)

    # 非对称模板内缩边距：长边至少保留 50%+ 长度，窄边为搜索窗口留出足够滑动裕量
    min_t_y = max(8, int(round(ov_h * 0.50)))
    min_t_x = max(8, int(round(ov_w * 0.50)))
    cap_y = min(rad_xy, max(2, ov_h // 4))
    cap_x = min(rad_xy, max(2, ov_w // 4))
    need_top = min(cap_y, max(0, rad_xy - (nom_yj0 - yj0)))
    need_bot = min(cap_y, max(0, rad_xy - (yj1 - (nom_yj0 + ov_h))))
    need_left = min(cap_x, max(0, rad_xy - (nom_xj0 - xj0)))
    need_right = min(cap_x, max(0, rad_xy - (xj1 - (nom_xj0 + ov_w))))

    avail_y = max(0, ov_h - min_t_y)
    avail_x = max(0, ov_w - min_t_x)
    if (need_top + need_bot) > avail_y and (need_top + need_bot) > 0:
        scale_y = avail_y / float(need_top + need_bot)
        trim_top = int(np.floor(need_top * scale_y))
        trim_bot = int(np.floor(need_bot * scale_y))
    else:
        trim_top, trim_bot = need_top, need_bot
    if (need_left + need_right) > avail_x and (need_left + need_right) > 0:
        scale_x = avail_x / float(need_left + need_right)
        trim_left = int(np.floor(need_left * scale_x))
        trim_right = int(np.floor(need_right * scale_x))
    else:
        trim_left, trim_right = need_left, need_right
    trim_top = max(1, trim_top)
    trim_bot = max(1, trim_bot)
    trim_left = max(1, trim_left)
    trim_right = max(1, trim_right)

    min_dim = min(h, w)
    if modality == "quantitative_phase":
        sigma_fine = 0.80 if min_dim <= 384 else 1.4
        sigma_coarse = float(np.clip(min(ov_h, ov_w) / 5.0, 4.5, 13.0))
    else:
        sigma_fine = 0.65 if min_dim <= 512 else 0.95
        sigma_coarse = float(np.clip(min(ov_h, ov_w) / 5.0, 3.5, 11.0))

    # 极窄重叠带（< 48 px）启用双方向 1-px 梯度互相关，彻底规避宽 DoG 边界晕轮
    narrow_overlap = min(ov_h, ov_w) < 48

    dev = torch.device(device)
    with torch.no_grad():
        fa, gya, gxa, doga, noise_a = _extract_strip_features(
            vi, yi0, yi1, xi0, xi1, modality=modality, sigma_fine=sigma_fine, sigma_coarse=sigma_coarse, device=dev
        )
        fb, gyb, gxb, dogb, noise_b = _extract_strip_features(
            vj, yj0, yj1, xj0, xj1, modality=modality, sigma_fine=sigma_fine, sigma_coarse=sigma_coarse, device=dev
        )
        noise_sigma = max(0.5 * (noise_a + noise_b), 1e-8)

        ty0, ty1 = trim_top, ov_h - trim_bot
        tx0, tx1 = trim_left, ov_w - trim_right
        tz0, tz1 = rad_z, z_dim - rad_z
        if (ty1 - ty0) < 6 or (tx1 - tx0) < 6 or (tz1 - tz0) < 1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0, False, False

        ds = 2 if max(ov_h, ov_w) >= 512 and min(ty1 - ty0, tx1 - tx0) >= 64 else 1

        def _prep_coarse(t_vol: torch.Tensor, s_vol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if ds > 1:
                tc = F.avg_pool2d(t_vol.unsqueeze(1), kernel_size=ds, stride=ds).squeeze(1)
                sc = F.avg_pool2d(s_vol.unsqueeze(1), kernel_size=ds, stride=ds).squeeze(1)
                return tc, sc
            return t_vol, s_vol

        if narrow_overlap:
            ty_c, sy_c = _prep_coarse(gya[tz0:tz1, ty0:ty1, tx0:tx1], gyb)
            tx_c, sx_c = _prep_coarse(gxa[tz0:tz1, ty0:ty1, tx0:tx1], gxb)
            if sy_c.shape[1] < ty_c.shape[1] or sy_c.shape[2] < ty_c.shape[2] or sy_c.shape[0] < ty_c.shape[0]:
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0, False, False
            eps_c = float(ty_c.numel()) * float(max(0.5 * noise_sigma / ds, 1e-7)) ** 2
            ncc_map = 0.5 * (
                _fft_exact_ncc_3d(sy_c, ty_c, eps_var=eps_c, align_z=do_z)
                + _fft_exact_ncc_3d(sx_c, tx_c, eps_var=eps_c, align_z=do_z)
            )
        else:
            tmpl_c, srch_c = _prep_coarse(doga[tz0:tz1, ty0:ty1, tx0:tx1], dogb)
            if (
                srch_c.shape[1] < tmpl_c.shape[1]
                or srch_c.shape[2] < tmpl_c.shape[2]
                or srch_c.shape[0] < tmpl_c.shape[0]
            ):
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0, False, False
            eps_c = float(tmpl_c.numel()) * float(max(1.0 * noise_sigma / ds, 1e-7)) ** 2
            ncc_map = _fft_exact_ncc_3d(srch_c, tmpl_c, eps_var=eps_c, align_z=do_z)

        oz, oy, ox = ncc_map.shape
        ys_idx = torch.arange(oy, device=dev, dtype=torch.float32)
        xs_idx = torch.arange(ox, device=dev, dtype=torch.float32)
        cand_rel_y = float(yi0 + ty0) - (float(yj0) + ys_idx * ds)
        cand_rel_x = float(xi0 + tx0) - (float(xj0) + xs_idx * ds)
        sdy_grid = cand_rel_y[:, None] - float(nominal_dy)
        sdx_grid = cand_rel_x[None, :] - float(nominal_dx)
        valid_xy = (sdy_grid * sdy_grid + sdx_grid * sdx_grid) <= float(max_shift_px + ds) ** 2

        masked_map = torch.where(valid_xy.unsqueeze(0), ncc_map, torch.full_like(ncc_map, -2.0))
        if do_z and oz > 1:
            zs_idx = torch.arange(oz, device=dev, dtype=torch.float32)
            cand_sdz = (float(tz0) - zs_idx) - float(nominal_dz)
            valid_z = torch.abs(cand_sdz) <= float(rad_z)
            masked_map = torch.where(valid_z[:, None, None], masked_map, torch.full_like(masked_map, -2.0))

        # 提取前 3 个互不重叠的局部粗相关峰作为多峰候选种子
        work = masked_map.clone()
        seeds: list[tuple[float, float, float, float]] = []
        top_psr = 0.0
        for k_seed in range(3):
            flat_idx = int(torch.argmax(work).item())
            val = float(work.reshape(-1)[flat_idx].item())
            if val <= -1.0:
                break
            pz = flat_idx // (oy * ox)
            rem = flat_idx % (oy * ox)
            py = rem // ox
            px = rem % ox
            psr = _compute_psr(masked_map, pz, py, px)
            if k_seed == 0:
                top_psr = psr
            r_dz = float(tz0 - pz) if do_z else float(nominal_dz)
            r_dy = float((yi0 + ty0) - (yj0 + py * ds))
            r_dx = float((xi0 + tx0) - (xj0 + px * ds))
            seeds.append((r_dz, r_dy, r_dx, psr))
            z_lo, z_hi = max(0, pz - 1), min(oz, pz + 2)
            y_lo, y_hi = max(0, py - 3), min(oy, py + 4)
            x_lo, x_hi = max(0, px - 3), min(ox, px + 4)
            work[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi] = -2.0

        # 窄重叠带额外并行引入整带汉宁窗相位相关（Phase Correlation）候选峰，提升大抖动捕获率
        if narrow_overlap:
            by_off = nom_yj0 - yj0
            bx_off = nom_xj0 - xj0
            if (by_off + ov_h) <= dogb.shape[1] and (bx_off + ov_w) <= dogb.shape[2]:
                sa = (gya + gxa).mean(dim=0)
                sb = (gyb + gxb)[:, by_off : by_off + ov_h, bx_off : bx_off + ov_w].mean(dim=0)
                sa = sa - sa.mean()
                sb = sb - sb.mean()
                hy_w = torch.hann_window(ov_h, device=dev, dtype=torch.float32)[:, None]
                hx_w = torch.hann_window(ov_w, device=dev, dtype=torch.float32)[None, :]
                ph_h = max(32, int(2 ** np.ceil(np.log2(max(ov_h * 2, 16)))))
                ph_w = max(32, int(2 ** np.ceil(np.log2(max(ov_w * 2, 16)))))
                fa_p = torch.fft.rfft2(sa * hy_w * hx_w, s=(ph_h, ph_w))
                fb_p = torch.fft.rfft2(sb * hy_w * hx_w, s=(ph_h, ph_w))
                cross = fa_p * torch.conj(fb_p)
                cross = cross / torch.clamp(torch.abs(cross), min=1e-7)
                pc_map = torch.fft.fftshift(torch.fft.irfft2(cross, s=(ph_h, ph_w)))
                cy_p, cx_p = ph_h // 2, ph_w // 2
                ly_p = min(rad_xy, cy_p - 2, max(ov_h - 4, 2))
                lx_p = min(rad_xy, cx_p - 2, max(ov_w - 4, 2))
                pc_sub = pc_map[cy_p - ly_p : cy_p + ly_p + 1, cx_p - lx_p : cx_p + lx_p + 1].clone()
                for _ in range(2):
                    idx_p = int(torch.argmax(pc_sub).item())
                    if float(pc_sub.reshape(-1)[idx_p].item()) <= 0.0:
                        break
                    py_p, px_p = divmod(idx_p, pc_sub.shape[1])
                    s_dy_p = float(py_p - ly_p) - ((yi0 - nom_yj0) - nominal_dy)
                    s_dx_p = float(px_p - lx_p) - ((xi0 - nom_xj0) - nominal_dx)
                    if np.hypot(s_dy_p, s_dx_p) <= max_shift_px + 0.5:
                        z_seed = seeds[0][0] if seeds else float(nominal_dz)
                        seeds.append((z_seed, float(nominal_dy + s_dy_p), float(nominal_dx + s_dx_p), 0.0))
                        if np.hypot(1.35 * s_dy_p, 1.35 * s_dx_p) <= max_shift_px + 0.5:
                            seeds.append(
                                (z_seed, float(nominal_dy + 1.35 * s_dy_p), float(nominal_dx + 1.35 * s_dx_p), 0.0)
                            )
                    pc_sub[
                        max(0, py_p - 2) : min(pc_sub.shape[0], py_p + 3),
                        max(0, px_p - 2) : min(pc_sub.shape[1], px_p + 3),
                    ] = -1.0

        seeds.append((float(nominal_dz), float(nominal_dy), float(nominal_dx), 0.0))

        # 合并相距很近的重复种子，避免重复全分辨率评估
        unique_seeds: list[tuple[float, float, float, float]] = []
        for s_item in seeds:
            if all(
                abs(s_item[0] - u[0]) > 0.75 or np.hypot(s_item[1] - u[1], s_item[2] - u[2]) > 1.5 for u in unique_seeds
            ):
                unique_seeds.append(s_item)

        # 宽重叠 3D 体数据直接用 DoG 精配准（抗散斑能力最强）；2D 或窄重叠带使用细尺度+梯度混合 RBNCC
        use_dog_refine = bool(z_dim >= 3 and not narrow_overlap)
        rf_a = doga if use_dog_refine else fa
        rf_b = dogb if use_dog_refine else fb

        # 独立峰和标称候选必须共同竞争，周期样本的第一个极大值可能相差多个周期。
        candidates = []
        limit = 3 if (z_dim >= 3 and not narrow_overlap) else 5
        selected = unique_seeds[:limit]
        if seeds[-1] in unique_seeds and seeds[-1] not in selected:
            selected.append(seeds[-1])
        # With poor peak separation include the stage hypothesis itself. A
        # local search from zero can wander up the same broad lobe.
        if top_psr < 3.5:
            selected.append(seeds[-1])
        for idx, (r_dz, r_dy, r_dx, _) in enumerate(selected):
            if np.hypot(r_dy - nominal_dy, r_dx - nominal_dx) > max_shift_px + ds:
                continue
            ref_z, ref_y, ref_x, score, area = _subpixel_refine_fixed_aperture(
                rf_a,
                gya,
                gxa,
                rf_b,
                gyb,
                gxb,
                yi0,
                xi0,
                yj0,
                xj0,
                r_dz,
                r_dy,
                r_dx,
                align_z=do_z,
                noise_sigma=noise_sigma,
                use_grad_hybrid=(not use_dog_refine),
                fixed=top_psr < 3.5 and idx == len(selected) - 1,
            )
            distance = np.hypot(ref_y - nominal_dy, ref_x - nominal_dx)
            if area > 0 and np.isfinite(score) and score > 0 and distance <= max_shift_px + 0.5:
                candidates.append((score, float(np.hypot(distance, ref_z - nominal_dz)), ref_z, ref_y, ref_x, area))

        if not candidates:
            return 0.0, 0.0, 0.0, 0.0, top_psr, 0, False, False
        best = max(candidates, key=lambda c: c[0])
        # Do not count two optimizers on the same broad lobe as two peaks.
        # Use the same spatial exclusion radius as the coarse peak search.
        rivals = [
            c
            for c in candidates
            if c[0] >= 0.92 * best[0] and (np.hypot(c[3] - best[3], c[4] - best[4]) > 3 or abs(c[2] - best[2]) > 1.5)
        ]
        ambiguous = bool(rivals or top_psr < 3.5)
        if ambiguous:
            best = min((c for c in candidates if c[0] >= 0.92 * best[0]), key=lambda c: c[1])
        elif candidates[0][0] >= 0.995 * best[0]:
            # Within one peak keep the FFT seed's aperture for numerical ties.
            best = candidates[0]
        best_rbncc, _, best_dz, best_dy, best_dx, best_area = best

    shift_dz = float(best_dz - nominal_dz) if do_z else 0.0
    shift_dy = float(best_dy - nominal_dy)
    shift_dx = float(best_dx - nominal_dx)
    within_bounds = bool(
        np.hypot(shift_dy, shift_dx) <= max_shift_px and (not do_z or abs(shift_dz) <= max_shift_z + 0.5)
    )
    # RBNCC 与峰旁瓣比（PSR）联合双门控，自动过滤纯黑背景区与失配伪峰
    # PSR 进入所有候选的接受判据。低 PSR 只能提供弱约束，不能凭高相关绕过检查。
    confidence = min(1.0, top_psr / max(min_psr, 1e-6)) if min_psr > 0 else 1.0
    accepted_score = best_rbncc * confidence >= min_rbncc or (
        top_psr >= min_psr and best_rbncc >= max(0.05, 0.35 * min_rbncc)
    )
    valid = bool(within_bounds and accepted_score and best_area > 0)
    if not valid:
        return 0.0, 0.0, 0.0, float(max(best_rbncc, 0.0)), top_psr, int(best_area), False, ambiguous
    return shift_dz, shift_dy, shift_dx, float(np.clip(best_rbncc, 0.0, 1.0)), top_psr, int(best_area), True, ambiguous


def _coarse_pair_ncc_score(
    tile_i: np.ndarray,
    tile_j: np.ndarray,
    nominal_dy: float,
    nominal_dx: float,
    *,
    modality: str,
    max_shift_px: float,
    device: str = "cpu",
) -> float:
    """仅做粗粒度 FFT-NCC 峰值评估（跳过亚像素精化），专供扫描拓扑自动判别使用。"""
    vi = _as_zyx_float32(tile_i)
    vj = _as_zyx_float32(tile_j)
    _, h, w = vi.shape

    w0_y = int(round(max(0.0, nominal_dy)))
    w0_x = int(round(max(0.0, nominal_dx)))
    w1_y = int(round(min(float(h), float(h) + nominal_dy)))
    w1_x = int(round(min(float(w), float(w) + nominal_dx)))
    ov_h = w1_y - w0_y
    ov_w = w1_x - w0_x
    if ov_h < 8 or ov_w < 8:
        return 0.0

    rad_xy = max(1, int(np.ceil(max_shift_px)))
    yi0, yi1 = w0_y, w1_y
    xi0, xi1 = w0_x, w1_x
    nom_yj0 = int(round(w0_y - nominal_dy))
    nom_xj0 = int(round(w0_x - nominal_dx))
    yj0 = max(0, nom_yj0 - rad_xy)
    yj1 = min(h, nom_yj0 + ov_h + rad_xy)
    xj0 = max(0, nom_xj0 - rad_xy)
    xj1 = min(w, nom_xj0 + ov_w + rad_xy)

    min_t_y = max(6, int(round(ov_h * 0.50)))
    min_t_x = max(6, int(round(ov_w * 0.50)))
    cap_y = min(rad_xy, max(2, ov_h // 4))
    cap_x = min(rad_xy, max(2, ov_w // 4))
    need_top = min(cap_y, max(0, rad_xy - (nom_yj0 - yj0)))
    need_bot = min(cap_y, max(0, rad_xy - (yj1 - (nom_yj0 + ov_h))))
    need_left = min(cap_x, max(0, rad_xy - (nom_xj0 - xj0)))
    need_right = min(cap_x, max(0, rad_xy - (xj1 - (nom_xj0 + ov_w))))

    avail_y = max(0, ov_h - min_t_y)
    avail_x = max(0, ov_w - min_t_x)
    if (need_top + need_bot) > avail_y and (need_top + need_bot) > 0:
        sy_sc = avail_y / float(need_top + need_bot)
        trim_top, trim_bot = int(np.floor(need_top * sy_sc)), int(np.floor(need_bot * sy_sc))
    else:
        trim_top, trim_bot = need_top, need_bot
    if (need_left + need_right) > avail_x and (need_left + need_right) > 0:
        sx_sc = avail_x / float(need_left + need_right)
        trim_left, trim_right = int(np.floor(need_left * sx_sc)), int(np.floor(need_right * sx_sc))
    else:
        trim_left, trim_right = need_left, need_right
    trim_top, trim_bot = max(1, trim_top), max(1, trim_bot)
    trim_left, trim_right = max(1, trim_left), max(1, trim_right)

    ty0, ty1 = trim_top, ov_h - trim_bot
    tx0, tx1 = trim_left, ov_w - trim_right
    if (ty1 - ty0) < 6 or (tx1 - tx0) < 6:
        return 0.0

    min_dim = min(h, w)
    if modality == "quantitative_phase":
        sigma_fine = 0.80 if min_dim <= 384 else 1.2
        sigma_coarse = float(np.clip(min(ov_h, ov_w) / 5.0, 4.0, 11.0))
    else:
        sigma_fine = 0.65 if min_dim <= 512 else 0.90
        sigma_coarse = float(np.clip(min(ov_h, ov_w) / 5.0, 3.2, 10.0))

    narrow_overlap = min(ov_h, ov_w) < 40
    dev = torch.device(device)
    with torch.no_grad():
        _, gya, gxa, doga, noise_a = _extract_strip_features(
            vi, yi0, yi1, xi0, xi1, modality=modality, sigma_fine=sigma_fine, sigma_coarse=sigma_coarse, device=dev
        )
        _, gyb, gxb, dogb, noise_b = _extract_strip_features(
            vj, yj0, yj1, xj0, xj1, modality=modality, sigma_fine=sigma_fine, sigma_coarse=sigma_coarse, device=dev
        )
        noise_sigma = max(0.5 * (noise_a + noise_b), 1e-8)

        if narrow_overlap:
            ty_c, sy_c = gya[:, ty0:ty1, tx0:tx1], gyb
            tx_c, sx_c = gxa[:, ty0:ty1, tx0:tx1], gxb
            if sy_c.shape[1] < ty_c.shape[1] or sy_c.shape[2] < ty_c.shape[2]:
                return 0.0
            eps_c = float(ty_c.numel()) * float(max(0.8 * noise_sigma, 1e-7)) ** 2
            ncc_map = 0.5 * (
                _fft_exact_ncc_3d(sy_c, ty_c, eps_var=eps_c, align_z=False)
                + _fft_exact_ncc_3d(sx_c, tx_c, eps_var=eps_c, align_z=False)
            )
        else:
            tmpl_c, srch_c = doga[:, ty0:ty1, tx0:tx1], dogb
            if srch_c.shape[1] < tmpl_c.shape[1] or srch_c.shape[2] < tmpl_c.shape[2]:
                return 0.0
            eps_c = float(tmpl_c.numel()) * float(max(1.5 * noise_sigma, 1e-7)) ** 2
            ncc_map = _fft_exact_ncc_3d(srch_c, tmpl_c, eps_var=eps_c, align_z=False)

        _, oy, ox = ncc_map.shape
        ys_idx = torch.arange(oy, device=dev, dtype=torch.float32)
        xs_idx = torch.arange(ox, device=dev, dtype=torch.float32)
        sdy_grid = (float(yi0 + ty0) - (float(yj0) + ys_idx))[:, None] - float(nominal_dy)
        sdx_grid = (float(xi0 + tx0) - (float(xj0) + xs_idx))[None, :] - float(nominal_dx)
        valid_xy = (sdy_grid * sdy_grid + sdx_grid * sdx_grid) <= float(max_shift_px + 1.0) ** 2
        if not bool(valid_xy.any().item()):
            return 0.0
        peak = float(ncc_map[0][valid_xy].max().item())
        return float(np.clip(peak, 0.0, 1.0))


def score_scan_topology(
    tiles: list[np.ndarray],
    positions_yx: np.ndarray,
    *,
    modality: str,
    max_shift_px: float,
    device: str = "cpu",
    max_eval_dim: int = 512,
) -> float:
    """快速评估候选扫描拓扑的平均相邻互相关得分（自动降采样 + 纯粗 FFT-NCC，零亚像素冗余开销）。

    此函数仅用于 `scan_order="auto"` 判别光栅/蛇形/逆顺螺旋顺序，不会改变后续正式配准的全分辨率精度。
    """
    n = len(tiles)
    first = np.asarray(tiles[0])
    is_3d = first.ndim == 3
    z_dim = first.shape[0] if is_3d else 1
    h, w = first.shape[-2], first.shape[-1]
    z_indices = np.linspace(0, z_dim - 1, min(z_dim, 5), dtype=int)

    def _sample_z_planes(tile: np.ndarray) -> np.ndarray:
        """先按 z_indices 抽层再转 float32，避免为 65+ 层三维体整卷拷贝无用焦面。"""
        arr = np.asarray(tile)
        if arr.ndim == 3:
            return np.asarray(arr[z_indices], dtype=np.float32)
        return np.asarray(arr, dtype=np.float32)[None, :, :]

    # 视野边长超过 max_eval_dim（且 max_eval_dim > 0）时做等比例区域降采样，缩短 3x3 以上大图拓扑搜索耗时
    max_hw = max(h, w)
    if max_eval_dim > 0 and max_hw > max_eval_dim:
        scale = float(max_eval_dim) / float(max_hw)
        dh = max(32, int(round(h * scale)))
        dw = max(32, int(round(w * scale)))
        sy_eff = float(dh) / float(h)
        sx_eff = float(dw) / float(w)
        sub_tiles = [
            np.stack(
                [cv2.resize(plane, (dw, dh), interpolation=cv2.INTER_AREA) for plane in _sample_z_planes(t)],
                axis=0,
            )
            for t in tiles
        ]
        pos_s = np.column_stack([positions_yx[:, 0] * sy_eff, positions_yx[:, 1] * sx_eff])
        shift_s = max(4.0, float(max_shift_px) * max(sy_eff, sx_eff))
        eh, ew = dh, dw
    else:
        sub_tiles = [_sample_z_planes(t) for t in tiles]
        pos_s = positions_yx
        shift_s = float(max_shift_px)
        eh, ew = h, w

    min_area = max(64, int(0.05 * eh * ew))
    scores: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            nom_dy = float(pos_s[j, 0] - pos_s[i, 0])
            nom_dx = float(pos_s[j, 1] - pos_s[i, 1])
            ov_h = min(eh, eh + nom_dy) - max(0.0, nom_dy)
            ov_w = min(ew, ew + nom_dx) - max(0.0, nom_dx)
            if ov_h < 8 or ov_w < 8 or (ov_h * ov_w) < min_area:
                continue
            sc = _coarse_pair_ncc_score(
                sub_tiles[i],
                sub_tiles[j],
                nom_dy,
                nom_dx,
                modality=modality,
                max_shift_px=shift_s,
                device=device,
            )
            scores.append(sc)
    return float(np.mean(scores)) if scores else 0.0


def resolve_auto_scan_order(
    tiles: list[np.ndarray] | np.ndarray,
    grid_shape: tuple[int, int],
    tile_hw: tuple[int, int],
    *,
    overlap: float | tuple[float, float],
    step_hw: tuple[float, float] | None,
    modality: str,
    max_shift_px: float,
    device: str = "cpu",
    max_eval_dim: int = 512,
) -> tuple[str, np.ndarray, dict[str, object]]:
    """自动判别光栅/蛇形/逆顺螺旋扫描顺序：先快速降采样初筛，低分或近似打平时自动回退全分辨率复核。"""
    from .grid_layout import build_nominal_grid_positions

    candidates = (
        ("raster", "snake", "spiral_ccw", "spiral_cw")
        if (grid_shape[0] >= 3 or grid_shape[1] >= 3)
        else ("raster", "snake")
    )

    def _eval_candidates(eval_dim: int) -> tuple[str, np.ndarray, dict[str, float]]:
        best_order = "raster"
        best_score = -1.0
        best_xy: np.ndarray | None = None
        cand_scores: dict[str, float] = {}
        for cand in candidates:
            pos_c = build_nominal_grid_positions(
                grid_shape, tile_hw, overlap=overlap, scan_order=cand, step_hw=step_hw
            )
            sc_c = score_scan_topology(
                tiles,
                pos_c,
                modality=modality,
                max_shift_px=max_shift_px,
                device=device,
                max_eval_dim=eval_dim,
            )
            cand_scores[cand] = sc_c
            if sc_c > best_score:
                best_score = sc_c
                best_order = cand
                best_xy = pos_c
        assert best_xy is not None
        return best_order, best_xy, cand_scores

    best_order, best_xy, cand_scores = _eval_candidates(max_eval_dim)
    sorted_vals = sorted(cand_scores.values(), reverse=True)
    top1 = sorted_vals[0] if sorted_vals else 0.0
    top2 = sorted_vals[1] if len(sorted_vals) > 1 else 0.0
    refined_full_res = False

    # 当降采样后各候选得分普遍偏低或前两名接近/打平时（例如细纹理在 512px 下采样被抹平），
    # 自动以全分辨率重新复核全部候选拓扑，避免误选顺序。
    if max_eval_dim > 0 and max(tile_hw[0], tile_hw[1]) > max_eval_dim and (top1 < 0.25 or (top1 - top2) < 0.05):
        best_order, best_xy, cand_scores = _eval_candidates(0)
        refined_full_res = True

    info: dict[str, object] = {
        "resolved_scan_order": best_order,
        "raster_score": cand_scores.get("raster", 0.0),
        "snake_score": cand_scores.get("snake", 0.0),
        "candidate_scores": cand_scores,
        "full_res_rechecked": refined_full_res,
    }
    return best_order, best_xy, info


def nominal_overlap_links(
    positions: np.ndarray,
    tile_hw: tuple[int, int],
    min_overlap_px: int,
) -> list[PairRegistration]:
    """Known geometry for photometry. Zero RBNCC means no correlation was measured."""
    h, w = tile_hw
    links = []
    min_area = max(min_overlap_px**2, int(0.05 * h * w))
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            delta = positions[j] - positions[i]
            dy, dx = map(float, delta[-2:])
            oh, ow = h - abs(dy), w - abs(dx)
            if min(oh, ow) < min_overlap_px or oh * ow < min_area:
                continue
            links.append(
                PairRegistration(
                    i=i,
                    j=j,
                    nominal_dy=dy,
                    nominal_dx=dx,
                    nominal_dz=float(delta[0]) if len(delta) == 3 else 0.0,
                    shift_dy=0.0,
                    shift_dx=0.0,
                    rbncc=0.0,
                    valid=True,
                    overlap_area=int(oh * ow),
                )
            )
    return links


def register_overlapping_tiles(
    tiles: list[np.ndarray] | np.ndarray,
    nominal_positions: np.ndarray,
    *,
    modality: str = "fluorescence",
    align_z: bool = True,
    max_shift_px: float = 24.0,
    max_shift_z: int = 4,
    min_overlap_px: int = 10,
    min_rbncc: float = 0.25,
    min_psr: float = 6.0,
    device: str = "cpu",
) -> list[PairRegistration]:
    """遍历所有有效相邻重叠视野对（自动跳过面积过小的对角微重叠），执行 2D/3D 亚像素配准。"""
    vols = [_as_zyx_float32(t) for t in tiles]
    n_tiles = len(vols)
    pos = np.asarray(nominal_positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] != n_tiles or pos.shape[1] not in (2, 3):
        raise ValueError(f"nominal_positions 形状必须为 ({n_tiles}, 2) 或 ({n_tiles}, 3)，当前为 {pos.shape}")

    z_dim, h, w = vols[0].shape
    links: list[PairRegistration] = []
    for pair in nominal_overlap_links(pos, (h, w), min_overlap_px):
        i, j = pair.i, pair.j
        nom_dz, nom_dy, nom_dx = pair.nominal_dz, pair.nominal_dy, pair.nominal_dx
        s_dz, s_dy, s_dx, ncc, psr, area, valid, ambiguous = _register_pair(
            vols[i],
            vols[j],
            nom_dy,
            nom_dx,
            nominal_dz=nom_dz,
            modality=modality,
            align_z=(align_z and z_dim >= 3),
            max_shift_px=max_shift_px,
            max_shift_z=max_shift_z,
            min_overlap_px=min_overlap_px,
            min_rbncc=min_rbncc,
            min_psr=min_psr,
            device=device,
        )
        links.append(
            PairRegistration(
                i=i,
                j=j,
                nominal_dz=nom_dz,
                nominal_dy=nom_dy,
                nominal_dx=nom_dx,
                shift_dz=s_dz,
                shift_dy=s_dy,
                shift_dx=s_dx,
                rbncc=ncc,
                psr=psr,
                overlap_area=area,
                valid=valid,
                ambiguous=ambiguous,
            )
        )
    return links
