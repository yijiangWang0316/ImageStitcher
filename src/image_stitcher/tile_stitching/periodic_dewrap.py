"""周期 FFT 定量相位重建（3D PGT / DPC / ODT）边界卷绕脉冲的精确逆 Green 函数去除模块。

物理根因（第一性原理）：
当显微成像系统对每个独立视野 `(H, W)` 在**未做镜像/外推补边**的周期二维 FFT 网格上执行
差分相衬 / 相位梯度断层（DPC / 3D PGT）反演时，二维各向同性 Riesz 相位传递函数满足：
    n_hat(k_y, k_x) = (i * k_y / |k|) * d_y_hat(k_y, k_x) + (i * k_x / |k|) * d_x_hat(k_y, k_x)
由于真实生物样本在单视野对边（`y = 0 <-> H-1`、`x = 0 <-> W-1`）并非周期连续，
原始梯度场在周期缝处产生的阶跃跳变 `Delta_y(x)` 与 `Delta_x(y)` 会在 `(-Delta)^(1/2)` 域
注入一条严格局限于 `0` 与 `H-1`（及 `0` 与 `W-1`）极窄边界带（受光学 NA 截止轻微展宽至数像素）
的偶对称 Dirac 脉冲片；经 `1 / |k|` 反演后，该边界脉冲会以对数/Riesz 长程尾渗透至整个视野内部，
并在零直流约束下将厚组织视野中心整体拉暗（形成与载物台网格严格对齐的暗方框与亮 `#` 框边）。

精确逆解（零可调样本参数、严格线性、严格保持视野均值与线性坡度）：
1. 施加物理各向同性半拉普拉斯正算子 `S = F^{-1}[|k| * F(I - mean(I))]`（`k` 为 cycles/pixel，
   自动兼容非正方形视野 `H != W`）；
2. 仅提取四边极窄带 `m`（默认 `<= 6 px`）上相对紧邻内环 `[2m : 3m]` 的**偶对称超额脉冲**
   `tb`（上下）与 `lr`（左右），并在四角处用邻边平滑外推避免横纵边界片重复计数：
   - 对任意光滑周期样本（如 `cos` 纹理），边界无 Dirac 尖峰，超额脉冲近似为零；
   - 对任意真实宏观线性坡度（如 `a*y + b*x`），其周期跳变为奇对称，被偶对称投影严格剔除（100% 保留）；
3. 以精确 2D Riesz 逆算子回推边界误差场，并施加代数零轴约束：
   - 上下边界片 `F_tb(0, k_x) === 0`（因 `(i * k_y / |k|)|_{k_y=0} === 0`）；
   - 左右边界片 `F_lr(k_y, 0) === 0`（因 `(i * k_x / |k|)|_{k_x=0} === 0`）；
   - `E = F^{-1}[F_tb + F_lr]`，`I_clean = I - E`（零均值误差场，不改变定量折射率 DC 标尺）。

双重安全门控（杜绝任何非周期模态或光滑光学碗面的误触发）：
- 门控 1（单视野物理边界特征）：要求至少一条轴同时满足对边周期相关性 `corr >= 0.45`、
  半拉普拉斯边界脉冲显著度 `impulse_z >= 8.0σ`、一阶差分对数尖点锐度 `cusp_ratio >= 4.0×`
  （荧光/明场/已预裁边图块/周期余弦/线性坡度/光滑二次 `r^2` 光学碗面均被大幅度拒识）；
- 门控 2（样本无关重叠区闭环验证）：在裁边后的实际相邻重叠区上，要求去均值低频 Huber 失配
  严格下降（`loss_after < 0.98 * loss_before`）。未通过任一门控时原样恒等返回。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

_MIN_TILE_DIM = 64
_DEFAULT_BAND_MAX = 6
_MIN_EDGE_CORR = 0.45
_MIN_IMPULSE_Z = 8.0
_MIN_CUSP_RATIO = 4.0
_MAX_OVERLAP_LOSS_RATIO = 0.98


def _resolve_band_width(h: int, w: int, max_band: int = _DEFAULT_BAND_MAX) -> int:
    """根据原始视野尺寸计算安全边界脉冲提取宽度 `m`，确保 `3 * m < min(H, W) // 2`。"""
    return max(2, min(int(max_band), min(int(h), int(w)) // 16))


def _edge_periodic_corr(a: np.ndarray, b: np.ndarray) -> float:
    """计算对边一维剖面（已扣除整幅均值）的周期一致性相关系数。"""
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa > 1e-10 and sb > 1e-10:
        c = float(np.corrcoef(a, b)[0, 1])
        return c if np.isfinite(c) else 0.0
    # 兼容沿切向完全常数的纯一维周期边界脉冲（如合成基准测试）
    ma = float(np.mean(a))
    mb = float(np.mean(b))
    scale = max(abs(ma), abs(mb))
    if sa <= 1e-10 and sb <= 1e-10 and scale > 1e-9:
        return 1.0 if abs(ma - mb) <= 0.05 * scale else 0.0
    return 0.0


class PeriodicRieszDewrapPlan:
    """预计算并复用 `(H, W, device)` 上的物理各向同性 2D Riesz 频域算子。"""

    def __init__(
        self,
        height: int,
        width: int,
        *,
        device: str | torch.device = "cpu",
        band_px: int | None = None,
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        if min(self.height, self.width) < _MIN_TILE_DIM:
            raise ValueError(
                f"周期 Riesz 边界去卷绕要求原始视野至少 {_MIN_TILE_DIM}×{_MIN_TILE_DIM}，"
                f"当前为 ({self.height}, {self.width})"
            )
        self.band_px = _resolve_band_width(self.height, self.width) if band_px is None else int(band_px)
        if self.band_px < 1 or 3 * self.band_px >= min(self.height, self.width) // 2:
            raise ValueError(f"非法边界带宽 band_px={self.band_px}（视野尺寸 {self.height}×{self.width}）")

        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        self.device = dev

        # 采用物理空间频率（cycles/pixel），保证非正方形视野 H != W 时同样严格各向同性
        ky = torch.fft.fftfreq(self.height, device=self.device, dtype=torch.float32)[:, None]
        kx = torch.fft.rfftfreq(self.width, device=self.device, dtype=torch.float32)[None, :]
        kr = torch.sqrt(ky * ky + kx * kx)
        self._kr = kr
        self._inv_kr = torch.where(kr > 0.0, 1.0 / torch.clamp(kr, min=1e-12), torch.zeros_like(kr))

    def dewrap_batch_tensor(self, batch: torch.Tensor) -> torch.Tensor:
        """对 `(N, H, W)` float32 张量执行精确 2D Riesz 偶对称边界脉冲减除。"""
        if batch.ndim != 3 or batch.shape[1] != self.height or batch.shape[2] != self.width:
            raise ValueError(
                f"输入批次形状 {tuple(batch.shape)} 与计划尺寸 (*, {self.height}, {self.width}) 不一致"
            )
        n_batch = batch.shape[0]
        m = self.band_px
        with torch.no_grad():
            x = batch.to(device=self.device, dtype=torch.float32)
            # 先扣除每张切片自身均值，避免如 1.333 +/- 0.005 标尺下的 float32 有效位损失
            x_mean = x.mean(dim=(-2, -1), keepdim=True)
            x0 = x - x_mean
            spec = torch.fft.rfft2(x0)
            src = torch.fft.irfft2(spec * self._kr[None, :, :], s=(self.height, self.width))

            # 上下边界片：扣除 [2m : 3m] 内环参考（抑制光滑周期信号），偶对称投影（100% 保留线性坡度）
            ref_t = src[:, 2 * m : 3 * m, :].mean(dim=1, keepdim=True)
            ref_b = src[:, -3 * m : -2 * m, :].mean(dim=1, keepdim=True)
            tb = 0.5 * ((src[:, :m, :] - ref_t) + (src[:, -m:, :] - ref_b).flip(1))
            # 四角采用邻边均值平滑外推，避免与左右边界片在角点 m×m 区域重复计数
            tb[:, :, :m] = tb[:, :, m : 2 * m].mean(dim=2, keepdim=True)
            tb[:, :, -m:] = tb[:, :, -2 * m : -m].mean(dim=2, keepdim=True)

            # 左右边界片
            ref_l = src[:, m:-m, 2 * m : 3 * m].mean(dim=2, keepdim=True)
            ref_r = src[:, m:-m, -3 * m : -2 * m].mean(dim=2, keepdim=True)
            lr_mid = 0.5 * ((src[:, m:-m, :m] - ref_l) + (src[:, m:-m, -m:] - ref_r).flip(2))
            lr = torch.empty((n_batch, self.height, m), device=self.device, dtype=torch.float32)
            lr[:, m:-m, :] = lr_mid
            lr[:, :m, :] = lr_mid[:, :m, :].mean(dim=1, keepdim=True)
            lr[:, -m:, :] = lr_mid[:, -m:, :].mean(dim=1, keepdim=True)

            sb_tb = torch.zeros_like(src)
            sb_tb[:, :m, :] = tb
            sb_tb[:, -m:, :] = tb.flip(1)

            sb_lr = torch.zeros_like(src)
            sb_lr[:, :, :m] = lr
            sb_lr[:, :, -m:] = lr.flip(2)

            # 精确 2D DPC/Riesz 代数零轴约束：
            # 上下跳变在 k_y == 0 处严格为零；左右跳变在 k_x == 0 处严格为零
            f_tb = torch.fft.rfft2(sb_tb) * self._inv_kr[None, :, :]
            f_tb[:, 0, :] = 0.0
            f_lr = torch.fft.rfft2(sb_lr) * self._inv_kr[None, :, :]
            f_lr[:, :, 0] = 0.0

            err = torch.fft.irfft2(f_tb + f_lr, s=(self.height, self.width))
            return x - err

    def dewrap_plane(self, plane: np.ndarray) -> np.ndarray:
        """对单张原始未裁边 2D `(H, W)` 切片执行边界去卷绕，返回 float32 数组。"""
        arr = np.asarray(plane, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            return arr.copy()
        if float(np.max(arr) - np.min(arr)) <= 1e-12:
            return arr.copy()
        t = torch.from_numpy(np.ascontiguousarray(arr))[None, :, :]
        out = self.dewrap_batch_tensor(t)[0].cpu().numpy()
        return np.asarray(out, dtype=np.float32)

    def dewrap_volume_and_crop(
        self,
        tile: np.ndarray,
        *,
        border_crop_px: int = 0,
        chunk_z: int = 8,
    ) -> np.ndarray:
        """对单视野 2D `(H, W)` 或 3D `(Z, H, W)` 分块去卷绕并立即裁边，严控显存与内存峰值。"""
        c = int(border_crop_px)
        arr = np.asarray(tile, dtype=np.float32)
        if arr.ndim == 2:
            cleaned = self.dewrap_plane(arr)
            return np.ascontiguousarray(cleaned[c:-c, c:-c] if c > 0 else cleaned)
        if arr.ndim != 3:
            raise ValueError(f"仅支持 2D (H, W) 或 3D (Z, H, W) 视野，当前形状为 {arr.shape}")

        z_dim = arr.shape[0]
        out_h = self.height - 2 * c
        out_w = self.width - 2 * c
        out = np.empty((z_dim, out_h, out_w), dtype=np.float32)
        step = max(1, int(chunk_z))
        for z0 in range(0, z_dim, step):
            z1 = min(z_dim, z0 + step)
            chunk = np.ascontiguousarray(arr[z0:z1], dtype=np.float32)
            if not np.all(np.isfinite(chunk)):
                for zi in range(z0, z1):
                    sub = self.dewrap_plane(arr[zi])
                    out[zi] = sub[c:-c, c:-c] if c > 0 else sub
                continue
            cleaned_t = self.dewrap_batch_tensor(torch.from_numpy(chunk))
            if c > 0:
                cleaned_t = cleaned_t[:, c:-c, c:-c]
            out[z0:z1] = cleaned_t.cpu().numpy()
        return out


def detect_periodic_riesz_boundary_artifact(
    raw_planes: Sequence[np.ndarray],
    *,
    device: str | torch.device = "cpu",
    max_samples: int = 16,
) -> tuple[bool, dict[str, Any]]:
    """门控 1：检测原始未裁边二维切片是否存在周期 FFT Riesz 重建边界尖点脉冲。"""
    if not raw_planes:
        return False, {"detected": False, "reason": "empty_input"}

    first = np.asarray(raw_planes[0], dtype=np.float32)
    if first.ndim != 2:
        return False, {"detected": False, "reason": f"expected_2d_got_{first.ndim}d"}
    h, w = first.shape
    if min(h, w) < _MIN_TILE_DIM:
        return False, {"detected": False, "reason": "tile_too_small", "raw_hw": [h, w]}

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    ky = torch.fft.fftfreq(h, device=dev, dtype=torch.float32)[:, None]
    kx = torch.fft.rfftfreq(w, device=dev, dtype=torch.float32)[None, :]
    kr = torch.sqrt(ky * ky + kx * kx)

    m_pad_w = min(64, max(4, w // 8))
    m_pad_h = min(64, max(4, h // 8))
    m_int_h = min(32, max(6, h // 8))
    m_int_w = min(32, max(6, w // 8))
    ref_h = min(8, max(2, m_int_h // 2))
    ref_w = min(8, max(2, m_int_w // 2))

    step_t = max(1, len(raw_planes) // max(1, int(max_samples)))
    sampled = list(raw_planes[::step_t])[:max_samples]

    c_tb_list: list[float] = []
    c_lr_list: list[float] = []
    z_tb_list: list[float] = []
    z_lr_list: list[float] = []
    r_tb_list: list[float] = []
    r_lr_list: list[float] = []

    with torch.no_grad():
        for plane in sampled:
            arr = np.asarray(plane, dtype=np.float32)
            if arr.shape != (h, w) or not np.all(np.isfinite(arr)):
                continue
            if float(np.max(arr) - np.min(arr)) <= 1e-12:
                continue
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(device=dev, dtype=torch.float32)
            t0 = t - t.mean()

            c_tb_list.append(_edge_periodic_corr(t0[0].cpu().numpy(), t0[-1].cpu().numpy()))
            c_lr_list.append(_edge_periodic_corr(t0[:, 0].cpu().numpy(), t0[:, -1].cpu().numpy()))

            # 1D 对数尖点锐度比：区分 1/|k| 边界尖峰（10~700×）与光滑 r^2 二次光学碗面（~1.0×）
            py = t0[:, m_pad_w:-m_pad_w].mean(dim=1).cpu().numpy()
            px = t0[m_pad_h:-m_pad_h, :].mean(dim=0).cpu().numpy()
            d0_y = 0.5 * (abs(float(py[0] - py[1])) + abs(float(py[-1] - py[-2])))
            dref_y = max(
                float(np.median(np.abs(np.diff(py[m_int_h:-m_int_h])))),
                0.5 * (abs(float(py[ref_h] - py[ref_h + 1])) + abs(float(py[-ref_h - 1] - py[-ref_h - 2]))),
                1e-12,
            )
            d0_x = 0.5 * (abs(float(px[0] - px[1])) + abs(float(px[-1] - px[-2])))
            dref_x = max(
                float(np.median(np.abs(np.diff(px[m_int_w:-m_int_w])))),
                0.5 * (abs(float(px[ref_w] - px[ref_w + 1])) + abs(float(px[-ref_w - 1] - px[-ref_w - 2]))),
                1e-12,
            )
            r_tb_list.append(d0_y / dref_y)
            r_lr_list.append(d0_x / dref_x)

            # 半拉普拉斯域边界 Dirac 脉冲片显著度（以内部 MAD 归一化）
            src = torch.fft.irfft2(torch.fft.rfft2(t0) * kr, s=(h, w))
            rm = src[:, m_pad_w:-m_pad_w].mean(dim=1).cpu().numpy()
            cm = src[m_pad_h:-m_pad_h, :].mean(dim=0).cpu().numpy()
            int_r = rm[m_int_h:-m_int_h]
            int_c = cm[m_int_w:-m_int_w]
            med_r = float(np.median(int_r))
            med_c = float(np.median(int_c))
            mad_r = max(1.4826 * float(np.median(np.abs(int_r - med_r))), 1e-12)
            mad_c = max(1.4826 * float(np.median(np.abs(int_c - med_c))), 1e-12)
            z_tb_list.append(abs(0.5 * float(rm[0] + rm[-1]) - med_r) / mad_r)
            z_lr_list.append(abs(0.5 * float(cm[0] + cm[-1]) - med_c) / mad_c)

    if not z_tb_list:
        return False, {"detected": False, "reason": "no_valid_tiles"}

    corr_tb = float(np.median(c_tb_list))
    corr_lr = float(np.median(c_lr_list))
    z_tb = float(np.median(z_tb_list))
    z_lr = float(np.median(z_lr_list))
    cusp_tb = float(np.median(r_tb_list))
    cusp_lr = float(np.median(r_lr_list))

    tb_hit = corr_tb >= _MIN_EDGE_CORR and z_tb >= _MIN_IMPULSE_Z and cusp_tb >= _MIN_CUSP_RATIO
    lr_hit = corr_lr >= _MIN_EDGE_CORR and z_lr >= _MIN_IMPULSE_Z and cusp_lr >= _MIN_CUSP_RATIO
    detected = bool(tb_hit or lr_hit)
    return detected, {
        "detected": detected,
        "sampled_tiles": len(z_tb_list),
        "edge_corr_tb_lr": [round(corr_tb, 4), round(corr_lr, 4)],
        "impulse_z_tb_lr": [round(z_tb, 2), round(z_lr, 2)],
        "cusp_ratio_tb_lr": [round(cusp_tb, 2), round(cusp_lr, 2)],
        "axis_hit_tb_lr": [bool(tb_hit), bool(lr_hit)],
    }


def _verify_dewrap_on_overlaps(
    before_cropped: Sequence[np.ndarray],
    after_cropped: Sequence[np.ndarray],
    positions_yx: np.ndarray,
) -> tuple[bool, dict[str, Any]]:
    """门控 2：在裁边后的实际相邻重叠区上做样本无关低频 Huber 残差闭环验证。"""
    n_tiles = len(before_cropped)
    if n_tiles < 2:
        return False, {"overlap_verified": False, "reason": "single_tile"}

    pos = np.asarray(positions_yx, dtype=np.float64)
    if pos.shape[1] == 3:
        pos = pos[:, 1:3]

    h, w = before_cropped[0].shape
    diffs_before: list[np.ndarray] = []
    diffs_after: list[np.ndarray] = []
    pair_count = 0

    for i in range(n_tiles):
        bi, ai = before_cropped[i], after_cropped[i]
        for j in range(i + 1, n_tiles):
            dy = float(pos[j, 0] - pos[i, 0])
            dx = float(pos[j, 1] - pos[i, 1])
            oy0, oy1 = max(0, int(np.ceil(dy))), min(h, int(np.floor(h + dy)))
            ox0, ox1 = max(0, int(np.ceil(dx))), min(w, int(np.floor(w + dx)))
            oh, ow = oy1 - oy0, ox1 - ox0
            if oh < 12 or ow < 12 or oh * ow < int(0.02 * h * w):
                continue

            sy = max(1, oh // 48)
            sx = max(1, ow // 48)
            yi = np.arange(oy0, oy1, sy, dtype=np.float64)
            xi = np.arange(ox0, ox1, sx, dtype=np.float64)
            if yi.size < 4 or xi.size < 4:
                continue
            gi, gj = np.meshgrid(yi, xi, indexing="ij")
            yj, xj = gi - dy, gj - dx

            bj, aj = before_cropped[j], after_cropped[j]
            db = map_coordinates(bi, [gi, gj], order=1, mode="nearest") - map_coordinates(
                bj, [yj, xj], order=1, mode="nearest"
            )
            da = map_coordinates(ai, [gi, gj], order=1, mode="nearest") - map_coordinates(
                aj, [yj, xj], order=1, mode="nearest"
            )
            # 轻度二维高斯平滑以抑制两帧独立曝光的高频散粒噪声，聚焦真实的低频边界卷绕失配
            sigma = 1.5 if min(db.shape) >= 8 else 0.0
            if sigma > 0.0:
                db = gaussian_filter(db, sigma=sigma, mode="nearest")
                da = gaussian_filter(da, sigma=sigma, mode="nearest")
            # 逐对去均值：与阶段 4 标量基线均衡解耦，只评估块内低频形态一致性
            diffs_before.append((db - float(np.mean(db))).ravel())
            diffs_after.append((da - float(np.mean(da))).ravel())
            pair_count += 1

    if pair_count == 0:
        return False, {"overlap_verified": False, "overlap_pairs": 0, "reason": "no_overlaps"}

    vb = np.concatenate(diffs_before).astype(np.float64)
    va = np.concatenate(diffs_after).astype(np.float64)
    scale = max(1.4826 * float(np.median(np.abs(vb - float(np.median(vb))))), 1e-9)
    delta = 1.5 * scale

    def _huber(vec: np.ndarray) -> float:
        a = np.abs(vec)
        return float(np.mean(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

    loss_b = _huber(vb)
    loss_a = _huber(va)
    ratio = loss_a / max(loss_b, 1e-30)
    verified = bool(loss_b > 1e-18 and ratio < _MAX_OVERLAP_LOSS_RATIO)
    return verified, {
        "overlap_verified": verified,
        "overlap_pairs": int(pair_count),
        "overlap_lf_huber_before": float(loss_b),
        "overlap_lf_huber_after": float(loss_a),
        "overlap_lf_huber_ratio": round(float(ratio), 4),
        "overlap_lf_rms_before": float(np.sqrt(np.mean(vb * vb))),
        "overlap_lf_rms_after": float(np.sqrt(np.mean(va * va))),
    }


def evaluate_and_build_periodic_riesz_plan(
    raw_planes: Sequence[np.ndarray],
    positions_yx: np.ndarray,
    *,
    border_crop_px: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[PeriodicRieszDewrapPlan | None, list[np.ndarray] | None, dict[str, Any]]:
    """执行双重门控（物理边界尖点 + 重叠区闭环验证）；通过时返回可复用计划与去卷绕裁边均值平面。

    未通过任一门控时返回 `(None, None, diagnostics)`，上层保持 100% 比特一致的原样路径。
    """
    detected, det_info = detect_periodic_riesz_boundary_artifact(raw_planes, device=device)
    if not detected:
        return None, None, {"enabled": False, **det_info}

    h, w = np.asarray(raw_planes[0]).shape
    c = int(border_crop_px)
    plan = PeriodicRieszDewrapPlan(h, w, device=device)

    before_cropped: list[np.ndarray] = []
    after_cropped: list[np.ndarray] = []
    for plane in raw_planes:
        arr = np.asarray(plane, dtype=np.float32)
        cleaned = plan.dewrap_plane(arr)
        if c > 0:
            before_cropped.append(arr[c:-c, c:-c])
            after_cropped.append(cleaned[c:-c, c:-c])
        else:
            before_cropped.append(arr)
            after_cropped.append(cleaned)

    verified, ov_info = _verify_dewrap_on_overlaps(before_cropped, after_cropped, positions_yx)
    diag: dict[str, Any] = {
        "enabled": bool(verified),
        "band_px": int(plan.band_px),
        **det_info,
        **ov_info,
    }
    if not verified:
        return None, None, diag
    return plan, after_cropped, diag
