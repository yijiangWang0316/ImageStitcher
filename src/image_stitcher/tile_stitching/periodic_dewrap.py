"""周期 FFT 定量相位重建（3D PGT / DPC / ODT）边界卷绕脉冲的 2D Riesz 逆边界层估计模块。

物理根因（第一性原理）：
当显微成像系统对每个独立视野 `(H, W)` 在**未做镜像/外推补边**的周期二维 FFT 网格上执行
差分相衬 / 相位梯度断层（DPC / 3D PGT）反演时，二维各向同性 Riesz 相位传递函数满足：
    n_hat(k_y, k_x) = (i * k_y / |k|) * d_y_hat(k_y, k_x) + (i * k_x / |k|) * d_x_hat(k_y, k_x)
由于真实生物样本在单视野对边（`y = 0 <-> H-1`、`x = 0 <-> W-1`）并非周期连续，
原始梯度场在周期缝处产生的阶跃跳变 `Delta_y(x)` 与 `Delta_x(y)` 会在 `(-Delta)^(1/2)` 域
注入一条集中于 `0` 与 `H-1`（及 `0` 与 `W-1`）极窄边界带（受光学 NA 截止展宽至数像素）
的**双侧同号偶对称**脉冲片；经 `1 / |k|` 反演后，该边界脉冲会以长程对数尾渗透至整个视野内部，
并在零直流约束下将厚组织视野中心拉暗（形成与载物台网格对齐的暗方框与亮 `#` 框边）。

离散估计与频谱约束（无偏偶对称平均 + 外周单侧细丝保护，零直流）：
1. 施加物理各向同性半拉普拉斯正算子 `S = F^{-1}[|k| * F(I - mean(I))]`（`k` 为 cycles/pixel，
   兼容任意矩形视野 `H != W`）；
2. 仅提取四边极窄带 `m`（默认 `<= 6 px`）上相对紧邻内环 `[2m : 3m]` 的偶对称超额脉冲
   `tb`（上下）与 `lr`（左右）；当两轴同时启用时在四角用邻边均值平滑外推避免角点重复计数。
   注：这是基于 `[2m : 3m]` 内环参考的离散边界层估计器（而非无限解析逆），
   在 `border_crop_px == 0` 的最外圈数像素处仍可能保留少量离散化与 NA 截止残差；
3. 以 2D Riesz 逆算子回推边界误差场，并施加**严格频谱零轴约束**：
   - 上下边界片 `F_tb(0, k_x) === 0`（对应 `(i * k_y / |k|)|_{k_y=0} === 0`）；
   - 左右边界片 `F_lr(k_y, 0) === 0`（对应 `(i * k_x / |k|)|_{k_x=0} === 0`）；
   - 误差场 `E` 严格零均值，不改变定量折射率 DC 标尺；非有限（NaN/Inf）平面逐张隔离绝不扩散。

逐轴、逐 Z 层双重安全门控：
- 门控 1（单视野物理边界特征，先做零 FFT 的 1D 边相关性与双侧尖点预筛）：
  每条轴独立要求对边相关 `corr >= 0.45`、**双侧同号**半拉普拉斯脉冲显著度 `min(|z_0|, |z_{-1}|) >= 8.0σ`、
  **双侧**对数尖点锐度 `min(r_0, r_{-1}) >= 4.0×`（拒识荧光/明场/预裁边/单侧边伪影/光滑周期纹理/二次 `r^2` 碗面）；
- 门控 2（样本无关逐轴重叠区闭环验证，带有限值归一化卷积掩膜）：
  对通过门控 1 的每一条轴**单独**验证低频去均值 Huber 失配下降（`ratio < 0.98`，含对应方向重叠边检验）；
  仅启用通过独立验证的轴，避免单轴卷绕放行对另一轴真实边界结构的误伤。
- 3D 体栈按 Z 层独立评估与记录启用范围，既避免反号卷绕在 Z 均值上互相抵消，也保护干净端层不被误改。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter1d

_MIN_TILE_DIM = 64
_DEFAULT_BAND_MAX = 6
_MIN_EDGE_CORR = 0.45
_MIN_IMPULSE_Z = 8.0
_MIN_CUSP_RATIO = 4.0
_MAX_OVERLAP_LOSS_RATIO = 0.98
_DEFAULT_FFT_VRAM_BUDGET_BYTES = 256 * 1024 * 1024


def _resolve_band_width(h: int, w: int, max_band: int = _DEFAULT_BAND_MAX) -> int:
    """根据原始视野尺寸计算安全边界脉冲提取宽度 `m`，确保 `3 * m < min(H, W) // 2`。"""
    return max(2, min(int(max_band), min(int(h), int(w)) // 16))


def _auto_chunk_z(h: int, w: int, budget_bytes: int = _DEFAULT_FFT_VRAM_BUDGET_BYTES) -> int:
    """按显存/内存工作集预算自动选择 2D FFT 批大小（1920×1920 默认 1 层，峰值 ~183 MiB）。"""
    # 单层在 rfft2/irfft2 及 tb/lr 缓冲期间约占 ~48 字节/像元（含复数频谱与临时张量）
    per_slice_bytes = max(int(h) * int(w) * 48, 1)
    return max(1, min(16, int(budget_bytes // per_slice_bytes)))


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


def _gaussian_filter_masked(arr: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """仅在有限像元上执行归一化高斯平滑，防止单个 NaN/Inf 向邻域扩散。"""
    if sigma <= 0.0:
        return np.where(valid, arr, np.nan)
    if bool(np.all(valid)):
        return gaussian_filter(arr, sigma=sigma, mode="nearest")
    w = valid.astype(np.float64)
    safe = np.where(valid, arr, 0.0).astype(np.float64)
    num = gaussian_filter(safe, sigma=sigma, mode="nearest")
    den = gaussian_filter(w, sigma=sigma, mode="nearest")
    return np.where(valid & (den > 1e-6), num / np.maximum(den, 1e-6), np.nan)


def compress_z_indices(indices: Sequence[int]) -> list[list[int]]:
    """将已排序的 Z 层下标列表压缩为闭区间段 `[[z_start, z_end], ...]` 以便诊断报告阅读。"""
    uniq = sorted({int(z) for z in indices})
    if not uniq:
        return []
    ranges: list[list[int]] = [[uniq[0], uniq[0]]]
    for z in uniq[1:]:
        if z == ranges[-1][1] + 1:
            ranges[-1][1] = z
        else:
            ranges.append([z, z])
    return ranges


def _common_impulse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """对边无偏偶对称脉冲平均（外周单侧真实细丝已由 `_protect_outer_ridge` 在源项估计前隔离）。

    注：在真实生物组织含噪边带上，取 `min(|a|, |b|)` 会引入 `-sigma/sqrt(pi)` 的系统性下偏，
    使 DRG/NC/BRAIN 的残余接缝上升；算术平均对独立边带涨落严格无偏。
    """
    return 0.5 * (a + b)


class PeriodicRieszDewrapPlan:
    """预计算并复用 `(H, W, device)` 上的物理各向同性 2D Riesz 频域算子（支持逐轴开关）。"""

    def __init__(
        self,
        height: int,
        width: int,
        *,
        device: str | torch.device = "cpu",
        band_px: int | None = None,
        enable_tb: bool = True,
        enable_lr: bool = True,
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
        self.enable_tb = bool(enable_tb)
        self.enable_lr = bool(enable_lr)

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

    def dewrap_batch_tensor(
        self,
        batch: torch.Tensor,
        *,
        enable_tb: bool | None = None,
        enable_lr: bool | None = None,
    ) -> torch.Tensor:
        """对 `(N, H, W)` float32 张量按指定轴执行 2D Riesz 偶对称边界脉冲减除。

        包含非有限值（NaN/Inf）的平面会被逐张隔离并原样返回，绝不经 FFT 扩散污染全图。
        """
        if batch.ndim != 3 or batch.shape[1] != self.height or batch.shape[2] != self.width:
            raise ValueError(
                f"输入批次形状 {tuple(batch.shape)} 与计划尺寸 (*, {self.height}, {self.width}) 不一致"
            )
        use_tb = self.enable_tb if enable_tb is None else bool(enable_tb)
        use_lr = self.enable_lr if enable_lr is None else bool(enable_lr)

        with torch.no_grad():
            x_in = batch.to(device=self.device, dtype=torch.float32)
            if (not use_tb and not use_lr) or x_in.shape[0] == 0:
                return x_in.clone()

            # 逐张隔离含 NaN/Inf 或恒值平面，杜绝单点 NaN 经 FFT 扩散到整幅 2D 切片
            finite_rows = torch.isfinite(x_in).all(dim=(-2, -1))
            if not bool(finite_rows.all().item()):
                out = x_in.clone()
                valid_idx = torch.nonzero(finite_rows, as_tuple=False).squeeze(-1)
                if valid_idx.numel() > 0:
                    out[valid_idx] = self.dewrap_batch_tensor(
                        x_in[valid_idx], enable_tb=use_tb, enable_lr=use_lr
                    )
                return out

            return self._dewrap_from_boundary(x_in, self._boundary(self._source(x_in)), use_tb, use_lr)

    def _source(self, x: torch.Tensor) -> torch.Tensor:
        """One mean-free forward model, shared by detection and all axis candidates."""
        spec = torch.fft.rfft2(x - x.mean(dim=(-2, -1), keepdim=True))
        spec.mul_(self._kr)
        return torch.fft.irfft2(spec, s=(self.height, self.width))

    def _boundary(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # These two narrow sufficient statistics do not retain the full source.
        m = self.band_px
        tb = _common_impulse(
            src[:, :m] - src[:, 2 * m : 3 * m].mean(dim=1, keepdim=True),
            (src[:, -m:] - src[:, -3 * m : -2 * m].mean(dim=1, keepdim=True)).flip(1),
        )
        lr = _common_impulse(
            src[:, :, :m] - src[:, :, 2 * m : 3 * m].mean(dim=2, keepdim=True),
            (src[:, :, -m:] - src[:, :, -3 * m : -2 * m].mean(dim=2, keepdim=True)).flip(2),
        )
        return tb, lr

    def _dewrap_from_boundary(self, x_in, boundary, use_tb, use_lr):
        tb, lr = boundary
        m = self.band_px
        # The corner continuation is joint, not the sum of independent corrections.
        if use_tb and use_lr:
            tb, lr = tb.clone(), lr.clone()
            tb[:, :, :m] = tb[:, :, m : 2 * m].mean(dim=2, keepdim=True)
            tb[:, :, -m:] = tb[:, :, -2 * m : -m].mean(dim=2, keepdim=True)
            lr[:, :m] = lr[:, m : 2 * m].mean(dim=1, keepdim=True)
            lr[:, -m:] = lr[:, -2 * m : -m].mean(dim=1, keepdim=True)

        layer = torch.zeros_like(x_in)
        total = None
        if use_tb:
            layer[:, :m] = tb
            layer[:, -m:] = tb.flip(1)
            total = torch.fft.rfft2(layer).mul_(self._inv_kr)
            total[:, 0, :] = 0.0
        if use_lr:
            if use_tb:
                layer.zero_()
            layer[:, :, :m] = lr
            layer[:, :, -m:] = lr.flip(2)
            f_lr = torch.fft.rfft2(layer).mul_(self._inv_kr)
            f_lr[:, :, 0] = 0.0
            total = f_lr if total is None else total.add_(f_lr)
            del f_lr
        del layer
        return x_in - torch.fft.irfft2(total, s=(self.height, self.width))

    def dewrap_plane(
        self,
        plane: np.ndarray,
        *,
        enable_tb: bool | None = None,
        enable_lr: bool | None = None,
    ) -> np.ndarray:
        """对单张原始未裁边 2D `(H, W)` 切片执行边界去卷绕，返回 float32 数组。"""
        use_tb = self.enable_tb if enable_tb is None else bool(enable_tb)
        use_lr = self.enable_lr if enable_lr is None else bool(enable_lr)
        arr = np.asarray(plane, dtype=np.float32)
        if not use_tb and not use_lr:
            return arr.copy()
        if not np.all(np.isfinite(arr)):
            return arr.copy()
        if float(np.max(arr) - np.min(arr)) <= 1e-12:
            return arr.copy()
        t = torch.from_numpy(np.ascontiguousarray(arr))[None, :, :]
        out = self.dewrap_batch_tensor(t, enable_tb=use_tb, enable_lr=use_lr)[0].cpu().numpy()
        return np.asarray(out, dtype=np.float32)

    def dewrap_volume_and_crop(
        self,
        tile: np.ndarray,
        *,
        border_crop_px: int = 0,
        chunk_z: int | None = None,
        vram_budget_bytes: int = _DEFAULT_FFT_VRAM_BUDGET_BYTES,
        enable_tb: bool | None = None,
        enable_lr: bool | None = None,
    ) -> np.ndarray:
        """对单视野 2D `(H, W)` 或 3D `(Z, H, W)` 按显存预算分块去卷绕并立即裁边。"""
        c = int(border_crop_px)
        arr = np.asarray(tile, dtype=np.float32)
        if arr.ndim == 2:
            cleaned = self.dewrap_plane(arr, enable_tb=enable_tb, enable_lr=enable_lr)
            return np.ascontiguousarray(cleaned[c:-c, c:-c] if c > 0 else cleaned)
        if arr.ndim != 3:
            raise ValueError(f"仅支持 2D (H, W) 或 3D (Z, H, W) 视野，当前形状为 {arr.shape}")

        z_dim = arr.shape[0]
        out_h = self.height - 2 * c
        out_w = self.width - 2 * c
        out = np.empty((z_dim, out_h, out_w), dtype=np.float32)
        step = _auto_chunk_z(self.height, self.width, vram_budget_bytes) if chunk_z is None else max(1, int(chunk_z))
        for z0 in range(0, z_dim, step):
            z1 = min(z_dim, z0 + step)
            chunk = np.ascontiguousarray(arr[z0:z1], dtype=np.float32)
            cleaned_t = self.dewrap_batch_tensor(
                torch.from_numpy(chunk), enable_tb=enable_tb, enable_lr=enable_lr
            )
            if c > 0:
                cleaned_t = cleaned_t[:, c:-c, c:-c]
            out[z0:z1] = cleaned_t.cpu().numpy()
        return out


def detect_periodic_riesz_boundary_artifact(
    raw_planes: Sequence[np.ndarray],
    *,
    device: str | torch.device = "cpu",
    max_samples: int = 16,
    plan: PeriodicRieszDewrapPlan | None = None,
) -> tuple[bool, dict[str, Any]]:
    """门控 1：逐轴检测原始未裁边二维切片是否存在**双侧同号**周期 FFT Riesz 重建边界尖点脉冲。"""
    del max_samples
    return _detect_riesz(raw_planes, device, plan, None)


def _detect_riesz(raw_planes, device, plan, boundaries):
    if not raw_planes:
        return False, {"detected": False, "axis_hit_tb_lr": [False, False], "reason": "empty_input"}

    first = np.asarray(raw_planes[0], dtype=np.float32)
    if first.ndim != 2:
        return False, {"detected": False, "axis_hit_tb_lr": [False, False], "reason": f"expected_2d_got_{first.ndim}d"}
    h, w = first.shape
    if min(h, w) < _MIN_TILE_DIM:
        return False, {
            "detected": False,
            "axis_hit_tb_lr": [False, False],
            "reason": "tile_too_small",
            "raw_hw": [h, w],
        }

    m_pad_w = min(64, max(4, w // 8))
    m_pad_h = min(64, max(4, h // 8))
    m_int_h = min(32, max(6, h // 8))
    m_int_w = min(32, max(6, w // 8))
    ref_h = min(8, max(2, m_int_h // 2))
    ref_w = min(8, max(2, m_int_w // 2))

    # 保留旧签名兼容调用方，截取前 N 块会破坏排列不变性。

    valid_arrs: list[np.ndarray] = []
    valid_ids = []
    nonfinite_tiles: list[int] = []
    c_tb_list: list[float] = []
    c_lr_list: list[float] = []
    r_tb_list: list[float] = []
    r_lr_list: list[float] = []

    # 第一步（零 FFT 快速预筛）：检验对边相关性与**双侧** 1D 尖点锐度，非周期切片亚毫秒级直接跳过
    for idx_s, plane in enumerate(raw_planes):
        arr = np.asarray(plane, dtype=np.float32)
        if arr.shape != (h, w):
            continue
        if not np.all(np.isfinite(arr)):
            nonfinite_tiles.append(idx_s)
            continue
        if float(np.max(arr) - np.min(arr)) <= 1e-12:
            continue
        mu = float(np.mean(arr, dtype=np.float64))
        c_tb_list.append(_edge_periodic_corr(arr[0] - mu, arr[-1] - mu))
        c_lr_list.append(_edge_periodic_corr(arr[:, 0] - mu, arr[:, -1] - mu))

        # 要求双侧同时存在尖点（min(d_top, d_bot)），彻底拒识仅单边存在的真实结构或单侧边伪影
        py = arr[:, m_pad_w:-m_pad_w].mean(axis=1, dtype=np.float64)
        px = arr[m_pad_h:-m_pad_h, :].mean(axis=0, dtype=np.float64)
        d0_y = min(abs(float(py[0] - py[1])), abs(float(py[-1] - py[-2])))
        dref_y = max(
            float(np.median(np.abs(np.diff(py[m_int_h:-m_int_h])))),
            0.5 * (abs(float(py[ref_h] - py[ref_h + 1])) + abs(float(py[-ref_h - 1] - py[-ref_h - 2]))),
            1e-12,
        )
        d0_x = min(abs(float(px[0] - px[1])), abs(float(px[-1] - px[-2])))
        dref_x = max(
            float(np.median(np.abs(np.diff(px[m_int_w:-m_int_w])))),
            0.5 * (abs(float(px[ref_w] - px[ref_w + 1])) + abs(float(px[-ref_w - 1] - px[-ref_w - 2]))),
            1e-12,
        )
        r_tb_list.append(d0_y / dref_y)
        r_lr_list.append(d0_x / dref_x)
        valid_arrs.append(arr)
        valid_ids.append(idx_s)

    if not valid_arrs:
        info_empty: dict[str, Any] = {
            "detected": False,
            "axis_hit_tb_lr": [False, False],
            "reason": "no_valid_tiles",
        }
        if nonfinite_tiles:
            info_empty["nonfinite_tile_indices"] = nonfinite_tiles
        return False, info_empty

    corr_tb = float(np.median(c_tb_list))
    corr_lr = float(np.median(c_lr_list))
    cusp_tb = float(np.median(r_tb_list))
    cusp_lr = float(np.median(r_lr_list))

    pre_tb = corr_tb >= _MIN_EDGE_CORR and cusp_tb >= _MIN_CUSP_RATIO
    pre_lr = corr_lr >= _MIN_EDGE_CORR and cusp_lr >= _MIN_CUSP_RATIO
    if not (pre_tb or pre_lr):
        info_fast: dict[str, Any] = {
            "detected": False,
            "sampled_tiles": len(valid_arrs),
            "edge_corr_tb_lr": [round(corr_tb, 4), round(corr_lr, 4)],
            "impulse_z_tb_lr": [0.0, 0.0],
            "cusp_ratio_tb_lr": [round(cusp_tb, 2), round(cusp_lr, 2)],
            "axis_hit_tb_lr": [False, False],
        }
        if nonfinite_tiles:
            info_fast["nonfinite_tile_indices"] = nonfinite_tiles
        return False, info_fast

    # 第二步：仅当至少一轴通过 1D 预筛时，计算半拉普拉斯域双侧同号 Dirac 脉冲显著度
    if plan is None or (plan.height, plan.width) != (h, w):
        plan = PeriodicRieszDewrapPlan(h, w, device=device)

    z_tb_list: list[float] = []
    z_lr_list: list[float] = []
    chunk = _auto_chunk_z(h, w)
    with torch.no_grad():
        for start in range(0, len(valid_arrs), chunk):
            batch = torch.from_numpy(np.stack(valid_arrs[start : start + chunk])).to(plan.device)
            src = plan._source(batch)
            del batch
            rows = src[:, :, m_pad_w:-m_pad_w].mean(dim=2).cpu().numpy()
            cols = src[:, m_pad_h:-m_pad_h, :].mean(dim=1).cpu().numpy()
            if boundaries is not None:
                tb, lr = plan._boundary(src)
                for j in range(len(src)):
                    boundaries[valid_ids[start + j]] = (tb[j : j + 1], lr[j : j + 1])
            del src
            for rm, cm in zip(rows, cols, strict=True):
                int_r = rm[m_int_h:-m_int_h]
                int_c = cm[m_int_w:-m_int_w]
                med_r = float(np.median(int_r))
                med_c = float(np.median(int_c))
                mad_r = max(1.4826 * float(np.median(np.abs(int_r - med_r))), 1e-12)
                mad_c = max(1.4826 * float(np.median(np.abs(int_c - med_c))), 1e-12)
                # 要求对边脉冲同号且双侧均显著（min(|s_0|, |s_{-1}|) / MAD），彻底拒识单侧边脉冲
                rt0, rt1 = float(rm[0]) - med_r, float(rm[-1]) - med_r
                cl0, cl1 = float(cm[0]) - med_c, float(cm[-1]) - med_c
                z_tb_list.append((min(abs(rt0), abs(rt1)) / mad_r) if (rt0 * rt1 > 0.0) else 0.0)
                z_lr_list.append((min(abs(cl0), abs(cl1)) / mad_c) if (cl0 * cl1 > 0.0) else 0.0)

    z_tb = float(np.median(z_tb_list))
    z_lr = float(np.median(z_lr_list))
    tb_hit = bool(pre_tb and z_tb >= _MIN_IMPULSE_Z)
    lr_hit = bool(pre_lr and z_lr >= _MIN_IMPULSE_Z)
    detected = bool(tb_hit or lr_hit)
    info: dict[str, Any] = {
        "detected": detected,
        "sampled_tiles": len(valid_arrs),
        "edge_corr_tb_lr": [round(corr_tb, 4), round(corr_lr, 4)],
        "impulse_z_tb_lr": [round(z_tb, 2), round(z_lr, 2)],
        "cusp_ratio_tb_lr": [round(cusp_tb, 2), round(cusp_lr, 2)],
        "axis_hit_tb_lr": [tb_hit, lr_hit],
    }
    if nonfinite_tiles:
        info["nonfinite_tile_indices"] = nonfinite_tiles
    return detected, info


def _verify_dewrap_on_overlaps(
    before_cropped: Sequence[np.ndarray],
    after_cropped: Sequence[np.ndarray],
    positions_yx: np.ndarray,
    *,
    orientation: str = "all",
) -> tuple[bool, dict[str, Any]]:
    """门控 2：在裁边后的实际相邻重叠区上做样本无关低频 Huber 残差闭环验证（支持按边方向过滤与 NaN 隔离）。

    `orientation`: `"all"`（全部重叠边）、`"tb"`（仅上下相邻边 `|dy| >= |dx|`）、`"lr"`（仅左右相邻边 `|dx| > |dy|`）。
    """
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
    nonfinite_pixels = 0

    for i in range(n_tiles):
        bi, ai = before_cropped[i], after_cropped[i]
        for j in range(i + 1, n_tiles):
            dy = float(pos[j, 0] - pos[i, 0])
            dx = float(pos[j, 1] - pos[i, 1])
            if orientation == "tb" and abs(dy) < abs(dx):
                continue
            if orientation == "lr" and abs(dx) <= abs(dy):
                continue
            oy0, oy1 = max(0, int(np.ceil(dy))), min(h, int(np.floor(h + dy)))
            ox0, ox1 = max(0, int(np.ceil(dx))), min(w, int(np.floor(w + dx)))
            oh, ow = oy1 - oy0, ox1 - ox0
            if oh < 8 or ow < 8 or oh * ow < int(0.02 * h * w):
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
            db_raw = map_coordinates(bi, [gi, gj], order=1, mode="nearest") - map_coordinates(
                bj, [yj, xj], order=1, mode="nearest"
            )
            da_raw = map_coordinates(ai, [gi, gj], order=1, mode="nearest") - map_coordinates(
                aj, [yj, xj], order=1, mode="nearest"
            )
            valid = np.isfinite(db_raw) & np.isfinite(da_raw)
            n_bad = int(valid.size - np.count_nonzero(valid))
            nonfinite_pixels += n_bad
            if int(np.count_nonzero(valid)) < 16:
                continue

            sigma = 1.5 if min(db_raw.shape) >= 8 else 0.0
            db = _gaussian_filter_masked(db_raw, valid, sigma)
            da = _gaussian_filter_masked(da_raw, valid, sigma)
            fin = np.isfinite(db) & np.isfinite(da)
            if int(np.count_nonzero(fin)) < 16:
                continue
            vb_p = db[fin]
            va_p = da[fin]
            # 逐对去均值：与阶段 4 标量基线均衡解耦，只评估块内低频形态一致性
            diffs_before.append((vb_p - float(np.mean(vb_p))).ravel())
            diffs_after.append((va_p - float(np.mean(va_p))).ravel())
            pair_count += 1

    if pair_count == 0:
        out_no: dict[str, Any] = {"overlap_verified": False, "overlap_pairs": 0, "reason": "no_overlaps"}
        if nonfinite_pixels > 0:
            out_no["nonfinite_overlap_samples"] = int(nonfinite_pixels)
        return False, out_no

    vb = np.concatenate(diffs_before).astype(np.float64)
    va = np.concatenate(diffs_after).astype(np.float64)
    scale = max(1.4826 * float(np.median(np.abs(vb - float(np.median(vb))))), 1e-9)
    delta = 1.5 * scale

    def _huber(vec: np.ndarray) -> float:
        a = np.abs(vec)
        return float(np.mean(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

    loss_b = _huber(vb)
    loss_a = _huber(va)
    if not (np.isfinite(loss_b) and np.isfinite(loss_a)):
        return False, {
            "overlap_verified": False,
            "overlap_pairs": int(pair_count),
            "reason": "non_finite_loss",
            "nonfinite_overlap_samples": int(nonfinite_pixels),
        }
    ratio = loss_a / max(loss_b, 1e-30)
    rms_b = float(np.sqrt(np.mean(vb * vb)))
    rms_a = float(np.sqrt(np.mean(va * va)))
    verified = bool(np.isfinite(ratio) and loss_b > 1e-18 and ratio < _MAX_OVERLAP_LOSS_RATIO)
    info: dict[str, Any] = {
        "overlap_verified": verified,
        "overlap_pairs": int(pair_count),
        "overlap_lf_huber_before": float(loss_b),
        "overlap_lf_huber_after": float(loss_a),
        "overlap_lf_huber_ratio": round(float(ratio), 4),
        "overlap_lf_rms_before": rms_b,
        "overlap_lf_rms_after": rms_a,
    }
    if nonfinite_pixels > 0:
        info["nonfinite_overlap_samples"] = int(nonfinite_pixels)
    return verified, info


def _crop_planes(planes: Sequence[np.ndarray], crop: int) -> list[np.ndarray]:
    if crop <= 0:
        return [np.asarray(p, dtype=np.float32) for p in planes]
    return [np.asarray(p, dtype=np.float32)[crop:-crop, crop:-crop] for p in planes]


def evaluate_and_build_periodic_riesz_plan(
    raw_planes: Sequence[np.ndarray],
    positions_yx: np.ndarray,
    *,
    border_crop_px: int = 0,
    device: str | torch.device = "cpu",
    shared_plan: PeriodicRieszDewrapPlan | None = None,
) -> tuple[PeriodicRieszDewrapPlan | None, list[np.ndarray] | None, dict[str, Any]]:
    """执行**逐轴独立**双重门控（双侧同号边界尖点 + 重叠区闭环验证），返回带启用轴配置的计划与裁边平面。

    - 仅对通过门控 1 的轴运行对应方向的单轴门控 2 验证（优先检验对应方向重叠边及总重叠边）；
    - 两轴均通过时进一步校验联合扣除确实优于任一单轴（`loss_both < 0.995 * min(loss_tb, loss_lr)`），
      否则仅保留收益更好的单轴，防止单轴卷绕放行对另一轴真实边界结构的损伤；
    - 未通过任一门控时返回 `(None, None, diagnostics)`，上层保持 100% 比特一致的原样路径。
    """
    if not raw_planes:
        return None, None, {"enabled": False, "active_axes_tb_lr": [False, False], "reason": "empty_input"}
    first = np.asarray(raw_planes[0], dtype=np.float32)
    if first.ndim != 2 or min(first.shape) < _MIN_TILE_DIM:
        _, det_info = detect_periodic_riesz_boundary_artifact(raw_planes, device=device, plan=shared_plan)
        return None, None, {"enabled": False, "active_axes_tb_lr": [False, False], **det_info}

    h, w = first.shape
    work_plan = (
        shared_plan
        if (shared_plan is not None and shared_plan.height == h and shared_plan.width == w)
        else PeriodicRieszDewrapPlan(h, w, device=device)
    )
    chosen_tb, chosen_lr, final_cropped, diag = evaluate_slice_periodic_riesz(
        raw_planes, positions_yx, border_crop_px=border_crop_px, plan=work_plan
    )
    if not (chosen_tb or chosen_lr) or final_cropped is None:
        return None, None, diag

    active_plan = PeriodicRieszDewrapPlan(
        h, w, device=work_plan.device, band_px=work_plan.band_px, enable_tb=chosen_tb, enable_lr=chosen_lr
    )
    return active_plan, final_cropped, diag


def _protect_outer_ridge(plane: np.ndarray, sides: tuple[bool, bool, bool, bool]) -> np.ndarray:
    """仅为源项估计去除外周两行的单侧尖峰。对称卷绕在对边之差中相消。"""
    probe = plane
    for side, enabled in enumerate(sides):
        if not enabled:
            continue
        view = plane.T if side >= 2 else plane
        if side % 2:
            view = view[::-1]
        diff = view[:12] - view[:-13:-1]
        # 用内侧对边差的变化估计局部噪声，避免把平滑组织斜坡当成单侧尖峰。
        # 只沿边缘估计局部趋势。直接外推两个含噪采样会将差分噪声放大数倍。
        trend = uniform_filter1d(diff, size=9, axis=1)
        jump = np.abs(trend[0] - trend[1])
        noise = np.median(np.abs(np.diff(trend[2:], axis=0)), axis=0)
        ridge = (
            (jump > 4 * np.abs(trend[1] - trend[2]))
            & (jump > 8 * np.maximum(noise, 1e-10))
            & (np.abs(diff[0] - diff[1]) >= 0.5 * jump)
        )
        if not ridge.any():
            continue
        if probe is plane:
            probe = plane.copy()
        out = probe.T if side >= 2 else probe
        if side % 2:
            out = out[::-1]
        for j in (0, 1):
            baseline = trend[2] + (2 - j) * (trend[2] - trend[3])
            out[j, ridge] -= (diff[j] - baseline)[ridge]
    return probe


def evaluate_slice_periodic_riesz(
    raw_planes: Sequence[np.ndarray],
    positions_yx: np.ndarray,
    *,
    border_crop_px: int = 0,
    plan: PeriodicRieszDewrapPlan,
    valid_tiles: Sequence[bool] | None = None,
) -> tuple[bool, bool, list[np.ndarray] | None, dict[str, Any]]:
    """复用已有 `plan` 对单个 Z 层执行逐轴双重门控，返回 `(use_tb, use_lr, cropped_planes_or_none, diag)`。

    相比 `evaluate_and_build_periodic_riesz_plan`，不重复分配 GPU 频域算子张量，适合 3D 逐层流式/内存调用。
    """
    # 两道门控使用同一组真实采样，按物理坐标排序固定插值方向与归约顺序。
    pos = np.asarray(positions_yx, dtype=np.float64)[:, -2:]
    order = np.lexsort((pos[:, 1], pos[:, 0]))
    if valid_tiles is not None:
        order = order[np.asarray(valid_tiles, dtype=bool)[order]]
    active = [raw_planes[k] for k in order]
    positions_yx = pos[order]
    # Per-plane cache scoped to this Z and the valid, spatially sorted views.
    boundaries = {}
    detected, det_info = _detect_riesz(active, plan.device, plan, boundaries)
    if "nonfinite_tile_indices" in det_info:
        det_info["nonfinite_tile_indices"] = [int(order[i]) for i in det_info["nonfinite_tile_indices"]]
    if not detected:
        return False, False, None, {"enabled": False, "active_axes_tb_lr": [False, False], **det_info}

    c = int(border_crop_px)
    tb_hit, lr_hit = bool(det_info["axis_hit_tb_lr"][0]), bool(det_info["axis_hit_tb_lr"][1])
    raw_f32 = [np.asarray(p, dtype=np.float32) for p in active]
    before_cropped = _crop_planes(raw_f32, c)

    lower, upper = positions_yx.min(axis=0), positions_yx.max(axis=0)

    def _check(en_tb: bool, en_lr: bool, orient: str) -> tuple[bool, list[np.ndarray], dict[str, Any]]:
        cleaned_c = list(before_cropped)
        valid = list(boundaries)
        chunk = _auto_chunk_z(plan.height, plan.width)
        for start in range(0, len(valid), chunk):
            ids = valid[start : start + chunk]
            probes = []
            changed = []
            for i in ids:
                p = probe = raw_f32[i]
                if c < 2:
                    y, x = positions_yx[i]
                    probe = _protect_outer_ridge(
                        p,
                        (
                            en_tb and y == lower[0] < upper[0],
                            en_tb and y == upper[0] > lower[0],
                            en_lr and x == lower[1] < upper[1],
                            en_lr and x == upper[1] > lower[1],
                        ),
                    )
                if probe is not p:
                    changed.append(len(probes))
                probes.append(probe)
            batch = torch.from_numpy(np.stack(probes)).to(plan.device)
            tb, lr = (torch.cat(items) for items in zip(*(boundaries[i] for i in ids), strict=True))
            if changed:
                # Ridge protection changes the source. Recompute only these probes.
                tb[changed], lr[changed] = plan._boundary(plan._source(batch[changed]))
            out = plan._dewrap_from_boundary(batch, (tb, lr), en_tb, en_lr).cpu().numpy()
            for j, i in enumerate(ids):
                if probes[j] is not raw_f32[i]:
                    out[j] += raw_f32[i] - probes[j]
                cleaned_c[i] = np.ascontiguousarray(out[j, c:-c, c:-c] if c else out[j])
            del batch, tb, lr, out
        # Non-finite and flat planes bypass FFT. Own their memory for in-place bowl correction.
        for i, plane in enumerate(cleaned_c):
            if i not in boundaries:
                cleaned_c[i] = plane.copy()
        ok_all, info_all = _verify_dewrap_on_overlaps(before_cropped, cleaned_c, positions_yx, orientation="all")
        if orient in {"tb", "lr"}:
            ok_dir, info_dir = _verify_dewrap_on_overlaps(before_cropped, cleaned_c, positions_yx, orientation=orient)
            if info_dir.get("overlap_pairs", 0) > 0:
                info_all["directional_huber_ratio"] = info_dir.get("overlap_lf_huber_ratio")
                info_all["directional_pairs"] = info_dir.get("overlap_pairs")
                ok_axis = bool(
                    ok_dir
                    and np.isfinite(info_all.get("overlap_lf_huber_ratio", np.nan))
                    and float(info_all["overlap_lf_huber_ratio"]) < 1.0
                )
                return ok_axis, cleaned_c, info_all
        return ok_all, cleaned_c, info_all

    tb_ok = False
    lr_ok = False
    tb_c: list[np.ndarray] | None = None
    lr_c: list[np.ndarray] | None = None
    tb_info: dict[str, Any] = {}
    lr_info: dict[str, Any] = {}
    if tb_hit:
        tb_ok, tb_c, tb_info = _check(True, False, "tb")
    if lr_hit:
        lr_ok, lr_c, lr_info = _check(False, True, "lr")

    chosen_tb = False
    chosen_lr = False
    final_c: list[np.ndarray] | None = None
    final_ov: dict[str, Any] = {"overlap_verified": False}
    if tb_ok and lr_ok:
        l_tb = float(tb_info.get("overlap_lf_huber_after", np.inf))
        l_lr = float(lr_info.get("overlap_lf_huber_after", np.inf))
        # 立即释放较差的单轴缓冲，避免同时驻留 tb_c / lr_c / both_c 三份全视野列表
        if l_tb <= l_lr:
            best_single_axis, best_single_c, best_single_info, best_single_l = "tb", tb_c, tb_info, l_tb
            lr_c = None
        else:
            best_single_axis, best_single_c, best_single_info, best_single_l = "lr", lr_c, lr_info, l_lr
            tb_c = None
        both_ok, both_c, both_info = _check(True, True, "all")
        l_both = float(both_info.get("overlap_lf_huber_after", np.inf))
        if both_ok and l_both < 0.995 * best_single_l:
            chosen_tb, chosen_lr, final_c, final_ov = True, True, both_c, both_info
        elif best_single_axis == "tb":
            chosen_tb, final_c, final_ov = True, best_single_c, best_single_info
        else:
            chosen_lr, final_c, final_ov = True, best_single_c, best_single_info
    elif tb_ok:
        chosen_tb, final_c, final_ov = True, tb_c, tb_info
    elif lr_ok:
        chosen_lr, final_c, final_ov = True, lr_c, lr_info
    else:
        final_ov = tb_info if tb_info else lr_info

    enabled = bool(chosen_tb or chosen_lr)
    diag: dict[str, Any] = {
        "enabled": enabled,
        "band_px": int(plan.band_px),
        "active_axes_tb_lr": [chosen_tb, chosen_lr],
        **det_info,
        **final_ov,
    }
    if tb_info:
        diag["tb_overlap_ratio"] = tb_info.get("overlap_lf_huber_ratio")
    if lr_info:
        diag["lr_overlap_ratio"] = lr_info.get("overlap_lf_huber_ratio")
    if not enabled or final_c is None:
        return False, False, None, diag
    # 恢复调用顺序。外推图块只用于融合回填，不施加本层的去卷绕。
    result = _crop_planes(raw_planes, c)
    for k, plane in zip(order, final_c, strict=True):
        result[k] = plane
    if valid_tiles is not None:
        for k in np.flatnonzero(~np.asarray(valid_tiles, dtype=bool)):
            result[k] = result[k].copy()
    return chosen_tb, chosen_lr, result, diag


def aggregate_per_slice_riesz_diagnostics(
    slice_records: Sequence[tuple[int, dict[str, Any]]],
    *,
    total_z_slices: int,
    band_px: int,
) -> dict[str, Any]:
    """将三维逐层 2D Riesz 门控记录汇总为紧凑、可 JSON 序列化的诊断字典。"""
    enabled_zs: list[int] = []
    tb_only = 0
    lr_only = 0
    both = 0
    none_cnt = 0
    rms_b_list: list[float] = []
    rms_a_list: list[float] = []
    ratio_list: list[float] = []
    ztb_list: list[float] = []
    zlr_list: list[float] = []

    for z_idx, d in slice_records:
        axes = d.get("active_axes_tb_lr", [False, False])
        utb, ulr = bool(axes[0]), bool(axes[1])
        if utb or ulr:
            enabled_zs.append(int(z_idx))
            if utb and ulr:
                both += 1
            elif utb:
                tb_only += 1
            else:
                lr_only += 1
            if "overlap_lf_rms_before" in d:
                rms_b_list.append(float(d["overlap_lf_rms_before"]))
            if "overlap_lf_rms_after" in d:
                rms_a_list.append(float(d["overlap_lf_rms_after"]))
            if "overlap_lf_huber_ratio" in d:
                ratio_list.append(float(d["overlap_lf_huber_ratio"]))
            if "impulse_z_tb_lr" in d:
                ztb_list.append(float(d["impulse_z_tb_lr"][0]))
                zlr_list.append(float(d["impulse_z_tb_lr"][1]))
        else:
            none_cnt += 1

    any_enabled = bool(enabled_zs)
    summary: dict[str, Any] = {
        "enabled": any_enabled,
        "scope": "per_z_slice",
        "band_px": int(band_px),
        "total_z_slices": int(total_z_slices),
        "evaluated_z_slices": len(slice_records),
        "enabled_z_count": len(enabled_zs),
        "enabled_z_ranges": compress_z_indices(enabled_zs),
        "axes_counts": {"both": both, "tb_only": tb_only, "lr_only": lr_only, "none": none_cnt},
        "active_axes_tb_lr": [bool(both + tb_only > 0), bool(both + lr_only > 0)],
    }
    if any_enabled:
        summary["overlap_verified"] = True
        summary["overlap_lf_rms_before"] = float(np.median(rms_b_list)) if rms_b_list else 0.0
        summary["overlap_lf_rms_after"] = float(np.median(rms_a_list)) if rms_a_list else 0.0
        summary["overlap_lf_huber_ratio"] = round(float(np.median(ratio_list)), 4) if ratio_list else 1.0
        if ztb_list:
            summary["impulse_z_tb_lr"] = [round(float(np.median(ztb_list)), 2), round(float(np.median(zlr_list)), 2)]
    return summary
