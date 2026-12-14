"""成像模态定义、自动识别规则与各阶段物理处理策略配置。

为什么要把“成像模态”单独收口到这一个文件？
不同显微镜拍出来的图像，物理成像规律完全不同：
1. 荧光（宽场 / 共聚焦 / STED）：信号是发光强度（非负、背景暗、细胞亮），镜头暗角和激光功率波动都是“乘性”的；
2. 无标记定量相位 / 折射率（3D PGT / ODT）：像素值代表折射率或光程差（常围绕水 1.333 上下波动，甚至带负值），
   光学像差和缺锥效应表现为“加性”背景碗面与逐层基线偏移，绝不能做乘性除法或对数裁剪；
3. 透射明场：光源在背面照过来，背景亮、细胞吸收光变暗（强负偏态），暗角仍是乘性，但背景在“上方”（需形态学闭运算提取）。

本模块将上述差异整理为显式的 `ModalityPolicy` 策略表，后续平场校正、配准预处理、光度均衡与边角填充
统一查表执行，避免各处散落隐晦的 if/else 判断。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

# 对外公开的模态标识常量
MODALITY_AUTO = "auto"
MODALITY_FLUORESCENCE = "fluorescence"
MODALITY_QUANTITATIVE_PHASE = "quantitative_phase"
MODALITY_BRIGHTFIELD = "brightfield"

SUPPORTED_MODALITIES = (
    MODALITY_AUTO,
    MODALITY_FLUORESCENCE,
    MODALITY_QUANTITATIVE_PHASE,
    MODALITY_BRIGHTFIELD,
)


@dataclass(frozen=True)
class ModalityPolicy:
    """单一成像模态在拼接各阶段的显式物理策略配置。"""

    # 模态标准标识与中文说明
    name: str
    label: str
    # 阶段 1：vignetting_mode="auto" 时默认使用的平场/背景碗面模型
    default_vignetting_mode: str
    # 阶段 2：配准前是否对强度取对数（荧光线性化乘性暗角，明场对应朗伯-比尔光密度；定量相位保持线性双极性）
    use_log_registration: bool
    # 阶段 4：photometry_mode="auto" 时 2D / 3D 各自默认的光度或基线均衡方式
    default_photometry_2d: str
    default_photometry_3d: str
    # 阶段 5 后处理：fill_mode="auto" 时未覆盖边角的填充方式（"zero" 填 0，"median" 填背景中位数）
    default_fill_mode: str
    # 推荐给用户的接缝融合模式（供文档与诊断提示使用）
    recommended_blend_mode: str
    # 一句话物理解释
    physics_summary: str


MODALITY_POLICIES: dict[str, ModalityPolicy] = {
    MODALITY_FLUORESCENCE: ModalityPolicy(
        name=MODALITY_FLUORESCENCE,
        label="荧光显微（宽场 / 共聚焦 / STED）",
        default_vignetting_mode="polynomial",
        use_log_registration=True,
        default_photometry_2d="multiplicative",
        default_photometry_3d="multiplicative",
        default_fill_mode="zero",
        recommended_blend_mode="feather",
        physics_summary="暗底亮前景的乘性发光模型：需扣除相机暗偏置、补偿乘性照明暗角并做对数曝光增益均衡。",
    ),
    MODALITY_QUANTITATIVE_PHASE: ModalityPolicy(
        name=MODALITY_QUANTITATIVE_PHASE,
        label="无标记定量相位 / 折射率（3D PGT / ODT）",
        default_vignetting_mode="additive_polynomial",
        use_log_registration=False,
        default_photometry_2d="additive",
        default_photometry_3d="additive_per_slice",
        default_fill_mode="median",
        recommended_blend_mode="poisson",
        physics_summary=(
            "围绕介质基线（如水 1.333）双极性波动的加性模型："
            "保持线性量纲，采用重叠差分偶基底碗面、Z 平滑逐层加性基线与屏蔽泊松融合。"
        ),
    ),
    MODALITY_BRIGHTFIELD: ModalityPolicy(
        name=MODALITY_BRIGHTFIELD,
        label="透射明场（光吸收成像）",
        default_vignetting_mode="ellipsoidal",
        use_log_registration=True,
        default_photometry_2d="multiplicative",
        default_photometry_3d="multiplicative",
        default_fill_mode="median",
        recommended_blend_mode="overlap_cosine",
        physics_summary="亮底暗前景的透射吸收模型：用形态学闭运算提取亮背景照明穹顶，按朗伯-比尔定律在对数域配准并做乘性平场与曝光均衡。",
    ),
}


def get_modality_policy(modality: str) -> ModalityPolicy:
    """按解析后的具体模态名查询对应物理策略；传入非法名称时立即报错。"""
    if modality not in MODALITY_POLICIES:
        valid = ", ".join(MODALITY_POLICIES)
        raise ValueError(f"未识别的具体成像模态 modality={modality!r}，可选值：{valid}")
    return MODALITY_POLICIES[modality]


def should_enforce_nonnegative_poisson(
    resolved_modality: str,
    *,
    explicit_modality: str = MODALITY_AUTO,
    mod_stats: dict[str, Any] | None = None,
) -> bool:
    """统一 RAM 与流式引擎的泊松非负物理约束决策。

    - 显式声明的成像模态优先于自动检测置信度（显式荧光始终执行物理零下界，显式相位/明场不截断）；
    - 仅在自动模态推断（`explicit_modality == "auto"`）且置信度为 `low` 时保守关闭非负截断。
    """
    if resolved_modality != MODALITY_FLUORESCENCE:
        return False
    if explicit_modality != MODALITY_AUTO:
        return True
    return (mod_stats or {}).get("confidence") != "low"


def resolve_blend_mode(
    blend_mode: str,
    modality: str,
    *,
    n_tiles: int = 1,
    is_sparse_bg: bool = False,
) -> str:
    """将 `blend_mode="auto"` 按成像模态与网格规模解析为具体融合策略。

    显式指定的具体融合模式始终原样保留；仅在 `blend_mode="auto"` 时生效：
    - 无标记定量相位 / 折射率（3D PGT / ODT）-> `poisson`（消除缺锥晕轮马赫带并保锐度）；
    - 透射明场 -> `overlap_cosine`（按实际重叠宽度自适应余弦淡入淡出）；
    - 荧光显微：
      - 大规模连续背景宽场拼图（`n_tiles >= 12` 且非稀疏暗背景）-> `poisson`（抑制大组织宏观慢变残余条纹）；
      - 共聚焦 / STED 稀疏暗背景或中小规模宽场拼图 -> `feather`（边界平滑、无零底振铃且耗时低）。
    """
    if blend_mode != "auto":
        return blend_mode
    policy = get_modality_policy(modality)
    if modality == MODALITY_FLUORESCENCE and (not is_sparse_bg) and int(n_tiles) >= 12:
        return "poisson"
    return policy.recommended_blend_mode


def _project_tile_for_modality(tile: np.ndarray) -> np.ndarray:
    """将 2D (Y, X) 或 3D (Z, Y, X) 视野投影为横向二维均值图，用于快速统计强度分布。"""
    arr = np.asarray(tile, dtype=np.float32)
    if arr.ndim == 3:
        return arr.mean(axis=0, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    raise ValueError(f"输入视野维度必须为 2D (Y, X) 或 3D (Z, Y, X)，当前为 {arr.shape}")


def detect_imaging_modality(
    tiles: Sequence[np.ndarray] | np.ndarray,
    *,
    encoding_hint: str = "auto",
) -> tuple[str, dict[str, Any]]:
    """根据多视野像素值分布的符号、中位数基线与偏态特征自动判别成像模态（支持 `encoding_hint` 编码提示）。

    参数：
    - `encoding_hint`: `"auto"`（默认，仅依像素与位深推断）或 `"ri_uint16"`（明确声明输入为
      `(RI - 1.0) * 65535` 线性偏移量化折射率，统一换算回物理折射率分母避免编码依赖）。

    判别顺序严格按物理特征区分度从强到弱排列：
    1. 显式 `ri_uint16` 编码提示或负值下尾（p0.1 < -1e-4）-> `quantitative_phase`；
    2. 物理浮点折射率标尺（`1.05 <= p50 <= 2.0`，严格高于 `[0, 1]` 归一化明场）且围绕介质基线窄幅起伏
       -> `quantitative_phase`；
    3. `uint16` 偏移折射率带（`16384 <= p50 <= 32768`）且存在双侧相位起伏（`upper_tail >= 0.15 * lower_tail`）
       时，采用与原始浮点等价的分母 `p50 + 65535` 校验下尾与离散度，确保 `(RI - 1) * 65535` 编码一致性；
    4. 亮背景 + 暗吸收负偏态（含低对比度 `>= 1.5%` 下尾明场）-> `brightfield`；
    5. 其余非负浮点窄幅基线或高基座整数对称分布 -> `quantitative_phase`；
    6. 其余非负暗背景亮前景分布 -> `fluorescence`。

    `stats["confidence"]` 标明 `"high"` 或 `"low"`；低置信度时建议优先通过采集元数据或显式 `--modality` 指定。
    """
    if encoding_hint not in {"auto", "ri_uint16"}:
        raise ValueError(f"不支持的 encoding_hint={encoding_hint!r}，可选 'auto' 或 'ri_uint16'")

    planes = [_project_tile_for_modality(t) for t in tiles]
    # 确定性等距抽样至约 128x128，确保大视野也能在毫秒内完成判别
    samples = []
    for p in planes:
        step_y = max(1, p.shape[0] // 128)
        step_x = max(1, p.shape[1] // 128)
        samples.append(p[::step_y, ::step_x].ravel())
    raw_vals = np.concatenate(samples).astype(np.float64)
    vals = raw_vals[np.isfinite(raw_vals)]
    if vals.size == 0:
        return MODALITY_FLUORESCENCE, {"confidence": "low", "reason": "no_finite_pixels"}

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    p001, p1, p10, p50, p90, p99 = [float(x) for x in np.percentile(vals, [0.1, 1.0, 10.0, 50.0, 90.0, 99.0])]
    std = float(np.std(vals))
    rel_std = std / max(abs(p50), 1e-6)
    upper_tail = max(p99 - p50, 0.0)
    lower_tail = max(p50 - p1, 0.0)
    rel_lower_tail = lower_tail / max(abs(p50), 1e-6)

    first_dtype = np.asarray(tiles[0]).dtype
    is_float = first_dtype.kind == "f"
    is_u16 = first_dtype == np.dtype(np.uint16)

    stats: dict[str, Any] = {
        "min": v_min,
        "p001": p001,
        "p1": p1,
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "p99": p99,
        "max": v_max,
        "std": std,
        "rel_std": rel_std,
        "rel_lower_tail": rel_lower_tail,
        "encoding_hint": encoding_hint,
        "confidence": "high",
    }

    if encoding_hint == "ri_uint16":
        stats["source"] = "encoding_hint"
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 1a：存在明显负值（有符号相位/光程差），直接判为无标记定量相位
    if p001 < -1e-4 and np.count_nonzero(vals < -1e-4) >= 2:
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 1b：物理浮点折射率标尺（水基线约 1.333，p50 严格高于归一化 [0, 1] 明场上界 1.05）
    if is_float and 1.05 <= p50 <= 2.0 and v_max <= 3.0 and rel_std < 0.08 and rel_lower_tail < 0.08:
        if lower_tail > 1.6 * max(upper_tail, 1e-6) and rel_lower_tail >= 0.02:
            stats["confidence"] = "low"
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 1c：uint16 偏移编码折射率 (RI - 1.0) * 65535（典型介质基线 p50 ∈ [16384, 32768]）
    # 存在双侧相位起伏时换算回物理分母 (p50 + 65535)，消除减一量化带来的 4× 比例失真
    if is_u16 and 16384.0 <= p50 <= 32768.0 and v_max < 55000.0:
        ri_denom = p50 + 65535.0
        ri_rel_std = std / ri_denom
        ri_rel_lower = lower_tail / ri_denom
        is_two_sided = upper_tail >= 0.15 * max(lower_tail, 1e-6)
        if is_two_sided and ri_rel_std < 0.08 and ri_rel_lower < 0.08 and upper_tail < 1.8 * max(lower_tail, 1e-6):
            if lower_tail > 1.6 * max(upper_tail, 1e-6):
                stats["confidence"] = "low"
            return MODALITY_QUANTITATIVE_PHASE, stats
        if ri_rel_std < 0.08 and ri_rel_lower < 0.08:
            stats.update(confidence="low", reason="ambiguous_uint16_baseline")
            return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 2：透射明场（高亮背景 + 暗吸收负偏态，覆盖低对比度 >= 1.5% 下尾明场）
    if v_max > 0.0 and p50 > 0.35 * v_max and lower_tail > 1.6 * max(upper_tail, 1e-6) and rel_lower_tail >= 0.015:
        if rel_lower_tail < 0.05:
            stats["confidence"] = "low"
        return MODALITY_BRIGHTFIELD, stats

    # 规则 3：其余非负浮点窄幅基线或高直流偏置整数对称分布
    if is_float and abs(p50) > 0.1 and rel_std < 0.08:
        return MODALITY_QUANTITATIVE_PHASE, stats
    if p50 > 1000.0 and rel_std < 0.04 and upper_tail < 1.8 * max(lower_tail, 1e-6):
        if is_u16:
            stats.update(confidence="low", reason="ambiguous_uint16_baseline")
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 4：默认归入荧光模态（后续在阶段 1 内部进一步区分宽场漫反射背景与共聚焦暗背景）
    return MODALITY_FLUORESCENCE, stats


def resolve_uncertain_modality(
    tiles: Sequence[np.ndarray],
    positions: np.ndarray,
    guess: str,
    stats: dict[str, Any],
) -> str:
    """Compare one-offset and one-gain models on held-out pixels in original units.

    Evidence can select registration features, never an absolute RI calibration.
    A tie, dark overlap, or flat strip cannot distinguish the two models.
    """
    planes = [_project_tile_for_modality(t) for t in tiles]
    h, w = planes[0].shape
    errors = []
    xy = positions[:, -2:]
    for i, plane in enumerate(planes):
        for j in range(i + 1, len(planes)):
            dy, dx = xy[j] - xy[i]
            y0, y1 = max(0, int(np.ceil(dy))), min(h, int(np.floor(h + dy)))
            x0, x1 = max(0, int(np.ceil(dx))), min(w, int(np.floor(w + dx)))
            if min(y1 - y0, x1 - x0) < 4:
                continue
            y, x = np.mgrid[y0 : y1 : max(1, (y1 - y0) // 64), x0 : x1 : max(1, (x1 - x0) // 64)]
            a = plane[y, x]
            b = map_coordinates(planes[j], (y - dy, x - dx), order=1, mode="nearest")
            good = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            checker = np.indices(good.shape).sum(axis=0) % 2 == 0
            fit = good & checker
            test = good & ~fit
            if min(fit.sum(), test.sum()) < 32 or np.ptp(b[fit]) == 0:
                continue
            offset = np.median(a[fit] - b[fit])
            gain = np.median(a[fit] / b[fit])
            errors.append((np.mean(np.abs(a[test] - b[test] - offset)), np.mean(np.abs(a[test] - gain * b[test]))))
    evidence = "inconclusive"
    if errors:
        add, mul = np.median(errors, axis=0)
        stats.update(additive_mae=float(add), multiplicative_mae=float(mul))
        if add < 0.8 * mul:
            evidence = "additive"
            guess = MODALITY_QUANTITATIVE_PHASE
        elif mul < 0.8 * add:
            evidence = "multiplicative"
            guess = MODALITY_BRIGHTFIELD if stats.get("p50", 0) > 0.35 * stats.get("max", 0) else MODALITY_FLUORESCENCE
    stats.update(overlap_evidence=evidence, overlap_pairs=len(errors), preserve_scale=True)
    return guess
