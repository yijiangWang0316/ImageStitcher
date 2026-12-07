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

from dataclasses import dataclass

import numpy as np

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


def detect_imaging_modality(tiles: list[np.ndarray] | np.ndarray) -> tuple[str, dict[str, float]]:
    """根据多视野像素值分布的符号、中位数基线与偏态特征自动判别成像模态。

    判别顺序严格按物理特征区分度从强到弱排列：
    1. 存在明显负值（< -1e-4），或浮点值围绕非零基线窄幅波动（如折射率 1.333 ± 0.01）-> `quantitative_phase`；
    2. 中位数偏高且下尾远长于上尾（亮背景里分布着暗细胞）-> `brightfield`；
    3. 16 位整数高直流偏置 + 窄对称波动（常见于量化编码的相位/折射率 TIFF）-> `quantitative_phase`；
    4. 其余非负、背景低、前景亮的分布 -> `fluorescence`。
    """
    planes = [_project_tile_for_modality(t) for t in tiles]
    # 确定性等距抽样至约 128x128，确保大视野也能在毫秒内完成判别
    samples = []
    for p in planes:
        step_y = max(1, p.shape[0] // 128)
        step_x = max(1, p.shape[1] // 128)
        samples.append(p[::step_y, ::step_x].ravel())
    vals = np.concatenate(samples).astype(np.float64)

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    p1, p10, p50, p90, p99 = [float(x) for x in np.percentile(vals, [1.0, 10.0, 50.0, 90.0, 99.0])]
    std = float(np.std(vals))
    rel_std = std / max(abs(p50), 1e-6)
    upper_tail = max(p99 - p50, 0.0)
    lower_tail = max(p50 - p1, 0.0)

    first_dtype = np.asarray(tiles[0]).dtype
    stats = {
        "min": v_min,
        "p1": p1,
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "p99": p99,
        "max": v_max,
        "std": std,
        "rel_std": rel_std,
    }

    # 规则 1a：存在明显负值（有符号相位/光程差），直接判为无标记定量相位
    if v_min < -1e-4:
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 2：透射明场（高亮背景 + 暗吸收样本导致强负偏态，且 1% 分位相对背景至少有 5% 真实光吸收跌落；
    # 既保证归一化 [0, 1] float32 明场不被误判，又防止 3D PGT / ODT 围绕 1.333 的 <1% 缺锥暗晕被误判为明场）
    rel_lower_tail = lower_tail / max(abs(p50), 1e-6)
    if (
        v_max > 0.0
        and p50 > 0.35 * v_max
        and lower_tail > 1.6 * max(upper_tail, 1e-6)
        and rel_lower_tail >= 0.05
    ):
        return MODALITY_BRIGHTFIELD, stats

    # 规则 1b：非负浮点数据围绕非零介质基线（如水折射率 1.333）窄幅起伏
    if first_dtype.kind == "f" and abs(p50) > 0.1 and rel_std < 0.08:
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 3：整数偏移编码的定量相位/折射率（高直流基座 + 极窄对称方差）
    if p50 > 1000.0 and rel_std < 0.04 and upper_tail < 1.8 * max(lower_tail, 1e-6):
        return MODALITY_QUANTITATIVE_PHASE, stats

    # 规则 4：默认归入荧光模态（后续在阶段 1 内部进一步区分宽场漫反射背景与共聚焦暗背景）
    return MODALITY_FLUORESCENCE, stats
