# ImageStitcher

**物理驱动、零模型权重的 2D/3D 全模态显微图像拼接与单图接缝消除工具包**

ImageStitcher 面向荧光显微（宽场、共聚焦、STED）、无标记定量相位/折射率（3D PGT / ODT）与透射明场显微成像，提供从原始多视野图像块（2D/3D）到无缝大视野全图的一体化纯物理重建管线，同时支持对已合并但残留周期性暗角方格与十字黑缝的单张大图进行盲修复。

---

## 核心特性

- **全模态自适应物理建模**：自动识别荧光、无标记定量相位/折射率（双极性 Δn / 1.333 RI 基线）与透射明场，按光学物理机理自动切换乘性暗角平场或零均值加性背景碗面模型。
- **四向扫描拓扑自动判别**：`scan_order="auto"` 自动依据重叠区互相关判别光栅（`raster`）、蛇形（`snake`）、中心外扩逆时针螺旋（`spiral_ccw`）与顺时针螺旋（`spiral_cw`）顺序，无需反复手试。
- **样本无关的重叠区平场与碗面精修**：在完成亚像素配准后，利用重叠区对数比值（暗背景稀疏共聚焦）与偶基底差分（无标记 3D PGT）严格消去未知样本分布影响，避免平坦共聚焦伪造暗角或致密组织拉偏光学碗面。
- **GPU/CPU 三维亚像素配准与鲁棒全局平差**：采用 2D Immerkaer 拉普拉斯噪声估计 + 解析正交 Legendre 去趋势 + 优化/门控解耦 RBNCC，结合 2D/3D 各向异性多尺度 Huber IRLS 弹簧网络，亚像素误差 `< 0.25 px`，空白暗视野零漂移。
- **幺正傅里叶 + 能量守恒 C² 屏蔽泊松无缝融合（`blend_mode="poisson"`）**：全通傅里叶亚像素移位彻底消除双线性模糊与噪声方差衰减；C² 升余弦梯度平滑融合与局部二阶矩能量守恒同步消除缺锥晕轮马赫带、1-px 切缝线与背景颗粒悬崖（1-px 噪声悬崖降低 **89.1%**，细胞锐度较传统多频段提升 **+33.7%**）。
- **已拼接单图盲去缝（`mosaic_seam_removal`）**：无需原始分块，自动剥离查看器黑边并检测亚像素周期网格节距，通过共享暗角逆补偿、虚拟分块马尔可夫均衡与二维调和插值消除方格暗角与十字黑缝。

---

## 视觉效果一览

### 1. 无标记 3D PGT（65 层 × 2506 × 2496）：150% 放大无痕与噪声连续性

![无标记 3D PGT 150% 放大与噪声方差连续性对比](docs/showcase/05_label_free_150pct_noise_continuity.png)

> 在真实 65 层无标记三维定量折射率断层数据（`NC 3D PGT`）上，`blend_mode="poisson"` 整卷仅耗时 **14.68 s**（RTX 5090，峰值显存 **2.75 GB**），重叠带左/中/右高频噪声标准差保持 **18.60 / 17.56 / 16.89 u16**，1-px 噪声悬崖由 2.76 u16 降至 **0.301 u16（-89.1%）**，且细胞锐度（Laplacian）反超旧系统 **+10.4%**、反超多频段融合 **+33.7%**。

### 2. SVI Huygens 官方 Abberior 共聚焦 3×3 螺旋双通道实测

![Abberior 共聚焦 3x3 逆时针螺旋自动识别与双通道拼接](docs/showcase/06_abberior_confocal_3x3_spiral.png)

> 在官方 `Demo_Abberior_tile_stitching.obf`（3×3、SiR + DAPI 双通道）上自动识别 `spiral_ccw` 拓扑，12/12 相邻视野对全部高精度配准（SiR 平均 RBNCC = **0.524**，闭环 RMS = **0.905 px**，平坦暗背景暗角峰角比稳定在 **1.0098×**，无伪造暗角）。

### 3. 单张已拼接大图周期性暗角与十字黑缝盲消除

![单图盲去暗角块与十字接缝对比](docs/showcase/01_mosaic_seam_removal.png)

> 更多完整对比图（含多频段 vs 泊松剖面、Abberior 缝区局部放大、宽场 5 阶段基准）见 [可视化画廊](docs/showcase/README.md) 与 [实测基准报告](docs/benchmark_report.md)。

---

## 目录结构

```text
ImageStitcher/
├── inference.py                         # 顶层命令行入口（支持拼接、单图去缝与 --check 自检）
├── pyproject.toml                       # 标准 src 布局构建与测试/检查配置
├── LICENSE                              # MIT 开源许可
├── README.md                            # 项目主页说明
├── src/image_stitcher/
│   ├── __init__.py                      # 公共 Python API 导出
│   ├── cli.py                           # CLI 与文件夹级 TIFF 批处理运行器
│   ├── catalog.py                       # 算法发现注册表与线程安全生命周期管理器
│   ├── manifest.py                      # 清单、参数范围与命名数组 I/O 契约校验
│   ├── tile_stitching/                  # 2D/3D 全模态多视野物理拼接核心模块
│   │   ├── algorithm.json               # 算法元数据清单（tile_stitching@1.0.0）
│   │   ├── grid_layout.py               # 阶段 0：扫描网格拓扑坐标与最大内接有效矩形
│   │   ├── flatfield_correction.py      # 阶段 1 & 3.5：模态识别、平场暗角与重叠区碗面求解
│   │   ├── registration_3d.py           # 阶段 2：GPU/CPU 2D/3D DoG-RBNCC 亚像素配准
│   │   ├── pose_optimization.py         # 阶段 3：2D/3D 多尺度 Huber IRLS 位姿平差
│   │   ├── photometry_equalizer.py      # 阶段 4：乘性对数增益与三维 Z 平滑加性基线均衡
│   │   ├── seam_blending.py             # 阶段 5：羽化/多频段/幺正傅里叶能量守恒屏蔽泊松融合
│   │   ├── pipeline.py                  # 六阶段拼接主流程编排器
│   │   └── runtime_adapter.py           # 契约运行时适配器
│   └── mosaic_seam_removal/             # 已拼接单图盲去暗角与十字接缝模块
│       ├── algorithm.json               # 算法元数据清单（mosaic_seam_removal@1.0.0）
│       ├── grid_detector.py             # 黑边剥离与亚像素周期网格节距检测
│       ├── shading_solver.py            # 共享周期暗角、虚拟分块 MRF 与二维调和消缝
│       ├── pipeline.py                  # 单图去缝主流程编排器
│       └── runtime_adapter.py           # 契约运行时适配器
├── docs/                                # 架构、算法原理、基准评测与可视化画廊
├── tests/                               # 按模块拆分的单元测试与文档链路测试
└── tmp/                                 # 本地临时输出与 Fiji 对比目录（已 Git 忽略）
```

---

## 快速开始

### 环境检查

```bash
python inference.py --check
```

### 命令行使用

**1. 拼接文件夹内的 2D/3D TIFF 视野（推荐无标记 3D 定量相位使用 `--blend poisson`）：**

```bash
python inference.py /path/to/tiles_dir /path/to/stitched_3d.tif \
  --scan-order auto \
  --modality auto \
  --blend poisson \
  --device cuda:0
```

> 若目录或上级目录包含设备导出的 `stitch_context.json`，工具将自动读取网格行列数、标称重叠率与预裁边宽度；也可通过 `--rows`、`--cols`、`--overlap`、`--border-crop` 手动覆盖。

**2. 对单张已拼接大图执行盲去暗角与十字黑缝消除：**

```bash
python inference.py --mode remove-seams /path/to/mosaic.png /path/to/healed.png --device cuda:0
```

### Python API 调用

```python
from image_stitcher import stitch_tiles, stitch_tiff_folder, remove_mosaic_seams

# 方式 A：直接拼接内存中的 2D (Y, X) 或 3D (Z, Y, X) 视野列表
result = stitch_tiles(
    tiles,
    grid_shape=(2, 2),
    overlap=0.25,
    scan_order="auto",
    modality="auto",
    blend_mode="poisson",  # 荧光推荐 "feather" 或 "multiband"，无标记定量相位推荐 "poisson"
    device="cuda:0",
)
stitched_image = result["outputs"]["image"]
print(result["scalars"])

# 方式 B：单张已拼接大图的盲去缝
healed = remove_mosaic_seams(mosaic_img, return_shading_field=True, device="cuda:0")
clean_image = healed["outputs"]["image"]
```

---

## 核心实测摘要

| 数据集 / 场景 | 规模 | 核心模式 | 关键量化结果 | 耗时 / 峰值显存 |
| :--- | :--- | :--- | :--- | :--- |
| 真实无标记 3D PGT（`NC`） | 4×(65×1920×1920) → 65×2506×2496 | `poisson` + 重叠区偶基底碗面 | 1-px 噪声悬崖 **-89.1%**（0.301 u16），水平接缝 **-74.5%**，细胞锐度 **+33.7%** vs Multiband | **14.68 s** / 2.75 GB |
| SVI 官方 Abberior 共聚焦（SiR） | 9×(1450×1450) → 3807×3772 | `scan_order="auto"` + 重叠区比值暗角 | 自动识别 `spiral_ccw`，**12/12** 对配准，RBNCC **0.524**，闭环 **0.905 px**，暗角比 **1.0098×** | **5.75 s** / 0.32 GB |
| 宽场荧光 3×4 合成强暗角基准 | 12×(144×160)，±3.6 px 抖动 | `polynomial` + `feather` | 最大位置误差 **0.241 px**，PSNR 18.02 → **34.69 dB**，RMSE 92.39 → **13.55 ADU** | 7.20 s (CPU) |
| 4×4×32×512 3D 压力测试 | 16 视野三维体 | `multiband` (CUDA) | 24/24 对配准，最大 XY 误差 **0.218 px**，最大 Z 误差 **0.365 层** | **5.07 s** / 2.79 GB |
| 真实荧光拼接图盲去暗角 | 312×1024 单图 | `mosaic_seam_removal` | 自动检出节距 (61.0, 60.3) px，跨缝阶跃能量降低 **72.8%** | 2.22 s (CPU) |

---

## 开发测试

```bash
# 运行全部单元测试、契约校验与文档链路审计（无缓存模式）
pytest tests -p no:cacheprovider -v

# 运行 Ruff 代码风格与静态检查
ruff check --no-cache src tests inference.py
```

---

## 技术文档导航

- [文档总览](docs/README.md)
- [系统架构与模块设计](docs/architecture.md)
- [物理算法原理与 Huygens 对比分析](docs/algorithm_principles.md)
- [实测基准报告与消融实验](docs/benchmark_report.md)
- [可视化效果画廊](docs/showcase/README.md)
