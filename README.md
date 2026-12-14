# ImageStitcher

**面向全模态显微镜图像的 2D / 3D 零调参物理拼接与接缝消除工具包（零深度学习权重，CPU / CUDA 同源，支持 100 GB 级流式 BigTIFF）**

显微镜做大视野扫描时，单张视场覆盖有限，需要把多张带重叠的局部视野（Tile）拼成完整大图或三维体栈。实际采集里常见几类难题：载物台走位有亚像素至数十像素机械误差、镜头暗角与光源偏心斜坡、转盘共聚焦偏心杂散光棋盘格、3D 重建边界卷绕尖点、不同视野曝光/基线跳变，以及数十 GB 大体栈内存溢出。

`ImageStitcher` 是一套纯物理数值驱动的开源拼接引擎，不依赖任何神经网络权重，包含两套独立工具：

1. **`tile_stitching`（多视野 2D / 3D 原片拼接）**：输入一组 2D `(Y, X)` 或 3D `(Z, Y, X)` 视野图块（或直接传入目录），自动完成模态识别、平场/杂散光/背景碗面校正、2D Riesz 周期边界去卷绕、3D 亚像素配准、全局位姿平差、噪声感知光度均衡与低显存条带泊松/多频段无缝融合。
2. **`mosaic_seam_removal`（单图盲去缝）**：手头只剩一张已经拼好、但满屏暗角方格和十字黑缝的旧图（找不到原始分块）时，直接自动检测网格周期并抹平接缝。

---

## 全模态物理适配能力

默认保持 `--modality auto`、`--scan-order auto`、`--blend auto`、`--streaming auto`，程序会按光学物理规律自动匹配全套校正与融合策略（策略表集中定义在 [modality.py](src/image_stitcher/tile_stitching/modality.py)）：

| 显微镜模态 | 典型数据特点 | 核心物理校正机制 | 默认融合策略 |
| :--- | :--- | :--- | :--- |
| **宽场荧光**（2D / 3D） | 暗底、亮细胞、含漫反射背景与灯源斜坡 | 暗底估计 + 重叠比值偶基底暗角 + 双向时序斜光解耦 + 噪声门限乘性均衡 | 中小图 `feather`；`>=12` 块大宽场 `poisson` |
| **共聚焦 / 转盘共聚焦 / STED**（2D / 3D） | 稀疏荧光、暗背景或偏心转盘杂散光棋盘格 | 四重门控 **2D 驻定杂散光暗场扣除**（严格在重叠差分行空间求解 4/6 阶 Chebyshev 基底，杜绝周期样本零空间泄漏）+ 双向时序斜光与光漂白分离 + 噪声感知泊松 | 稀疏零背景 `feather`；大网格连续背景 `poisson` |
| **无标记定量相位 / 折射率**（3D PGT / ODT） | 围绕水基线 `n ≈ 1.333` 波动或有符号相位 | 逐层双门控 **2D Riesz 边界去卷绕**（保护外周细丝）+ 稀疏 Z 锚点可辨识加性碗面 + Z 平滑逐层基线均衡 | **`poisson`**（严格保持有符号 RI 标尺） |
| **透射明场**（2D / 3D 灰度/RGB） | 亮背景、细胞吸光变暗 | 形态学闭运算亮背景包络 + 朗伯-比尔对数域配准 + 乘性平场 | `overlap_cosine` |

> **多色荧光严格套合**：支持 `--channel all --reference-channel 405nm` 一键以结构最清晰的主通道配准并复用到全部副通道（`561nm`、`640nm` 等），也支持 `--positions-from <report.json>` 跨次运行复用坐标（前提：各通道具有相同的视野数量、对应的视野编号顺序与一致的有效横向尺寸；坐标复用仅保证共用同一几何平移网格，无法替代物镜色差或采集间漂移标定）。

---

## 核心工程特性

- **低显存高吞吐 Phase 2 流式引擎**：
  - 实数 RFFT 分块 2D DCT-II 求解器（8192² 求解段峰值显存降 **89.3%**，保留 `float64` `4sin²(θ/2)` 精度兼容 16,384 px+ 超宽画布）；
  - 双窗口 halo 水平条带化梯度泊松（6918×12000 峰值显存降 **76.4%**、稳态提速 **61%**，178.5 MP 单层仅占 **2.51 GiB** 显存）；
  - 磁盘流式 3D 引擎实测跑通 **71.41 GB / 208 层真实 3D DRG（输出 48.04 GB BigTIFF）**，全程零 WDDM OOM。
- **定量科学保真与数据安全**：
  - 所有背景碗面、2D 杂散光、光源斜坡均经可辨识性子空间 + 留出交叉验证 + 位姿扰动门控，防周期样本与致密组织误扣；
  - 独立连通岛屿隔离泊松与全链路 NaN/Inf 隔离；
  - 原片/参考帧/坐标报告全覆盖保护（覆盖 `stitch` 与 `remove-seams` 双模式，含硬链接与大小写别名检查）+ 临时文件原子写盘 + 输入数组零原地修改。

---

## 实测效果

### 1. 无标记 3D PGT（65 层 × 2506 × 2496）：150% 放大看接缝与颗粒感

![无标记 3D PGT 150% 放大与噪声连续性对比](docs/showcase/05_label_free_150pct_noise_continuity.png)

> 左图为旧系统结果，中图为多频段融合，右图为本项目 `poisson` 模式。150% 放大纯水背景：1-px 噪声断崖下降 **89.1%**，细胞清晰度较旧系统提升 **+10.4%**、较多频段提升 **+33.7%**。

### 2. SVI 官方 Abberior 3×3 螺旋共聚焦双通道实测

![Abberior 共聚焦 3x3 逆时针螺旋双通道拼接](docs/showcase/06_abberior_confocal_3x3_spiral.png)

> `--scan-order auto` 在 3 秒内自动认出中心外扩逆时针螺旋 `spiral_ccw`，12/12 边全部配准（闭环误差 `0.905 px`），且在平坦共聚焦图像上零虚假暗角（峰角比 `1.0098×`）。

### 3. 单张旧拼接图盲去暗角方格与十字缝

![单图盲去暗角块与十字接缝对比](docs/showcase/01_mosaic_seam_removal.png)

> 无需提供网格参数，自动剥黑边并检出单块周期 `(61.0, 60.3) px`，跨缝跳变能量压低 **72.8%**。

---

## 快速上手

### 1. 环境安装与自检

```bash
pip install -e ".[dev]"        # 或直接使用已配好 torch/scipy/opencv/tifffile 的虚拟环境
python inference.py --check    # 检查 Python / PyTorch / CUDA 与已注册算法
```

### 2. 常用命令行模板（改路径即可直接运行）

```bash
# 1. 预检目录结构、通道、元数据与引擎选择（只读不写盘，大体积数据强烈推荐先跑一遍）
python inference.py "D:\data\sample_dir" --dry-run

# 2. 最简零调参一键拼接（自动识别模态、顺序、融合与内存/流式引擎，输出至 <目录>/ImageStitcher_output/）
python inference.py "D:\data\sample_dir"

# 3. 无元数据纯图块文件夹（按需显式指定行列、重叠率、裁边与输出路径）
python inference.py "D:\data\tiles_3x4" -o "D:\out\stitched.tif" --rows 3 --cols 4 --overlap 0.20 --border-crop 96

# 4. 多色荧光采集根目录：以 405nm 为主通道配准，自动套合全部通道（561nm / 640nm 等）
python inference.py "D:\data\zebrafish_5x19" --channel all --reference-channel 405nm -o "D:\out\zebrafish"

# 5. 单独补拼某个副通道并复用既有报告的全局坐标（跳过重复配准，严格像素对齐）
python inference.py "D:\data\zebrafish_5x19" --channel 640nm --positions-from "D:\out\zebrafish\405nm_stitched.stitch_report.json" -o "D:\out\zebrafish\640nm_stitched.tif"

# 6. 使用实验室实测空白平场 / 暗场参考帧校准
python inference.py "D:\data\widefield" --flat-field "D:\cal\flat.tif" --dark-field "D:\cal\dark.tif" -o "D:\out\widefield.tif"

# 7. 无标记 3D PGT 兼容导出 uint16（(RI - 1.0) * 65535）
python inference.py "D:\data\BRAIN_stitch" --channel all --ri-uint16 -o "D:\out\brain_all"

# 8. 单张已拼接旧图盲去网格暗角与十字缝
python inference.py --mode remove-seams "D:\data\old_mosaic.png" -o "D:\out\clean.png"
```

### 3. Python API 调用

```python
from image_stitcher import (
    inspect_directory_plan,
    load_positions_from_report,
    remove_mosaic_seams,
    stitch_directory,
    stitch_tiles,
)

# 1. 目录级拼接（2D/3D、小图/百 GB 大体栈统一这一行，自动输出 TIFF + 预览 PNG + JSON 报告）
plan = inspect_directory_plan("D:/data/sample_tiles")
print(plan["summary_text"])
res = stitch_directory("D:/data/sample_tiles", overlap=0.20)
print(res["summary_text"])

# 2. 多通道复用坐标（或从既有 .stitch_report.json 读取）
pos = load_positions_from_report(res["summary"]["report_json"])
res_ch2 = stitch_directory("D:/data/sample_root", channel="640nm", positions=pos, register=False)

# 3. 内存数组级底层调用
result = stitch_tiles(
    tiles,
    grid_shape=(2, 2),
    overlap=0.25,
    scan_order="auto",
    modality="auto",
    blend_mode="auto",
    device="cuda:0",
)
stitched = result["outputs"]["image"]

# 4. 单图盲去缝
clean_img = remove_mosaic_seams(mosaic_img, device="cuda:0")["outputs"]["image"]
```

---

## 仓库结构

```text
ImageStitcher/
├── inference.py                         # 顶层零安装 CLI 入口（亦支持 python -m image_stitcher / image-stitcher）
├── pyproject.toml                       # 依赖、打包、pytest 与 ruff 规范配置
├── src/image_stitcher/
│   ├── __init__.py                      # 统一公共 Python API 导出
│   ├── __main__.py                      # 支持 python -m image_stitcher 直接运行
│   ├── cli.py                           # CLI 参数解析、--dry-run、多通道 --reference-channel 编排与中文汇总
│   ├── dataset_io.py                    # 目录/通道自动发现、stitch_context.json 解析、内存/流式调度、预览与报告原子落盘
│   ├── catalog.py                       # 算法清单发现、线程安全生命周期封装与高层函数
│   ├── manifest.py                      # 参数范围、数组维度/位深/NaN/Inf 契约校验
│   ├── tile_stitching/                  # 多视野 2D/3D 物理拼接核心包
│   │   ├── modality.py                  # 三类成像模态自动判别、编码置信度与融合策略表
│   │   ├── grid_layout.py               # 光栅/蛇形/螺旋标称坐标、精确几何覆盖与单调栈最大无空洞内接矩形
│   │   ├── flatfield_correction.py      # 平场/暗角初校正、重叠差分偶基底碗面、2D 驻定杂散光与双向时序斜光求解
│   │   ├── periodic_dewrap.py           # 逐层双门控 2D 周期 FFT Riesz 边界去卷绕（外周细丝保护 + 共享边界统计量）
│   │   ├── axial_correction.py          # 3D 有效 Z 几何、稀疏 Z 锚点（<=7 层）三对角平滑与轴向碗面插值
│   │   ├── registration_3d.py           # 快速粗 FFT-NCC 拓扑评分 + 全分辨率 2D/3D DoG/Immerkaer 多峰 RBNCC 配准
│   │   ├── pose_optimization.py         # 2D/3D 四级多尺度 Huber 弹簧网络位姿图平差（歧义边降权 + 空视野锚定）
│   │   ├── photometry_equalizer.py      # Haar HH 噪声门限乘性增益均衡 + Z 平滑逐层加性基线均衡
│   │   ├── seam_blending.py             # 羽化、局部金字塔多频段、独立岛屿隔离 + 实数分块 DCT 双 halo 条带噪声感知泊松
│   │   ├── pipeline.py                  # 2D 与小体积 3D 内存高速主流程
│   │   └── streaming_pipeline.py        # 超大 3D 低内存磁盘流式引擎（交错焦层探测、阶段作用域释放、有界 LRU 与原子 BigTIFF）
│   └── mosaic_seam_removal/             # 单张已拼接大图盲去暗角与十字接缝子包
│       ├── grid_detector.py             # 黑边剥离与周期网格节距检测
│       ├── shading_solver.py            # 共享暗角补偿、分块均衡与二维调和消缝
│       └── pipeline.py                  # 单图去缝主流程
├── docs/                                # 使用手册、架构说明、算法原理、实测报告与效果画廊
├── tests/                               # 106 项单元测试、对抗数值回归、流式端到端与文档断链检查
└── tmp/                                 # 本地临时区（.gitignore 忽略）
```

---

## 文档导航

- **[使用手册（从选参速查到排错）](docs/user_guide.md)** — 完整命令行参数表、多通道套合、预检与质检判读
- **[系统架构说明](docs/architecture.md)** — 模块职责、数据流 Mermaid 图、低显存与 WDDM 内存治理
- **[算法原理与 Huygens 对比](docs/algorithm_principles.md)** — 每项物理模型的数学推导、可辨识性门控与商业软件对比
- **[实测基准与性能报告](docs/benchmark_report.md)** — 真实 71 GB DRG 208 层、152 MP 斑马鱼 5×19、Abberior 共聚焦与 Phase 2 显存/速度实测
- **[可视化效果画廊](docs/showcase/README.md)** — 7 张高分辨率对比截图集中浏览

---

## 运行测试与代码检查

```bash
pytest tests -p no:cacheprovider -v
ruff check --no-cache src tests inference.py
```
