# ImageStitcher

**面向多模态显微镜图像的 2D / 3D 物理拼接与接缝消除工具包（无需深度学习权重）**

显微镜拍大视野时，单张照片往往覆盖不全，需要把多张有重叠的局部视野（Tile）拼成一张完整大图。实际拍摄中经常会遇到几个头疼的问题：载物台走位有几像素的机械误差、镜头四角发暗（暗角）、每张图亮度或背景基线不一致、无标记三维数据拼完后在纯水背景上留下一道浅印。

`ImageStitcher` 就是用来解决这些问题的纯物理算法库。它不需要下载或加载任何模型权重，直接在 CPU 或 NVIDIA GPU 上就能跑，包含两套独立工具：

1. **`tile_stitching`（多视野原片拼接）**：输入一组 2D `(Y, X)` 或 3D `(Z, Y, X)` 原始视野图块，自动完成模态识别、平场/背景碗面校正、亚像素配准、全局位姿平差、亮度/基线均衡和无缝融合。
2. **`mosaic_seam_removal`（单图盲去缝）**：如果手头只剩一张已经拼好、但满屏暗角方格和十字黑缝的旧图（找不到原始分块了），可以直接用它自动检测网格周期并抹平接缝。

---

## 支持哪些显微镜数据？

只要保持默认的 `modality="auto"`，程序会根据图像像素分布自动判断模态，按各自的光学规律选对校正方式（所有模态规则集中写在 [modality.py](src/image_stitcher/tile_stitching/modality.py) 里，一目了然）：

| 显微镜模态 | 典型数据特点 | 程序自动采取的做法 | 推荐融合模式 |
| :--- | :--- | :--- | :--- |
| **宽场荧光**（2D / 3D） | 暗底、亮细胞、有一定连续漫反射背景 | 扣相机暗底 + 形态学开运算去暗角 + 对数曝光均衡 | `feather` |
| **共聚焦 / STED 荧光**（2D / 3D） | 绝大部分像素接近 0，只有稀疏荧光结构 | 配准后改用**重叠区比值**反推暗角（平坦共聚焦不乱修，真暗角也能修准） | `feather` / `multiband` |
| **无标记定量相位 / 折射率**（3D PGT / ODT） | 像素值围绕介质折射率（如水 `1.333`）上下波动，或带负值 | 保持线性量纲，用**重叠区差分**去光学碗面 + 逐层 Z 平滑基线均衡 + 中位数补边 | **`poisson`** |
| **透射明场**（2D / 3D 灰度） | 背景很亮，细胞吸光变暗 | 形态学闭运算提取亮背景照明穹顶 + 朗伯-比尔对数域配准 + 乘性平场 | `overlap_cosine` |

> **说明**：目前多视野拼接面向单通道灰度或单荧光通道数据；多通道共聚焦可先拼主通道，再把求出的 `positions` 复用给其他通道（详见[使用手册](docs/user_guide.md)）。

---

## 实测效果

### 1. 无标记 3D PGT（65 层 × 2506 × 2496）：150% 放大看拼接缝和颗粒感

![无标记 3D PGT 150% 放大与噪声连续性对比](docs/showcase/05_label_free_150pct_noise_continuity.png)

> 左图是旧系统结果，中图是常见多频段融合，右图是本项目的 `poisson` 模式。放大到 150% 观察纯水背景：旧系统有明显竖线和发虚；`poisson` 模式下背景颗粒感左右一致（1-px 噪声断崖下降 **89.1%**），同时细胞清晰度比多频段高出 **33.7%**、比旧系统高出 **10.4%**。

### 2. SVI 官方 Abberior 3×3 螺旋共聚焦双通道实测

![Abberior 共聚焦 3x3 逆时针螺旋双通道拼接](docs/showcase/06_abberior_confocal_3x3_spiral.png)

> 拍摄时显微镜是从中心逆时针向外螺旋扫描的。开启 `scan_order="auto"` 后，程序在 3 秒多内自动认出 `spiral_ccw` 顺序，12 条相邻边全部配准（闭环误差 `0.905 px`），且没有在原本平坦的共聚焦图像上伪造出虚假暗角（峰角比 `1.0098×`）。

### 3. 单张旧拼接图盲去暗角方格与十字缝

![单图盲去暗角块与十字接缝对比](docs/showcase/01_mosaic_seam_removal.png)

> 无需提供网格尺寸，程序自动剥掉黑边并检出单块周期 `(61.0, 60.3) px`，把跨缝亮度跳变能量压低了 **72.8%**。

---

## 快速上手

### 第一步：检查环境与显卡

```bash
python inference.py --check
```

### 第二步：命令行直接拼接

**拼接一个文件夹里的 2D / 3D TIFF 视野：**

```bash
# 无标记 3D PGT / 定量相位推荐使用 --blend poisson
python inference.py /path/to/tiles_dir /path/to/stitched.tif \
  --scan-order auto \
  --modality auto \
  --blend poisson \
  --device cuda:0
```

如果目录（或上级目录）里带有设备导出的 `stitch_context.json`，程序会自动读取行列数、重叠率和裁边像素；没有的话可以通过 `--rows`、`--cols`、`--overlap`、`--border-crop` 手动指定。

**修复单张已经拼好、带网格暗角的大图：**

```bash
python inference.py --mode remove-seams /path/to/mosaic.png /path/to/clean.png --device cuda:0
```

### 第三步：在 Python 脚本里调用

```python
from image_stitcher import stitch_tiles, remove_mosaic_seams

# 1. 多视野拼接（支持 2D 或 3D numpy 数组列表）
result = stitch_tiles(
    tiles,
    grid_shape=(2, 2),
    overlap=0.25,
    scan_order="auto",
    modality="auto",
    blend_mode="poisson",   # 荧光常用 "feather"，无标记 3D 定量相位推荐 "poisson"
    device="cuda:0",
)
stitched = result["outputs"]["image"]
print(result["scalars"])

# 2. 单图盲去缝
healed = remove_mosaic_seams(mosaic_img, device="cuda:0")
clean_img = healed["outputs"]["image"]
```

---

## 目录一览

```text
ImageStitcher/
├── inference.py                         # 命令行主入口
├── pyproject.toml                       # 依赖、pytest 与 ruff 配置
├── src/image_stitcher/
│   ├── catalog.py                       # 算法注册发现与线程安全运行包装
│   ├── cli.py                           # 命令行参数解析与 TIFF 文件夹批处理
│   ├── manifest.py                      # 参数范围与输入输出数组校验
│   ├── tile_stitching/                  # 多视野 2D/3D 拼接核心代码
│   │   ├── modality.py                  # 三类模态定义、自动判别与物理策略表
│   │   ├── grid_layout.py               # 光栅/蛇形/螺旋坐标生成与无黑边裁切
│   │   ├── flatfield_correction.py      # 暗角/平场校正与重叠区碗面精修
│   │   ├── registration_3d.py           # 2D/3D 配准与快速自动拓扑判别
│   │   ├── pose_optimization.py         # 2D/3D Huber 弹簧网络全局平差
│   │   ├── photometry_equalizer.py      # 乘性增益与三维逐层加性基线均衡
│   │   ├── seam_blending.py             # 羽化、多频段与能量守恒屏蔽泊松融合
│   │   └── pipeline.py                  # 主流程串联编排
│   └── mosaic_seam_removal/             # 单图盲去暗角与十字接缝代码
│       ├── grid_detector.py             # 黑边剥离与周期网格节距检测
│       ├── shading_solver.py            # 共享暗角补偿、分块均衡与调和消缝
│       └── pipeline.py                  # 单图去缝主流程
├── docs/                                # 使用手册、架构、算法原理与实测报告
├── tests/                               # 单元测试与文档链接检查
└── tmp/                                 # 本地临时输出区（已被 .gitignore 忽略）
```

---

## 文档导航

- **[使用手册（从选参到排错）](docs/user_guide.md)** — 新手推荐先看这篇，查参数、看报告、排错都在里面
- **[系统架构说明](docs/architecture.md)** — 代码是怎么拆分的、模态策略怎么流转、显存和内存怎么控制
- **[算法原理与 Huygens 对比](docs/algorithm_principles.md)** — 每个步骤为什么这么设计、数学公式以及和商业软件的异同
- **[实测基准与性能报告](docs/benchmark_report.md)** — 各数据集耗时、显存、精度指标及全部消融结果
- **[可视化效果画廊](docs/showcase/README.md)** — 7 张高分辨率对比截图集中浏览

---

## 运行测试

```bash
pytest tests -p no:cacheprovider -v
ruff check --no-cache src tests inference.py
```
