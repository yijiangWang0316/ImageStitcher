# ImageStitcher 使用手册

这份手册面向日常使用本工具处理显微镜数据的同学和工程师，直接告诉你：**手头不管是什么模态、多大尺寸的数据，命令怎么敲、Python 怎么调、跑完怎么看结果、遇到异常怎么排查。**

---

## 1. 默认自动策略（绝大多数时候不用背参数）

从目录直接推理时，下面这些开关默认全部设为 `auto`，程序会自己根据图像内容和体积挑最稳的方案：

| 你的数据场景 | 模态自动识别 | 默认融合模式 (`--blend auto`) | 运行引擎 (`--streaming auto`) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **2D 透射明场**（TIFF / PNG / JPG / BMP） | `brightfield` | `overlap_cosine` | 内存高速模式 | 彩色相机存出来的 3 通道灰度 PNG/TIFF 会自动转单通道灰度 |
| **2D 荧光**（宽场 / 共聚焦） | `fluorescence` | 中小网格 `feather`；`>=12` 块连续宽场 `poisson` | 内存高速模式 | 自动区分连续漫反射背景与稀疏零背景 |
| **3D 荧光**（小卷，如 3×3） | `fluorescence` | 共聚焦 `feather`；大宽场 `poisson` | 内存高速模式 | 自动做三维 XY+Z 配准与轴向对齐 |
| **3D 荧光 / 3D PGT 大体栈**（如 8×6 × 46 层，> 1.5 GB） | 自动识别 | `poisson`（稀疏共聚焦仍为 `feather`） | **低内存磁盘流式 3D** | 自动找最清晰在焦 Z 块配准，再逐层写 ImageJ BigTIFF |
| **无标记 3D PGT / ODT**（折射率体） | `quantitative_phase` | `poisson` | 按体积自动切换 | 保留原始 float32 RI 标尺；如需兼容旧软件可用 `--ri-uint16` |
| **只剩一张拼好的旧图、满屏暗角方格** | 不适用 | 不适用 | 单图模式 | 用 `--mode remove-seams` 盲消除 |

---

## 2. 命令行用法（直接复制改路径就能跑）

在仓库根目录用 `python inference.py` 运行（如果已 `pip install -e .`，也可直接敲 `image-stitcher` 或 `python -m image_stitcher`）。

### 2.1 检查环境与显卡状态

```bash
python inference.py --check
```

正常会打印 Python / PyTorch 版本、GPU 型号，以及已注册的两个算法模块。不传 `--device` 时默认是 `auto`：有 NVIDIA 显卡就自动用 `cuda:0`，没有显卡就自动切 `cpu`。

### 2.2 场景一：普通文件夹（没有 `stitch_context.json`）

适合 2D 明场、2D 荧光、3D 荧光或从其他显微镜导出的纯图像文件夹：

```bash
# 最简写法：只要目录里放着一组视野图（TIFF 或 PNG/JPG/BMP），直接传目录就行
# 若网格不是近似正方形，或重叠率不是默认 15%，补上 --rows / --cols / --overlap
python inference.py "D:\data\2d_brightfield_3x4" --rows 3 --cols 4 --overlap 0.20

# 指定输出文件位置（不指定时默认输出到 <输入目录>/ImageStitcher_output/）
python inference.py "D:\data\confocal_3x3" -o "D:\out\confocal_stitched.tif" \
  --rows 3 --cols 3 --overlap 0.20
```

### 2.3 场景二：仪器采集目录（带 `stitch_context.json`，含单通道或双模态）

当目录（或上级目录）里带有仪器保存的 `stitch_context.json` 时，行列数、标称重叠率、预裁边宽度和 Z 层间距都会自动读取：

```bash
# 方式 A：直接指定单个通道子目录
python inference.py "D:\data\BRAIN stitch\3D PGT" -o "D:\out\brain_pgt.tif"

# 方式 B：直接传采集根目录，并用 --channel 指定其中一个通道
python inference.py "D:\data\BRAIN stitch" --channel "488nm" -o "D:\out\brain_488nm.tif"

# 方式 C：一次把根目录下全部通道逐一拼完（结果统一保存到输出目录）
python inference.py "D:\data\BRAIN stitch" --channel all -o "D:\out\brain_all"

# 如希望 3D PGT 按 (RI - 1.0) * 65535 导出 uint16（兼容常见 ODT 查看软件），加上 --ri-uint16
# 注：--channel all --ri-uint16 只会对浮点定量相位通道生效，不会误伤荧光通道
python inference.py "D:\data\BRAIN stitch" --channel all --ri-uint16 -o "D:\out\brain_all"
```

### 2.4 场景三：几十 GB 的大 3D 拼图控制内存

默认 `--streaming auto` 且 `--ram-budget-gb 1.5`：只要展开后的 float32 体栈体积超过 `1.5 GB`，程序会自动启用**低内存磁盘流式 3D 引擎**：
1. 快速扫描若干代表视野，自动挑出最清晰的一段连续在焦 Z 块（默认 11 层，可用 `--max-reg-slices` 调整），**不会写死层号**；
2. 仅把这 11 层载入内存，完成模态识别、3D XY+Z 配准、全局位姿平差和重叠区平场/碗面精修；
3. 释放配准块，用 2 层滑动缓存逐层从磁盘读取、融合并直接写入 ImageJ 兼容 TIFF（超过 `3 GB` 自动切 `BigTIFF`）。

如果你想手动干预（例如小卷也想测流式，或大内存机器想强行全载入内存）：

```bash
# 强制走低内存磁盘流式（并把配准在焦块调成 15 层）
python inference.py "D:\data\big_3d_stack" --streaming always --max-reg-slices 15

# 强制走内存模式
python inference.py "D:\data\small_3d_stack" --streaming never
```

### 2.5 场景四：对单张已拼接大图做盲去缝

```bash
python inference.py --mode remove-seams "D:\data\old_mosaic.png" -o "D:\out\healed.png"
```

支持 `.tif` / `.tiff` / `.png` / `.jpg` / `.bmp`。省略 `-o` 时会自动在原图同目录生成 `*_healed.png`。

---

## 3. Python 代码调用

### 3.1 最常用：直接拼一个目录（小图 / 30 GB 大图通用）

```python
from image_stitcher import stitch_directory

# 不传输出路径时，自动写入 <目录>/ImageStitcher_output/，并生成预览 PNG 与 JSON 报告
res = stitch_directory("D:/data/sample_tiles", overlap=0.20)
print(res["summary_text"])
```

对于小图（内存模式），拼接好的数组直接就在 `res["outputs"]["image"]` 里；对于超大 3D 磁盘流式模式，主结果已直接落盘到 `res["summary"]["output_tif"]`（`res["outputs"]["image"]` 为 `None`，避免撑爆内存）。

### 3.2 数组级调用（数据已经在内存里）

```python
import tifffile
from image_stitcher import stitch_tiles

tiles = [tifffile.imread(f"tile_{i}.tif") for i in range(4)]

res = stitch_tiles(
    tiles,
    grid_shape=(2, 2),
    overlap=0.25,
    scan_order="auto",
    modality="auto",
    border_crop_px=0,       # 3D PGT / ODT 若四边有断层卷绕伪影可填 134 / 144 / 288
    blend_mode="auto",      # 按模态自动选型，也可显式填 "feather" / "poisson" / "overlap_cosine"
    crop_to_valid=True,     # 自动裁掉载物台微倾留下的边缘小三角缺口
    device="cuda:0",
)

stitched = res["outputs"]["image"]
tifffile.imwrite("stitched.tif", stitched, imagej=(stitched.ndim == 3))
```

### 3.3 多通道共聚焦怎么保证通道严格对齐？

如果同一组视野拍了两个荧光通道，先用结构更清晰的主通道跑一遍完整拼接，再把求出的 `positions` 直接传给副通道并设 `register=False`（`stitch_tiles` 和 `stitch_directory` 都支持 `positions` + `register=False`）：

```python
# 1. 主通道完整配准与拼接
res_ch1 = stitch_directory("D:/data/ch1_SiR", "D:/out/ch1.tif", grid_shape=(3, 3), overlap=0.20)
solved_positions = res_ch1["diagnostics"]["positions"]

# 2. 副通道直接复用主通道坐标，只做本通道的平场、光度均衡与融合
res_ch2 = stitch_directory(
    "D:/data/ch2_DAPI",
    "D:/out/ch2.tif",
    positions=solved_positions,
    register=False,
)
```

### 3.4 带空场 / 暗场参考帧的手动平场校准

如果实验时顺手拍了空白平场图（`flat_field`）或盖镜头暗场图（`dark_field`），直接传给 `stitch_tiles` 会比盲估更稳：

```python
res = stitch_tiles(
    tiles,
    grid_shape=(2, 2),
    overlap=0.20,
    flat_field=blank_ref_img,
    dark_field=dark_ref_img,
    blend_mode="overlap_cosine",
    device="cuda:0",
)
```

---

## 4. 跑完后怎么看结果好不好？

每次目录拼接结束后，除了主输出 `.tif`，默认还会生成两份顺手的小文件：
- **`*_preview.png`**：自动对比度拉伸、长边不超过 `2048 px` 的 8 位快速预览图（3D 数据取在焦中央层），双击就能先一眼确认有没有错位或拼缝，不用先去 Fiji 里苦等打开几 GB 的 BigTIFF（不需要可加 `--no-preview`）；
- **`*.stitch_report.json`**：完整的配准指标、每个视野坐标与自检记录（不需要可加 `--no-report`）。

同时终端会直接打印一段人话汇总，重点盯住 **“配准自检”** 这一行即可：

| 指标 | 含义 | 健康参考范围 |
| :--- | :--- | :--- |
| `状态 [OK / WARN]` | 自动质检总评 | `OK` 表示配准连通、相关度与闭环误差均正常；出现 `WARN` 时下方会直接给出排查提示 |
| `有效边` | 通过双重校验的相邻重叠边数量 | 2×2 满配 `4`、3×3 满配 `12`、8×6 满配 `82`；纯黑无样本的角落少几条属正常 |
| `连通分量` | 有效边把全部视野连成了几块 | 理想只有一个主分量（如 `[48]`）；允许个别纯黑角单飞（如 `[47, 1]`）；若裂成 `[16, 8, 8, ...]` 说明错位或重叠率不对 |
| `平均相关 (mean_rbncc)` | 有效重叠边的平均归一化互相关 | `> 0.40` 非常稳；稀疏共聚焦 `0.30~0.55` 属正常；若 `< 0.18` 需核对顺序或重叠率 |
| `闭环误差 XY / Z` | 全局弹簧网络闭环残差 | 平面理想 `< 0.5 px`（大视野 `< 1.2 px`），轴向理想 `< 0.25 层` |

---

## 5. 常见问题与排查

1. **拼出来明显错位、像打乱了拼图**
   - 九成原因是网格行列数（`--rows` / `--cols`）或标称重叠率 `--overlap` 填错了。
   - **解决**：保持 `--scan-order auto`，核对真实行列和重叠率（注意部分仪器参数 `useRepeatRate=0.75` 代表步进占 75%，对应重叠率是 `1 - 0.75 = 0.25`）。
2. **边缘有一圈细黑边或四个角缺了一小块**
   - 载物台存在微小机械斜角时，外接画布四周会出现窄三角空白。命令行默认已开启有效内接矩形裁切；如果反而想保留全画布，可加 `--no-crop-valid`。
3. **无标记 3D PGT 拼接后，细胞清晰，但纯水背景隐约有竖带**
   - 确认实际融合模式是 `poisson`（`--blend auto` 对定量相位已默认启用）；如果单视野原始四边自带断层重建卷绕黑圈，再加 `--border-crop 134` 或 `144`。
4. **载物台机械漂移特别大，部分相邻边没锁住**
   - 程序默认会按重叠带宽在 `24~64 px` 之间自动缩放搜索半径；若设备漂移更大，可手动调大 `--max-shift 96`（注意不要超过重叠带宽度的 70%）。
5. **电脑没有独立显卡或显存被占满**
   - 传 `--device cpu` 即可无缝切换，算法结果与 GPU 版本完全一致。
