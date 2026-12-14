# ImageStitcher 使用手册

这份手册面向日常处理显微镜数据的科研人员与算法/软件工程师：**无论你的数据是 2D 还是 3D、荧光（宽场/共聚焦/转盘）还是无标记定量相位或透射明场、几十 MB 还是上百 GB，照着下面改路径就能直接跑，需要微调目标参数时也能一张表查清。**

---

## 1. 默认全自动策略（绝大多数场景零调参）

传入目录后，所有核心开关默认为 `auto`，程序会按图像物理统计、目录元数据和体栈规模自动决策：

| 数据场景 | 模态识别 (`--modality auto`) | 默认融合 (`--blend auto`) | 执行引擎 (`--streaming auto`) | 自动启用的关键物理校正 |
| :--- | :--- | :--- | :--- | :--- |
| **2D 透射明场**（TIFF / PNG / JPG / BMP） | `brightfield` | `overlap_cosine` | 内存高速模式 | 闭运算亮背景包络 + 对数域配准 + 乘性平场 |
| **2D / 3D 宽场荧光** | `fluorescence` | 中小网格 `feather`；`>=12` 块 `poisson` | 按体积自动切换 | 重叠比值暗角 + 双向时序斜光 + Haar 噪声底乘性均衡 |
| **2D / 3D 共聚焦 / 转盘共聚焦** | `fluorescence` | 稀疏零背景 `feather`；连续背景大网格 `poisson` | 按体积自动切换 | **四重门控 2D 驻定杂散光扣除** + 双向斜光解耦 + 噪声感知泊松 |
| **无标记 3D PGT / ODT**（折射率体） | `quantitative_phase` | `poisson` | 按体积自动切换 | **逐层双门控 2D Riesz 去卷绕** + 稀疏 Z 锚点可辨识碗面 + 逐层加性均衡 |
| **超大 3D 体栈**（展开 `> 1.5 GB`） | 自动识别 | 同上 | **低内存磁盘流式 3D** | 交错焦层自动选块 + 2 层滑动缓存 + 分块条带泊松 + 原子 BigTIFF |
| **已拼好的带网格旧图** | 不适用 | 不适用 | `--mode remove-seams` | 自动剥黑边 + 节距盲检 + 调和消缝 |

---

## 2. 常用命令行模板

在仓库根目录执行 `python inference.py`（若已执行 `pip install -e .`，也可用 `image-stitcher` 或 `python -m image_stitcher`）。

### 2.1 环境自检与大任务预检（强烈推荐）

```bash
# 检查 Python / PyTorch / CUDA 状态与已注册算法
python inference.py --check

# 预检目录、通道、元数据、展开体积与引擎。会读取输入，不执行拼接或写盘。
python inference.py "D:\data\my_3d_dataset" --dry-run
python inference.py "D:\data\multi_channel_root" --channel all --dry-run
```

### 2.2 场景一：普通图块文件夹（无 `stitch_context.json`）

支持 `.tif` / `.tiff`（2D 或 3D 多页）及 2D `.png` / `.jpg` / `.bmp`，文件名自动自然排序（`tile_2` 在 `tile_10` 之前）：

```bash
# 最简写法：自动推断近方网格与 15% 重叠，默认输出到 <输入目录>/ImageStitcher_output/
python inference.py "D:\data\tiles_folder"

# 显式指定非方网格、重叠率、预裁边与目标输出文件
python inference.py "D:\data\2d_brightfield_3x4" -o "D:\out\bf_stitched.tif" \
  --rows 3 --cols 4 --overlap 0.20 --border-crop 32
```

### 2.3 仪器采集目录与多通道坐标复用

目录或其父目录存在 `stitch_context.json` 时，会自动解析网格行列、重叠率（支持 `useRepeatRate=1.0` 零重叠）、预裁边和 Z 层间距：

```bash
# 方式 A：单通道直接运行
python inference.py "D:\data\BRAIN_stitch" --channel "3D PGT" -o "D:\out\brain_pgt.tif"

# 方式 B：批量拼接全部通道（各通道独立配准）
python inference.py "D:\data\BRAIN_stitch" --channel all -o "D:\out\brain_all"

# 方式 C（多色荧光强推）：以结构最清晰的主通道（如 405nm）配准，
# 将主通道几何坐标复用给 561nm / 640nm 等副通道
python inference.py "D:\data\zebrafish_5x19" --channel all --reference-channel 405nm -o "D:\out\zebrafish"

# 方式 D：后续单通道补拼时，从已有 .stitch_report.json 直接复用坐标
python inference.py "D:\data\zebrafish_5x19" --channel 640nm \
  --positions-from "D:\out\zebrafish\405nm_stitched.stitch_report.json" \
  -o "D:\out\zebrafish\640nm_stitched.tif"

# 方式 E：定量折射率 3D PGT 兼容导出 uint16（(RI - 1.0) * 65535，绝不误伤同目录荧光通道）
python inference.py "D:\data\BRAIN_stitch" --channel all --ri-uint16 -o "D:\out\brain_all"
```

复用坐标前，程序按自然排序核对视野数、编号顺序和裁边后横向尺寸。文件名相同可直接核对，否则会去除可识别的波长、通道和维度标签，再比较数字序列。固定行号也参与比较。例如 `405nm_row1_col0` 和 `640nm_row2_col0` 会被拒绝。若 `nameList` 声明的通道缺失或不足两片，批量复用会在写盘前停止。各通道可以有不同的位深，同一通道内的图块应同尺寸、同类型。

从 3D 复用到 2D 时只取 Y、X，反向复用时各视野初始 Z 偏移为零。共用坐标不能消除色差、像素尺寸差异或采集间漂移。旧报告若缺少 `input_files`，程序仍按当前排序复用，并在预检与结果质检中提醒确认顺序。外部坐标不得包含重复 XY。单轴坐标绝对值和横向跨度上限为 100 万像素，单平面画布上限为 $2^{31}-1$ 像素，实际可处理尺寸还取决于可用内存。

### 2.4 场景三：实验室平场 / 暗场参考帧校准

若实验现场拍摄了空白平场参考图或盖镜头暗场帧，直接传入即可（若同时开启 `--border-crop`，程序会自动按相同裁边宽度裁剪参考帧，严格对齐像素坐标）：

仅支持一张二维灰度或彩色图。程序会按 TIFF 轴标签区分彩色图和 Z 栈，拒绝把 Z 栈当作颜色通道。此模式不接受 `--channel`、`--reference-channel`、`--positions-from`、`--flat-field` 或 `--dark-field`。

```bash
python inference.py "D:\data\widefield_tiles" -o "D:\out\widefield.tif" \
  --flat-field "D:\cal\flat_ref.tif" --dark-field "D:\cal\dark_ref.tif"
```

### 2.5 场景四：几十 GB 大体栈内存与硬件控制

```bash
# 强制走磁盘流式并调整在焦配准块深度（默认 11 层）
python inference.py "D:\data\big_3d_stack" --streaming always --max-reg-slices 15

# 调低自动切换流式的内存阈值（例如 0.8 GB），或指定 CPU 运行
python inference.py "D:\data\big_3d_stack" --ram-budget-gb 0.8 --device cpu
```

### 2.6 场景五：单张已拼接旧图盲去缝

```bash
python inference.py --mode remove-seams "D:\data\old_mosaic.png" -o "D:\out\healed.png"
```

---

## 3. 命令行参数速查表

### 输入、输出与多通道控制

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `input_path` | 必填 | 图块目录 / 多通道根目录（`stitch`），或单张图像路径（`remove-seams`） |
| `-o` / `--output` | 拼接用 `<输入>/ImageStitcher_output/`，去缝用原图旁的 `*_healed` | 单通道或去缝传文件路径，`--channel all` 传目录。拒绝覆盖本次原片、校准帧及坐标报告 |
| `--channel` | `None` | 指定单个通道子目录名，或 `all` 批量拼接全部通道 |
| `--reference-channel` | `None` | 搭配 `--channel all` 使用：先配准该主通道并将坐标复用给其余通道（批前校验各现存通道视野数、序号与有效横向尺寸严格一致，拒绝残缺/空通道目录；若元数据 `nameList` 中某个通道目录未拷贝到磁盘且现存通道仍 `>= 2` 个，自动提示跳过） |
| `--positions-from` | `None` | 从报告读取坐标并跳过配准。若报告提供文件清单与尺寸，会与当前输入核对 |
| `--pattern` | `auto` | 文件名通配符（`auto` 优先 TIFF，否则 PNG/JPG/BMP） |
| `--flat-field` / `--dark-field` | `None` | 实测平场 / 暗场参考图路径（TIFF / PNG；若与原片同目录会自动排除出视野列表并纳入防覆盖保护） |
| `--output-dtype` | 同原片 | 显式指定输出位深：`uint8` / `uint16` / `float32`（统一饱和转换无回绕） |
| `--ri-uint16` | 关闭 | 对有效定量折射率浮点数据执行 `(RI - 1.0) * 65535` 线性编码 |
| `--z-step-um` | 元数据或空 | 写入 ImageJ 3D TIFF 文件头的轴向物理层间距（微米） |
| `--dry-run` | 关闭 | 两种模式均支持。检查输入布局、校准帧、坐标与输出路径并打印计划，不拼接、不去缝、不写盘。仍需读取文件头或解码图像，无法预判坏页、权限变化或运行时内存不足 |
| `--no-preview` / `--no-report` | 关闭 | 跳过 `_preview.png` 快速预览或 `.stitch_report.json` 报告输出 |

### 几何、模态与物理算法参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--rows` / `--cols` | `0`（自动） | 扫描网格行列数；无元数据时非方网格建议显式提供 |
| `--overlap` | 元数据或 `0.15` | 标称重叠率，合法区间 `[0, 0.9)`，常规推荐 `0~0.85`（支持合法 `0.0` 零重叠；注意 `useRepeatRate=0.7` 对应 `overlap=0.3`） |
| `--scan-order` | `auto` | `auto` / `raster` / `snake` / `spiral` / `spiral_ccw` / `spiral_cw` |
| `--modality` | `auto` | `auto` / `fluorescence` / `quantitative_phase` / `brightfield` |
| `--border-crop` | 元数据或 `0` | 拼接前单视野四边裁边像素数（例如 96 / 144 / 192） |
| `--vignetting` | `auto` | `auto` / `circular` / `ellipsoidal` / `polynomial` / `log_polar` / `additive_polynomial` / `none` |
| `--photometry` | `auto` | `auto` / `multiplicative` / `additive` / `additive_per_slice` / `none` |
| `--blend` | `auto` | `auto` / `feather` / `overlap_cosine` / `linear` / `multiband` / `poisson` / `overwrite` |
| `--max-shift` | 自动缩放 | 平面最大搜索纠偏半径（px）；默认按重叠宽度自动缩放 |
| `--max-shift-z` / `--no-align-z` | `6` / 开启 | 三维轴向 Z 最大搜索层数，或关闭 Z 轴配准 |
| `--no-crop-valid` | 裁切有效区 | 保留完整外接矩形画布（默认使用最大无空洞内接矩形裁切） |

### 硬件与内存控制

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--device` | `auto` | `auto`（有 CUDA 优先 `cuda:0`，否则 `cpu`）/ `cuda:0` / `cpu` |
| `--streaming` | `auto` | `auto`（超过内存预算切流式）/ `always` / `never` |
| `--ram-budget-gb` | `1.5` | `auto` 模式下触发低内存磁盘流式 3D 的展开体积阈值（GB） |
| `--max-reg-slices` | `11` | 流式 3D 自适应在焦配准块的最大层数 |
| `--shading-strength` | `1.0` | `remove-seams` 模式下的共享周期暗角逆补偿强度（`0.0` 关闭暗角补偿，`1.0` 标准补偿） |
| `--quiet` | 关闭 | 静默进度日志，仅打印最终中文汇总 |

---

## 4. Python 代码调用示例

### 4.1 目录级调用与多通道坐标复用

```python
from image_stitcher import (
    inspect_directory_plan,
    stitch_directory,
)

# 1. 先预检目录（只读）
print(inspect_directory_plan("D:/data/zebrafish_5x19", channel="405nm")["summary_text"])

# 2. 主通道完整配准与拼接
res_405 = stitch_directory("D:/data/zebrafish_5x19", "D:/out/405nm.tif", channel="405nm")
print(res_405["summary_text"])

# 3. 用报告复用坐标，同时启用对原报告的防覆盖检查
res_640 = stitch_directory(
    "D:/data/zebrafish_5x19",
    "D:/out/640nm.tif",
    channel="640nm",
    positions_source=res_405["summary"]["report_json"],
)
```

只需要坐标数组时可用 `load_positions_from_report(path)`。仅传 `positions=array, register=False` 时，程序无从核对原报告的文件清单或保护该报告路径。

### 4.2 内存数组级调用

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
    border_crop_px=0,
    blend_mode="auto",
    crop_to_valid=True,
    flat_field=None,        # 可传 2D 实测平场数组
    dark_field=None,        # 可传 2D/标量实测暗场数组
    device="cuda:0",
)
stitched = res["outputs"]["image"]
```

---

## 5. 如何判断拼接质量？

每次目录拼接完成后，除了主结果 `.tif`，默认会生成：
- **`*_preview.png`**：自动对比度拉伸、长边 `<= 2048 px` 的 8 位快速预览图，无需打开几十 GB 的 BigTIFF 即可秒看拼缝与对齐效果；
- **`*.stitch_report.json`**：完整坐标 `diagnostics.positions`、模态统计、杂散光/碗面/Riesz 门控记录与质检摘要。

重点查看终端输出的 **“配准自检”** 行：

| 指标 | 含义 | 健康参考范围 |
| :--- | :--- | :--- |
| `状态 [OK / WARN]` | 综合质检状态 | `OK` 表示连通、相关与闭环正常；`WARN` 时下方附排查建议 |
| `有效边` | 通过双重门控的重叠边数 | 2×2 满配 `4`、5×5 满配 `40`、8×6 满配 `82`；纯黑水体角少几条属正常 |
| `连通分量` | 有效边组成的连通块大小 | 理想为单主分量（如 `[25]`、`[48]`）；稀疏鱼体允许空白水体角孤立 |
| `平均相关 (mean_rbncc)` | 有效边平均归一化互相关 | `> 0.40` 稳健；稀疏共聚焦 `0.30~0.55` 正常；`< 0.18` 需核对网格与重叠率 |
| `闭环误差 XY / Z` | 全局弹簧网闭环残差 | 平面理想 `< 1.0 px`（超大 95 块稀疏网格 `< 3.5 px`），轴向理想 `< 0.25 层` |

---

## 6. 常见问题排查

1. **拼出来顺序错乱或大面积错位**：
   - 核对 `--rows` / `--cols` 与 `--overlap`（注意仪器 `useRepeatRate=0.7` 对应 `overlap=0.3`）；保持 `--scan-order auto`。
2. **多色荧光通道之间差几像素**：
   - 使用 `--channel all --reference-channel <最清晰主通道>`，或用 `--positions-from <主通道报告.json>` 统一坐标系。
3. **无标记 3D PGT 拼后仍有轻微网格暗纹**：
   - 确认 `--blend` 为 `auto` 或 `poisson`；确认原始瓦片是否保留足够未裁边外沿供 2D Riesz 去卷绕检测，或适度设置 `--border-crop`（如 `96` / `144`）。
4. **载物台机械漂移极大导致部分边未锁住**：
   - 适当增大 `--max-shift`（如 `96` 或 `128`，不超过重叠带宽度 70%）。
5. **超大单 IFD 压缩 TIFF 读取慢或内存吃紧**：
   - 优先使用支持逐页随机读取的多 IFD TIFF。单 IFD 压缩栈的整卷常驻缓存上限为 `2 GiB`。超出预算的卷可能每层都要重新解码。临时解码、配准焦块、画布和显存另计。
6. **无独立显卡或 GPU 被其他软件占用**：
   - 传 `--device cpu` 即可无缝切换；CPU 与 CUDA 在归一化/定量折射率标尺下最大绝对差保持在浮点容限内（典型 `<= 1e-5`，12-bit 原始计数下 `< 0.01 counts`）。
