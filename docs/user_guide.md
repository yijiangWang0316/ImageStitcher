# ImageStitcher 使用手册

这份手册面向日常使用本工具处理显微镜数据的同学和工程师，直接告诉你：**手头的数据该配哪几个参数、命令怎么敲、跑完怎么判断好坏、遇到异常怎么排查。**

---

## 1. 按数据场景选参数（速查表）

绝大多数参数保持默认即可，日常真正需要留意的只有下面 4 个：

| 你的数据场景 | `modality` | `scan_order` | `blend_mode` | 其他建议参数 |
| :--- | :--- | :--- | :--- | :--- |
| **无标记 3D PGT / ODT（折射率体）** | `auto`（或 `quantitative_phase`） | `auto` | **`poisson`** | 若单视野边缘有断层重建卷绕伪影，加 `--border-crop 144` 或 `288` |
| **宽场荧光（2D / 3D）** | `auto`（或 `fluorescence`） | `auto` | `feather` | 暗角严重时默认 `polynomial` 已够用；若有空场参考图可在 Python 中传 `flat_field` |
| **共聚焦 / STED 荧光（黑底稀疏）** | `auto`（或 `fluorescence`） | `auto`（Abberior 常为 `spiral_ccw`） | `feather` 或 `multiband` | 无需手动关暗角，程序检测到零背景会自动用重叠区比值稳健精修 |
| **透射明场（灰度 2D / 3D）** | `auto`（或 `brightfield`） | `auto` | `overlap_cosine` | 若有空白载玻片平场图，强烈建议在 Python 接口传入 `flat_field` |
| **只剩一张拼好的旧图、满屏方格暗角** | 不适用 | 不适用 | 不适用 | 直接用 `--mode remove-seams` 盲消除 |

---

## 2. 命令行用法

在仓库根目录执行 `inference.py`（无需额外配置环境变量）：

### 2.1 检查环境与显卡状态

```bash
python inference.py --check
```

正常情况下会输出 Python / PyTorch 版本、识别到的 GPU 型号，以及 `tile_stitching` 和 `mosaic_seam_removal` 两个已注册模块。

### 2.2 拼接一个目录里的 2D / 3D TIFF 视野

```bash
# 示例 1：拼接无标记 3D PGT 目录（如果目录内有 stitch_context.json，会自动读取行列、重叠率与裁边）
python inference.py "D:\data\NC\3D PGT" "D:\out\nc_poisson.tif" \
  --scan-order auto \
  --blend poisson \
  --device cuda:0

# 示例 2：手动指定 3x3 网格、20% 重叠率的共聚焦荧光数据
python inference.py "D:\data\confocal_3x3" "D:\out\confocal_stitched.tif" \
  --rows 3 --cols 3 --overlap 0.20 \
  --scan-order auto \
  --blend feather \
  --device cuda:0
```

程序会自动按文件名里的数字自然排序（比如 `tile_2.tif` 排在 `tile_10.tif` 前面）。跑完后除了输出主 TIFF 文件，还会在同目录生成一个同名的 `.stitch_report.json`，记录本次耗时、配准指标和每个视野的最终坐标。

### 2.3 对单张已拼接大图做盲去缝

```bash
python inference.py --mode remove-seams "D:\data\old_mosaic.png" "D:\out\healed.png" --device cuda:0
```

支持 `.tif` / `.tiff` / `.png` / `.jpg`。默认自动剥掉查看器留下的纯黑外框并检测单视野周期。

---

## 3. Python 代码调用

### 3.1 基础拼接（传入数组列表）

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
    border_crop_px=0,       # 3D PGT / ODT 可按需填 144 或 288
    blend_mode="poisson",   # 荧光常用 "feather"，无标记推荐 "poisson"
    crop_to_valid=True,     # 自动裁掉载物台微倾留下的边缘小三角缺口
    device="cuda:0",
)

stitched = res["outputs"]["image"]
tifffile.imwrite("stitched.tif", stitched, imagej=(stitched.ndim == 3))
print("配准汇总指标：", res["scalars"])
```

### 3.2 多通道共聚焦怎么保证通道严格对齐？

如果同一组视野拍了红/蓝两个荧光通道，想让两通道一个像素都不错位，先用结构更清晰的主通道跑一遍完整拼接，然后把算出来的 `positions` 直接喂给第二通道并关闭重复配准：

```python
# 1. 主通道（如 SiR）做完整配准与拼接
res_ch1 = stitch_tiles(
    tiles_ch1, grid_shape=(3, 3), overlap=0.20, scan_order="auto", blend_mode="feather", device="cuda:0"
)
solved_positions = res_ch1["diagnostics"]["positions"]

# 2. 副通道（如 DAPI）直接复用主通道坐标，只做本通道自己的平场、光度均衡与融合
res_ch2 = stitch_tiles(
    tiles_ch2, positions=solved_positions, register=False, blend_mode="feather", device="cuda:0"
)
```

### 3.3 带空场/暗场参考帧的手动平场校准

如果实验时顺手拍了空白平场图（`flat_field`）或盖镜头暗场图（`dark_field`），直接传进去会比盲估更准：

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

## 4. 怎么看输出报告判断拼得好不好？

无论是命令行生成的 `.stitch_report.json`，还是 Python 返回的 `res["scalars"]` 与 `res["diagnostics"]`，重点盯住下面 5 个数就够了：

| 指标字段 | 含义 | 健康参考范围 |
| :--- | :--- | :--- |
| `registered_pairs` | 成功通过双重校验的相邻重叠边数量 | 2×2 网格满配是 `4` 对，3×3 满配是 `12` 对；除非角落纯黑无细胞，否则应尽量接近满配 |
| `mean_rbncc` | 所有有效边的平均正则化互相关 | `> 0.40` 非常稳；稀疏共聚焦 `0.30~0.55` 属正常；若 `< 0.15` 需排查扫描顺序或重叠率 |
| `loop_residual_rms_xy` | 全局闭环平面残差（像素） | 理想 `< 0.5 px`，大视野共聚焦 `< 1.2 px`；若突然飙到 `> 3 px` 说明某条边错配或存在旋转畸变 |
| `loop_residual_rms_z` | 三维轴向闭环残差（层） | 理想 `< 0.25 层` |
| `diagnostics["modality"]` | 实际识别并生效的成像模态 | 确认是不是你的真实模态（如无标记 RI 应显示 `quantitative_phase`） |

---

## 5. 常见问题与排查

1. **拼出来明显错位、像打乱了拼图一样**
   - 九成原因是扫描顺序（光栅 / 蛇形 / 螺旋）或标称重叠率 `overlap` 填错了。
   - **解决**：把 `scan_order` 设为 `"auto"`，并核对 `overlap`（注意有的仪器参数 `useRepeatRate=0.6` 代表步进占 60%，对应的实际重叠率是 `1 - 0.6 = 0.40`）。
2. **边缘有一圈细黑边或四个角缺了一小块**
   - 载物台存在微小机械斜角或纠偏平移时，外接矩形四周必然出现极窄的未覆盖三角区。
   - **解决**：加上 `--crop-to-valid`（CLI 默认开启）即可自动裁出 100% 满覆盖的最大内接矩形。
3. **无标记 3D PGT 拼接后，细胞没重影，但纯水背景上隐约有一条竖带**
   - 这是单个断层视野自带的缺锥晕轮（局部相位漂移）在像素域加权叠加产生的视觉马赫带。
   - **解决**：把 `--blend` 切换为 `poisson`；如果单视野原始四边自带断层卷绕黑圈，再配合 `--border-crop 144` 或 `288`。
4. **载物台抖动特别大，超出默认 24 像素导致配准没锁住**
   - **解决**：把 `--max-shift` 调大到 `48` 或 `64`（注意不要超过重叠带宽度的 70%）。
5. **电脑没有独立显卡或显存被其他任务占满了**
   - **解决**：把 `--device` 改成 `cpu` 即可无差别运行，算法结果与 GPU 完全一致。
