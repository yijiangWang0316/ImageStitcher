# 系统架构与代码组织

`ImageStitcher` 采用标准 Python `src` 布局，核心设计原则只有三条：
1. **职责单一、文件名见名知意**：每个文件只管拼接流水线里的一个环节，不把几千行代码堆成一团；
2. **模态策略集中管理**：荧光、无标记定量相位、透射明场的差异全部收口到 `modality.py` 一张表里，不在各模块里到处藏隐晦判断；
3. **零外部模型权重，CPU / CUDA 同一套代码**：所有计算基于 PyTorch、SciPy、OpenCV 数值算子，3D 融合按 Z 轴分块流式执行，压低显存与内存占用。

---

## 1. 模块清单与职责

### 顶层接口与契约层（`src/image_stitcher/`）

| 文件 | 负责什么 |
| :--- | :--- |
| `inference.py`、`__main__.py` & `cli.py` | 命令行入口（支持 `python inference.py` / `python -m image_stitcher` / `image-stitcher`）、多通道批处理与人话版终端自检汇总 |
| `dataset_io.py` | 目录级图块自动发现与自然排序、`stitch_context.json` 解析、按体积自动调度内存高速 / 磁盘流式引擎、快速预览 PNG 与 JSON 报告导出 |
| `catalog.py` | 扫描发现包内算法清单，提供线程安全的 `Algorithm` 生命周期封装（`init / run / release`）及高层函数 `stitch_tiles` / `remove_mosaic_seams` |
| `manifest.py` | 运行前后的硬校验：参数类型与范围检查、数组维度/位深/字节序校验、NaN/Inf 拦截以及异常信息路径脱敏 |

### 多视野 2D/3D 拼接核心（`src/image_stitcher/tile_stitching/`）

| 阶段 | 文件 | 负责什么 |
| :---: | :--- | :--- |
| **策略中心** | `modality.py` | 定义 `fluorescence` / `quantitative_phase` / `brightfield` 三类模态、自动判别规则、`resolve_blend_mode` 自动融合解析与 `ModalityPolicy` 策略表 |
| **阶段 0** | `grid_layout.py` | 计算光栅、蛇形、逆/顺时针中心螺旋的标称坐标，处理图块解包、输出位深回写与最大无黑边内接矩形裁切 |
| **阶段 1 & 3.5** | `flatfield_correction.py` | 阶段 1 平场/暗角/加性碗面初校正，以及阶段 3.5 重叠区比值暗角（含连续宽场经验贝叶斯线性灯源斜坡）与加性碗面（大网格中心反演非参数中值碗面）样本无关精修 |
| **阶段 2** | `registration_3d.py` | 快速粗 FFT-NCC 拓扑评分（供 `scan_order="auto"`），以及全分辨率 2D/3D DoG-FFT-NCC + Immerkaer 噪声 + Legendre 亚像素 RBNCC 精配准 |
| **阶段 3** | `pose_optimization.py` | 2D / 3D 各向异性四级多尺度 Huber IRLS 弹簧网络全局平差（空视野由载物台弱弹簧拉住不漂移） |
| **阶段 4** | `photometry_equalizer.py` | 荧光/明场乘性对数增益图拉普拉斯求解；无标记 3D 数据 Z 轴平滑逐层加性基线均衡（支持内部就地更新省内存） |
| **阶段 5** | `seam_blending.py` | 升余弦羽化、自适应重叠淡入淡出、归一化卷积多频段金字塔，以及单遍合流 Z-chunk（超大图自动切 `O(1)` 显存余弦底图）能量守恒 C² 屏蔽泊松融合 |
| **内存总编排** | `pipeline.py` | 2D 与小体积 3D 的内存高速主流程，串联阶段 0 到阶段 5 并返回统一的 `outputs / scalars / diagnostics` |
| **流式大卷引擎** | `streaming_pipeline.py` | 超大 3D 体栈（展开 > 1.5 GB）低内存磁盘 Z 流式引擎：自适应在焦 Z 块检测、复用阶段 0~3.5 核心算子标定、2 层滑动缓存逐层融合直写 ImageJ TIFF / BigTIFF |

### 单图盲去缝模块（`src/image_stitcher/mosaic_seam_removal/`）

| 文件 | 负责什么 |
| :--- | :--- |
| `grid_detector.py` | 剥离查看器黑边，在对数域一维差分梳状谱上搜索亚像素网格周期、首缝偏移与接缝羽化宽度 |
| `shading_solver.py` | 周期盒式宏观参考提取、标准单元暗角映射、接缝两侧斜率补偿 MRF 分块均衡、切向阶跃抵消与二维调和插值 |
| `pipeline.py` | 串联单图去缝流程，支持灰度及 RGB 图像 |

---

## 2. 多视野拼接全流程

```mermaid
flowchart TD
    IN["输入: 2D/3D 视野集合 (N, Y, X) 或 (N, Z, Y, X)"] --> S0["阶段 0: 预裁边 + 模态自动识别 (modality.py) + 扫描拓扑判别 (grid_layout.py)"]
    S0 --> S1["阶段 1: 乘性暗角或加性碗面初校正 (flatfield_correction.py)"]
    S1 --> S2["阶段 2: 2D/3D 尺度不变 DoG/梯度 FFT-NCC + 亚像素 RBNCC 配准 (registration_3d.py)"]
    S2 --> S3["阶段 3: 2D/3D 多尺度 Huber 弹簧网络全局位姿平差 (pose_optimization.py)"]
    S3 --> CHECK{"稀疏暗背景共聚焦 或 无标记定量相位?"}
    CHECK -- "是 (有效配准边 >= 2)" --> S35["阶段 3.5: 利用重叠区几何精修样本无关暗角 / 偶基底碗面 (flatfield_correction.py)"]
    CHECK -- "否 (宽场 / 明场 / 手动平场)" --> S4
    S35 --> S4["阶段 4: 乘性对数增益 或 Z 平滑逐层加性基线均衡 (photometry_equalizer.py)"]
    S4 --> S5["阶段 5: 羽化 / 多频段金字塔 / 单遍 Z-chunk 能量守恒屏蔽泊松融合 (seam_blending.py)"]
    S5 --> POST["按模态回加暗底或中位数补边 + 可选无黑边裁切 + 原位深输出"]
    POST --> OUT["输出: outputs.image + scalars + diagnostics"]
```

---

## 3. 单图盲去缝流程

```mermaid
flowchart TD
    M_IN["输入: 已合并但残留网格暗角与十字黑缝的单张大图"] --> M1["步骤 1: 自动去黑边 + 对数域差分梳状谱检出亚像素周期节距 (grid_detector.py)"]
    M1 --> M2["步骤 2: 提取宏观无纹波参考场 + 逆补偿共享周期暗角曲面 (shading_solver.py)"]
    M2 --> M3["步骤 3: 接缝两侧线性外推扣生物斜率 + 虚拟分块 MRF 增益均衡 (shading_solver.py)"]
    M3 --> M4["步骤 4: 切向升余弦消 1-px 阶跃 + 高低频分离二维调和抹平十字黑缝 (shading_solver.py)"]
    M4 --> M_OUT["输出: 修复后图像 + 可选暗角场 + 跨缝能量降幅"]
```

---

## 4. 速度与资源控制设计

- **自动拓扑判别轻量化**：`scan_order="auto"` 只需要判断扫描顺序，不需要跑完整亚像素精化。`score_scan_topology` 会先按需抽层（3D 最多抽 5 层）并等比例缩放到 `<= 512 px`，只跑粗 FFT-NCC 峰值打分，把 3×3 大图的拓扑搜索从 80 多秒压到 3 秒级，同时完全不影响后续正式的全分辨率精配准。
- **泊松融合单遍 Z-chunk 合流**：`_assemble_poisson_zyx` 不再先把整卷多频段结果落回 CPU 内存，而是在同一个 Z-chunk 循环内，把每个视野切片只上传 GPU 一次，同时算出该批切片的多频段基线和梯度场，并复用预先算好的 2D DCT-II 相位表与特征值分母。这样既省掉了整卷中间体内存（实测降耗约 50%），又把 65 层大卷峰值显存稳稳压在 ~2.1–2.8 GB。
- **主内存防冗余拷贝**：阶段 3.5 重算平场前主动释放旧副本；阶段 4 在内部副本上执行就地光度均衡（`inplace=True`），在不改动调用方原数组的前提下省去整套三维体的二次拷贝。
