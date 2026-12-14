# 系统架构与代码组织

`ImageStitcher` 采用标准 Python `src` 布局，核心架构遵循四条工程原则：
1. **职责单一、流水线显式解耦**：每个模块只负责拼接中的一个物理环节（平场、Riesz 去卷绕、轴向锚点、配准、位姿平差、光度均衡、条带融合、流式调度），逻辑清晰易读；
2. **模态物理策略集中管理**：荧光、无标记定量相位、透射明场的所有默认差异收口在 `modality.py` 策略表，低置信度编码自动保守退化并保持原始标尺；
3. **内存与流式引擎共享数值算子**。两条路径共用有效 Z 掩膜、焦层选择、轴向锚点、逐层 Riesz、光度与融合算子。跨设备、分块与数据类型的结果按数值容差比较。
4. **零神经网络权重、低显存高吞吐**：纯 PyTorch / SciPy / OpenCV 数值算子，CPU 与 CUDA 同一套代码，通过实数分块 DCT 与双 halo 水平条带化泊松把 150–200 MP 单层显存压至 ~2.5 GiB。

---

## 1. 模块清单与职责

### 顶层接口、CLI 与契约层（`src/image_stitcher/`）

| 文件 | 负责什么 |
| :--- | :--- |
| `inference.py`、`__main__.py` & `cli.py` | 零安装命令行入口（支持 `python inference.py` / `python -m image_stitcher` / `image-stitcher`）、`--dry-run` 预检、多通道 `--reference-channel` 坐标套合、`--positions-from` 与 `--flat-field/--dark-field` 校准 |
| `dataset_io.py` | 目录/通道自动发现与自然排序、`stitch_context.json` 解析、原片覆写硬拦截、内存/流式自动调度、快速预览 PNG 与原子报告 `.stitch_report.json` 导出 |
| `catalog.py` | 扫描注册算法清单，提供线程安全的 `Algorithm` 生命周期封装（`init / run / release`）及高层函数 `stitch_tiles` / `remove_mosaic_seams` |
| `manifest.py` | 运行前后参数与数组硬校验（维度、位深、字节序、NaN/Inf 拦截与异常路径脱敏） |

### 多视野 2D/3D 拼接核心（`src/image_stitcher/tile_stitching/`）

| 阶段 | 文件 | 负责什么 |
| :---: | :--- | :--- |
| **策略中心** | `modality.py` | 定义 `fluorescence` / `quantitative_phase` / `brightfield` 模态自动判别、编码置信度与重叠竞争验证、`resolve_blend_mode` 融合解析及策略表 |
| **阶段 0** | `grid_layout.py` | 光栅/蛇形/逆顺螺旋标称坐标生成、精确几何覆盖图、单调栈最大无空洞内接矩形裁切、有限值亚像素插值与饱和位深转换 |
| **阶段 1 & 3.5** | `flatfield_correction.py` | 阶段 1 平场/暗底/加性碗面初校正；阶段 3.5 重叠比值暗角、SVD 差分多项式+残余 2D 驻定杂散光暗场、双向时序斜光解耦与可辨识加性碗面精修 |
| **边界精修** | `periodic_dewrap.py` | 无标记 3D 重建逐层双门控 2D 周期 FFT Riesz 边界去卷绕：外周细丝保护、零轴积分守恒、共享窄边界统计量复算降耗与 NaN 逐张隔离 |
| **轴向几何** | `axial_correction.py` | 统一 RAM/流式两套引擎的物理 Z 对齐、有效观测掩膜 `valid_z`、稀疏 Z 锚点（最多 7 层）三对角平滑与轴向连续碗面插值 |
| **阶段 2** | `registration_3d.py` | 轻量化粗 FFT-NCC 拓扑评分（低分/打平全分辨率复核），以及全分辨率 2D/3D DoG/Immerkaer 多峰竞争 RBNCC 亚像素配准（防周期阵列伪峰） |
| **阶段 3** | `pose_optimization.py` | 2D/3D 四级多尺度 Huber IRLS 弹簧网络位姿图平差（歧义边 5% 降权 + 空白视野弱弹簧锚定） |
| **阶段 4** | `photometry_equalizer.py` | 荧光/明场 Winsorized Haar HH 噪声门限（含极低光子泊松零率回退）乘性增益均衡；定量相位有效 Z 约束逐层加性基线均衡 |
| **阶段 5** | `seam_blending.py` | 升余弦羽化、局部包围盒金字塔多频段融合、非连通岛屿隔离（小动态岛屿自动走 CPU 控 cuFFT 计划缓存）、Real-RFFT 分块 2D DCT 与双 halo 水平条带噪声感知屏蔽泊松 |
| **内存引擎** | `pipeline.py` | 2D 与小体积 3D 内存高速主流程，编排阶段 0~5 并保证输入原数组零修改 |
| **流式引擎** | `streaming_pipeline.py` | 超大 3D（> 1.5 GB）低内存磁盘 Z 流式引擎：交错+锚点在焦块探测、独立作用域标定释放、2 层滑动缓存、单 IFD 压缩整卷共享缓存（`2 GiB`） 与原子临时文件 BigTIFF 写盘 |

### 单图盲去缝模块（`src/image_stitcher/mosaic_seam_removal/`）

| 文件 | 负责什么 |
| :--- | :--- |
| `grid_detector.py` | 剥离黑边，在对数域一维差分梳状谱上检出亚像素网格周期、首缝偏移与羽化宽度 |
| `shading_solver.py` | 宏观无纹波参考提取、共享暗角逆补偿、斜率补偿分块 MRF 均衡与二维调和消缝 |
| `pipeline.py` | 单图盲去缝主流程，支持灰度与 RGB 图像 |

---

## 2. 多视野拼接全流程

```mermaid
flowchart TD
    IN["输入: 2D/3D 图块目录或数组 + 可选 stitch_context.json / 平暗场参考"] --> S0["阶段 0: 预检原片冲突 + 模态与编码置信度识别 (modality.py) + 扫描拓扑判别 (grid_layout.py)"]
    S0 --> S1["阶段 1: 乘性暗角 / 实测或可辨识暗底 / 加性碗面初校正 (flatfield_correction.py)"]
    S1 --> S2["阶段 2: 2D/3D DoG/Immerkaer 多峰竞争 RBNCC 亚像素配准 (registration_3d.py)"]
    S2 --> S3["阶段 3: 四级多尺度 Huber 弹簧网络位姿图平差 + 歧义边降权 (pose_optimization.py)"]
    S3 --> AX["轴向几何与观测有效性对齐: source_z / valid_z (axial_correction.py)"]
    AX --> CHECK{"成像模态与几何支撑?"}
    CHECK -- "无标记定量相位" --> S35P["阶段 3.5a: 逐层双门控 2D Riesz 去卷绕 (periodic_dewrap.py) + 稀疏 Z 锚点可辨识碗面 (axial_correction.py)"]
    CHECK -- "荧光 (含共配准副通道)" --> S35F["阶段 3.5b: 2D 驻定杂散光 poly+residual + 偶基底暗角 + 双向时序斜光解耦 (flatfield_correction.py)"]
    CHECK -- "透射明场 / 手动平场" --> S4
    S35P --> S4["阶段 4: 有效 Z 约束光度/基线均衡 + Haar HH 噪声门限 (photometry_equalizer.py)"]
    S35F --> S4
    S4 --> S5["阶段 5: 羽化 / 局部多频段 / 岛屿隔离 + Real-RFFT 分块 DCT 双 halo 条带泊松 (seam_blending.py)"]
    S5 --> POST["模态统一物理非负语义 + 暗底/中位数补边 + 最大无空洞内接矩形裁切 + 原子写盘"]
    POST --> OUT["输出: 2D/3D TIFF / BigTIFF + _preview.png + .stitch_report.json"]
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

## 4. Phase 2 低显存、高吞吐与 WDDM 内存治理架构

- **Real-RFFT 分块 2D DCT-II 求解器（`-89.3%` 求解显存）**：利用 Makhoul 偶奇重排与实输入共轭对称性，以 `torch.fft.rfft/irfft` 替代全复数 FFT，沿非变换轴按块就地覆盖 `rhs`，并保留 `float64` 半角特征值 $\lambda_k = 4\sin^2(\pi k / 2N)$ 以消除 16,384 px+ 超宽画布的最低频舍入误差；CUDA 尾块补齐独立行避免创建冗余 cuFFT 计划。
- **双窗口 halo 水平条带化梯度泊松（`-76.4%` 融合显存）**：画布超过 400 万像素时自动按条带累加 10 份梯度统计量并立即释放，条带上下保留 `halo = 2 * (k_loc // 2) + 2` 严格覆盖两次局部均值与离散散度，与整图求解误差为 `0.0`，使 **178.5 MP** 单层画布峰值显存降至 **~2.51 GiB**。
- **局部包围盒多频段金字塔（`-91.6%` 显存）**：彻底消除 `(N_tiles, H, W)` 稠密浮点距离图，仅维护全局归一化分母与逐瓦片局部金字塔。
- **Riesz 共享边界统计量复用（`-85~90%` FFT API 调用）**：Gate 1 计算一次前向 Riesz 源项后仅缓存窄边界充分统计量，供 TB、LR 与联合候选复用，及时释放完整频谱与源项张量。
- **焦层补扫**。在最多 6 个代表视野交错抽样，先去除各视野的轴向基线，再检查聚合峰和显著的单视野峰。粗扫未命中时，优先补扫轴向变化大的视野。若所有探针都显示空间相关结构且轴向变化很小，则只补扫一个视野。无有效峰时回退到中央焦块并提示。孤峰只存在于未抽中的视野时仍可能漏检。
- **单 IFD 压缩栈**。标定与融合共享 `SingleIfdBudgetCache`，默认整卷常驻上限为 `2 GiB`。标定按 LRU 淘汰，有淘汰风险时配准焦块独立拷贝，避免视图继续持有整卷。逐层融合固定常驻子集，避免循环读取时每次淘汰下一卷。缓存之外还需要解码、配准和融合工作内存。
- **WDDM 与 cuFFT**。标定作用域退出后释放工作数组。小型或只出现一次的连通域在 CPU 上解算。只有反复出现且面积超过 65,536 像素的尺寸才可能转到 CUDA，晋升尺寸最多 16 种。动态岛屿与固定大画布须分别测试。
