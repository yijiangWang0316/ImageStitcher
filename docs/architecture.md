# 系统架构与模块设计

ImageStitcher 采用标准 `src` 布局与清晰的职责分层，将“原始多视野 2D/3D 拼接”和“单张已拼接大图后处理去缝”解耦为两个独立的零权重纯物理子包，并通过统一的清单校验层与命令行入口对外暴露服务。

---

## 1. 模块职责划分

| 层级 / 文件 | 职责说明 |
| :--- | :--- |
| `inference.py` & `src/image_stitcher/cli.py` | 顶层 CLI 入口与文件夹级 TIFF 批处理运行器，自动解析 `stitch_context.json` 并写出 ImageJ 兼容 TIFF 与 `.stitch_report.json` |
| `src/image_stitcher/catalog.py` | 统一算法目录发现（扫描 `*/algorithm.json`）、线程安全生命周期状态机 `Algorithm` 与高层 Python 函数入口 |
| `src/image_stitcher/manifest.py` | AlgoHub 兼容的 `named_arrays_v1` 契约校验（参数范围、输入/输出轴与位深、NaN/Inf 拦截与错误脱敏） |
| `tile_stitching/grid_layout.py` | **阶段 0**：光栅/蛇形/逆顺螺旋标称坐标生成、视野解包、输出位深量化与最大全覆盖内接矩形裁切 |
| `tile_stitching/flatfield_correction.py` | **阶段 1 & 3.5**：成像模态自动识别、手动/自动暗角估计、稀疏暗背景重叠比值暗角与无标记偶基底重叠差分碗面求解 |
| `tile_stitching/registration_3d.py` | **阶段 2**：GPU/CPU 2D/3D DoG/梯度 FFT-NCC、2D Immerkaer 噪声估计、解析 Legendre 固定孔径亚像素 RBNCC 与扫描拓扑评分 |
| `tile_stitching/pose_optimization.py` | **阶段 3**：2D/3D 各向异性四级多尺度 Huber IRLS 弹簧网络全局位姿图平差 |
| `tile_stitching/photometry_equalizer.py` | **阶段 4**：荧光/明场乘性对数增益图拉普拉斯求解与无标记 3D Z 平滑逐层加性基线均衡 |
| `tile_stitching/seam_blending.py` | **阶段 5**：升余弦羽化、自适应重叠淡入淡出、归一化卷积多频段拉普拉斯金字塔与幺正傅里叶能量守恒 C² 屏蔽泊松融合 |
| `tile_stitching/pipeline.py` | 串联阶段 0~5 的主流程编排器，输出统一 `outputs / scalars / diagnostics` 结构 |
| `mosaic_seam_removal/grid_detector.py` | 查看器黑边剥离、对数域一维差分梳状谱基频节距检测、倍频/亚谐波消歧与接缝羽化宽度估计 |
| `mosaic_seam_removal/shading_solver.py` | 周期盒式宏观参考提取、标准单元共享暗角映射、虚拟分块 MRF 增益均衡与二维调和跨缝消痕 |

---

## 2. 六阶段多视野拼接数据流

```mermaid
flowchart TD
    IN["输入: 2D/3D 视野集合 tiles (N, Y, X) 或 (N, Z, Y, X)"] --> S0["阶段 0: 边缘预裁切 + 模态自动判别 + 四向扫描拓扑判别 (grid_layout.py)"]
    S0 --> S1["阶段 1: 多模态平场暗角 / 加性背景碗面初校正 (flatfield_correction.py)"]
    S1 --> S2["阶段 2: GPU/CPU 2D/3D 尺度不变 DoG/梯度 FFT-NCC + 亚像素 RBNCC (registration_3d.py)"]
    S2 --> S3["阶段 3: 2D/3D 多尺度 Huber IRLS 弹簧网络全局位姿平差 (pose_optimization.py)"]
    S3 --> BRANCH{"稀疏暗背景荧光 或 无标记定量相位?"}
    BRANCH -- "是 (有效配准边 >= 2)" --> S35["阶段 3.5: 样本无关重叠比值暗角 / 偶基底差分碗面精修 (flatfield_correction.py)"]
    BRANCH -- "否 (宽场/明场/手动平场)" --> S4
    S35 --> S4["阶段 4: 乘性对数增益 或 Z 平滑逐层加性基线均衡 (photometry_equalizer.py)"]
    S4 --> S5["阶段 5: 羽化 / 多频段金字塔 / 幺正傅里叶能量守恒 C2 屏蔽泊松融合 (seam_blending.py)"]
    S5 --> POST["暗底回加 + 智能边角中位数填充 + 可选最大内接矩形裁切 + 原位深量化"]
    POST --> OUT["输出: outputs.image + scalars + diagnostics"]
```

---

## 3. 单张已拼接大图盲去缝数据流

```mermaid
flowchart TD
    M_IN["输入: 含暗角方格与十字接缝的单张拼接图 (Y, X) 或 (Y, X, C)"] --> M1["步骤 1: 自动剥离查看器黑边 + 对数域差分梳状谱检测亚像素节距 (grid_detector.py)"]
    M1 --> M2["步骤 2: 周期盒式宏观参考 + 标准单元共享暗角曲面逆补偿 (shading_solver.py)"]
    M2 --> M3["步骤 3: 接缝两侧斜率补偿外推 + 虚拟分块 2D MRF 光度均衡 (shading_solver.py)"]
    M3 --> M4["步骤 4: 切向升余弦阶跃抵消 + 高低频分离二维调和十字路口插值 (shading_solver.py)"]
    M4 --> M_OUT["输出: 消缝图像 + 可选 shading_field + 跨缝能量降幅标量"]
```

---

## 4. 显存与性能工程保障

- **按 Z 轴自适应流式分块**：三维多频段融合（`multiband`）与屏蔽泊松融合（`poisson`）均先在二维空间预计算各视野覆盖掩膜与权重金字塔，随后按显存预算对 Z 层动态分块送入 GPU 计算。实测 `65 × 2506 × 2496 float32` 全卷在 RTX 5090 上峰值显存仅 **2.75 GB**（多频段仅 **2.23 GB**），杜绝大模型显存溢出。
- **双通道统一输入与零权重部署**：所有算法均基于 PyTorch / SciPy / OpenCV 纯数值算子实现，无需下载任何神经网络权重文件，同一套代码透明运行于 `cpu` 与 `cuda:0`。
- **完整可追溯诊断字典**：每次执行均在 `diagnostics` 中返回精确位姿、单边 RBNCC/PSR、闭环残差、平场系数、光度增益/逐层偏置及拓扑判别得分，CLI 模式同步落盘 `.stitch_report.json` 以便复现审计。
