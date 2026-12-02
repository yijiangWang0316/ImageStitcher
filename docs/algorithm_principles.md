# 物理算法原理与 SVI Huygens 对比分析

ImageStitcher 以显微成像物理逆问题为核心出发点，参考了商业标杆 **SVI Huygens Professional Stitcher** 的经典多阶段架构，同时针对**暗背景稀疏共聚焦/STED** 与**无标记 3D 定量相位/折射率（3D PGT / ODT）** 在传统软件中常见的核心痛点提出了第一性数学改进。

---

## 1. 多模态物理成像模型与自动判别

不同显微模态的光学退化机理本质不同，强行混用乘性模型或加性模型会导致定量失真或背景伪影：

| 成像模态 | 物理观测模型 | 判别特征 | 自动启用的校正与均衡策略 |
| :--- | :--- | :--- | :--- |
| 宽场荧光（`fluorescence`） | $I_k(\mathbf{x}) = D + g_k^{-1} S(\mathbf{x}) F(\mathbf{x} + \mathbf{t}_k)$ | 正值非对称右偏、存在连续漫反射背景（$p_{10}/p_{95} \ge 0.06$） | 径向暗底分离 + 灰度开运算暗角 + 乘性对数增益 |
| 暗背景共聚焦/STED（`fluorescence`） | 同上，但无漫反射背景（$p_{10}/p_{95} < 0.06$） | 绝大多数像素为近零散粒噪声，仅稀疏细胞发光 | 阶段 1 贝叶斯收缩先验 + **阶段 3.5 重叠区比值暗角精修** + 乘性对数增益 |
| 透射明场（`brightfield`） | $I_k(\mathbf{x}) = g_k^{-1} S(\mathbf{x}) \exp(-\text{OD}(\mathbf{x} + \mathbf{t}_k))$ | 高亮背景叠加暗吸收细胞（强负偏态） | 灰度闭运算提取亮穹顶 + 乘性对数增益 + 背景中位数边角填充 |
| 无标记定量相位/折射率（`quantitative_phase`） | $n_k(z, \mathbf{x}) = n_{\text{true}}(z, \mathbf{x} + \mathbf{t}_k) + B(\mathbf{x}) + b_k(z)$ | 含负值相位或围绕介质基准（如水 1.333）窄幅双极性波动 | 阶段 1 偶基底碗面初估 + **阶段 3.5 重叠区差分偶基底碗面** + Z 平滑逐层加性基线 + 背景中位数填充 |

---

## 2. 样本无关的重叠区平场与加性碗面求解（阶段 3.5）

传统单视野回顾平场估计（如多视野中位数或形态学开运算）在两类真实数据上必然失准：
1. **暗背景稀疏共聚焦**：单个细胞团宽度超过开运算结构元时会被误判为“背景照明亮斑”，在无暗角的平坦共聚焦图上伪造出 `2.8×` 虚假暗角。
2. **局部致密组织的无标记 3D PGT**：若 2×2 视野中组织集中在左下方、其余为纯水，逐像素跨视野中位数会被生物高折射率拉偏，导致光学缺锥碗面低估 3 倍。

ImageStitcher 在阶段 3 求解出亚像素位姿 $\mathbf{t}_k$ 后，引入**阶段 3.5 重叠区差分/比值精修**。对于任意配准重叠点 $\mathbf{p}$，同一物理样本结构在相邻视野 $(i, j)$ 的观测中严格相消：

- **暗背景稀疏荧光（对数比值方程）**：
$$
\log I_i(\mathbf{p}) - \log I_j(\mathbf{p}) = d_{ij} + \bigl[\Phi_{\text{even}}(u_i, v_i) - \Phi_{\text{even}}(u_j, v_j)\bigr] \mathbf{c}
$$
- **无标记定量相位/折射率（线性差分方程）**：
$$
I_i(\mathbf{p}) - I_j(\mathbf{p}) = d_{ij} + \bigl[\Phi_{\text{even}}(u_i, v_i) - \Phi_{\text{even}}(u_j, v_j)\bigr] \mathbf{c}
$$

其中偶对称多项式基底 $\Phi_{\text{even}}(u, v) = [r^2,\; u^2 - v^2,\; 2uv,\; r^4]$ 严格不含奇一次项 $(u, v)$：因为任意视野间常数偏置 $d_{ij}$ 与线性倾斜项 $(u_i - u_j = \Delta y_{ij} / R)$ 在重叠区完全共线（规范简并），剔除奇一次项后方程严格良态；再通过**逐对加权 Schur 中心化**解析消去每对曝光/基线差 $d_{ij}$，配合 SVD 条件数保护与 Huber IRLS 求解，彻底摆脱细胞占据率与组织偏置干扰。

---

## 3. 尺度不变 2D/3D 配准与解耦亚像素 RBNCC（阶段 2）

### 3.1 2D Immerkaer 拉普拉斯高频噪声估计
传统一阶差分 MAD 容易把致密细胞边缘斜率误判为高频噪声，导致 RBNCC 正则项 $\varepsilon$ 虚高。本算法改用 3×3 Immerkaer 拉普拉斯核：
$$
L = \begin{bmatrix} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{bmatrix}, \quad \hat{\sigma}_{\text{noise}} = \frac{1.4826}{6}\,\mathrm{MAD}(L * I)
$$
该算子对任意平面斜率响应恒为 0，仅保留真实高频读出/散粒噪声标准差。

### 3.2 优化/门控解耦的解析正交 Legendre RBNCC
在固定重叠孔径内，利用张量积对称网格上的解析正交基 $\{1, u_y, u_x, u_y u_x, P_2(u_y), P_2(u_x)\}$ 对局部残余照明/相位碗面做零开销精确二次去趋势。设去趋势后模板与搜索块方差分别为 $V_a, V_b(\mathbf{s})$，噪声正则化相关定义为：
$$
\mathrm{RBNCC}(\mathbf{s}; \varepsilon) = \frac{\langle Z_a, Z_b(\mathbf{s}) \rangle}{\sqrt{V_a V_b(\mathbf{s}) + \varepsilon (V_a + V_b(\mathbf{s}) + \varepsilon)}}
$$
若在位移搜索时直接使用大噪声门控 $\varepsilon_{\text{gate}}$，由于分母中 $\varepsilon V_b(\mathbf{s})$ 随搜索窗移向高亮边缘而单调变化，会诱发 ~1 px 的“方差牵引偏移”。因此本算法将**位移寻优**与**置信度门控**严格解耦：
- 亚像素寻优阶段使用极小稳定项 $\varepsilon_{\text{opt}}$，通过两级（`1.0 px → 0.25 px`）二维二次 Hessian 顶点与 1D 轴向抛物线插值精准锁定物理位移；
- 最终输出置信度时使用全额噪声底 $\varepsilon_{\text{gate}}$，联合峰旁瓣比（PSR）共同滤除纯黑背景与失配伪峰。

---

## 4. 2D/3D 多尺度 Huber IRLS 位姿图平差（阶段 3）

对横向 $(Y, X)$ 与轴向 $Z$ 分别构建带载物台先验弱弹簧的图拉普拉斯目标函数：
$$
\min_{\mathbf{t}} \sum_{(i,j)\in\mathcal{E}} \Bigl[ w_{ij}^{(m)} \rho_{\delta}\bigl((\mathbf{t}_j - \mathbf{t}_i) - \hat{\mathbf{d}}_{ij}\bigr) + w_{\text{stage}} \bigl\|(\mathbf{t}_j - \mathbf{t}_i) - \mathbf{d}_{ij}^{\text{nom}}\bigr\|_2^2 \Bigr]
$$
其中有效边权重 $w_{ij}^{(m)} = \mathrm{RBNCC}_{ij}^2$，Huber 截断阈值按四级从粗到细退火（$3.0\delta \to 1.8\delta \to \delta \to \delta$）。当网格中存在纯黑无信号视野时，其观测边权为 0，由 $w_{\text{stage}}$ 弱弹簧稳固锚定在标称网格位置，既不拖累邻近有细胞视野，也不会飞出画布。

---

## 5. 幺正傅里叶 + 能量守恒 C² 梯度屏蔽泊松融合（阶段 5）

在无标记 3D PGT / 定量相位成像中，即便完成了全局碗面与逐层基线均衡，单视野断层重建固有的**缺锥晕轮（missing-cone halo）**仍会在相邻视野间沿接缝方向呈现局部空间变化。任何在像素强度域直接做线性加权的融合都会引入额外伪梯度：
$$
\nabla\bigl(w I_i + (1 - w) I_j\bigr) = w \nabla I_i + (1 - w)\nabla I_j + \underbrace{(I_i - I_j)\nabla w}_{\text{马赫带接缝伪影}}
$$
与此同时，传统硬切 Voronoi 泊松融合在 150% 高倍放大检查时暴露出两个隐蔽物理瑕疵：
1. 双线性亚像素移位相当于低通滤波器，会使具有分数偏移的视野高频噪声衰减约 23%，形成左右颗粒粗细不一致的视觉边界；
2. 1-px Voronoi 梯度硬切线在拼接缝处产生非零旋度奇异与 1-px 噪声悬崖。

ImageStitcher 的 `blend_mode="poisson"` 从第一性原理一次根治全部三项成因：
1. **全通幺正二维傅里叶亚像素移位**：在频域乘以纯相位因子 $H(\omega_y, \omega_x) = \exp\bigl(-i2\pi(\omega_y \Delta y + \omega_x \Delta x)\bigr)$，幅频响应 $|H(\boldsymbol{\omega})| \equiv 1$，零模糊、零噪声方差衰减。
2. **重叠带匹配的 C² 升余弦梯度混合 + 局部二阶矩能量守恒**：将各视野前向差分梯度分解为局部低频斜率 $\mathbf{g}_k^{\text{low}}$ 与零均值高频纹理/噪声 $\mathbf{g}_k^{\text{hf}}$，使用平滑升余弦权重混合后，对高频分量乘以精确二阶矩守恒增益：
$$
\gamma(\mathbf{x}) = \sqrt{\frac{\mathbb{E}_{\text{loc}}\bigl[\sum_k \tilde{w}_k \|\mathbf{g}_k^{\text{hf}}\|^2\bigr]}{\mathbb{E}_{\text{loc}}\bigl[\|\sum_k \tilde{w}_k \mathbf{g}_k^{\text{hf}}\|^2\bigr]}}
$$
   - 在**不相关背景散粒噪声区**，线性加权会使方差按 $\sum_k \tilde{w}_k^2 \le 1$ 塌缩（中点处降至 $0.5\times$），$\gamma$ 恰好将其精确补偿至 $\sqrt{2}\times$，使左/中/右颗粒纹理完全连续无崖；
   - 在**高度相关的生物细胞结构区**，各视野梯度一致，$\sum_k \tilde{w}_k \mathbf{g}_k^{\text{hf}} \approx \mathbf{g}_1^{\text{hf}}$，分子分母自然相等，$\gamma \equiv 1.0$，绝不产生任何虚假过锐化。
3. **2D DCT-II 齐次 Neumann 屏蔽泊松闭式求解**：
$$
(-\Delta + \lambda)\, U = -\nabla \cdot \mathbf{g}_{\text{out}} + \lambda\, U_{\text{base}}
$$
   借助 GPU 原生 Makhoul Type-II DCT 闭式求解，单次全画幅积分仅需毫秒级，既在梯度域彻底消灭马赫带，又通过 $\lambda = (2\pi / L_{\text{screen}})^2$ 将宏观定量折射率绝对标尺锚定在归一化卷积多频段基线 $U_{\text{base}}$ 上。

---

## 6. 与商业 SVI Huygens Stitcher 的逐阶段对比

| 核心阶段 | SVI Huygens Professional Stitcher | ImageStitcher |
| :--- | :--- | :--- |
| 扫描拓扑与模态 | 光栅/蛇形/螺旋手动或元数据读取；主要面向荧光 | **4 向拓扑自动互相关判别**；自动覆盖荧光 + 无标记 3D 定量相位 + 透射明场 |
| 平场与暗角校正 | 手动平场 + 圆形/椭圆/多项式/对数极坐标自动估计 | 全部兼容上述 4 种乘性模型，并新增**暗背景重叠比值暗角**与**无标记重叠差分偶基底碗面** |
| 2D/3D 亚像素配准 | Phase Correlation + RBNCC + 3D 对齐 | GPU/CPU 尺度不变 2D/3D DoG/梯度 FFT-NCC + **Immerkaer 噪声 + 解耦 Legendre RBNCC** |
| 全局位姿优化 | 多尺度 Huber 惩罚与截断弹簧网络 | 2D/3D 各向异性四级多尺度 Huber IRLS 位姿图平差 |
| 光度/基线均衡 | 乘性曝光增益均衡 | 荧光/明场乘性对数增益 + **无标记 3D Z 平滑逐层加性基线均衡** |
| 接缝融合 | 升余弦羽化 / 线性 / 覆盖 | 羽化 + 自适应重叠淡入淡出 + **归一化卷积多频段金字塔** + **幺正傅里叶能量守恒 C² 屏蔽泊松** |
| 单图后处理盲去缝 | 不支持（需原始分块） | 内置 `mosaic_seam_removal` 盲网格检测与二维调和消缝 |

### 诚实的能力边界
- **刚体平移假设**：当前位姿图求解三维平移 `(dz, dy, dx)`；若显微镜相机存在显著旋转（> 0.5°）或强广角桶形光学畸变，建议先做静态相机标定后再拼接（0.35° 小旋转下多频段/泊松仍可平滑抑制重影）。
- **无标称重叠率**：`overlap=0.0` 时自动退化为无配准拼图模式，无法凭空恢复载物台机械定位误差。
- **通道级独立调用**：多通道共聚焦数据推荐先在结构最丰富的主通道求解位姿（或逐通道运行），如需共享通道位姿，可直接将主通道 `diagnostics["positions"]` 传入其余通道（`register=False`）实现像素级多通道配准一致。
