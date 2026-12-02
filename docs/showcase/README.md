# 可视化对比效果画廊

本目录收录 ImageStitcher 在多类真实显微数据与基准实验上生成的 7 张高分辨率对比截图：

1. **[01_mosaic_seam_removal.png](01_mosaic_seam_removal.png)** — 单张已拼接荧光大图盲去暗角方格与十字接缝对比（自动检出周期 61.0 × 60.3 px，跨缝阶跃能量降低 **72.75%**）。
   ![单图盲去暗角与十字接缝](01_mosaic_seam_removal.png)

2. **[02_widefield_5stage_benchmark.png](02_widefield_5stage_benchmark.png)** — 宽场荧光 3×4 网格（强暗角 + ±3.6 px 机械抖动 + 曝光跳变）5 阶段物理拼接对比（PSNR 18.02 → **34.69 dB**，最大位姿误差 **0.241 px**）。
   ![宽场荧光 5 阶段基准对比](02_widefield_5stage_benchmark.png)

3. **[03_label_free_3d_pgt_overview.png](03_label_free_3d_pgt_overview.png)** — 真实无标记 3D PGT（65 层 × 2506 × 2496）全视野旧系统与新算法对比总览。
   ![无标记 3D PGT 全视野对比](03_label_free_3d_pgt_overview.png)

4. **[04_label_free_poisson_vs_multiband.png](04_label_free_poisson_vs_multiband.png)** — 无标记 3D PGT 在 Z=33（纯水背景主导）与 Z=42（焦面细胞主导）下旧系统、多频段金字塔与泊松梯度融合的接缝剖面对比。
   ![无标记 3D PGT 泊松与多频段对比](04_label_free_poisson_vs_multiband.png)

5. **[05_label_free_150pct_noise_continuity.png](05_label_free_150pct_noise_continuity.png)** — 150% 高倍放大检验：幺正傅里叶亚像素移位 + 能量守恒 C² 升余弦梯度屏蔽泊松彻底消除 1-px 切缝线与噪声方差悬崖（1-px 悬崖 **-89.1%**，细胞锐度 **+33.7%** vs 多频段）。
   ![无标记 3D PGT 150% 噪声连续性对比](05_label_free_150pct_noise_continuity.png)

6. **[06_abberior_confocal_3x3_spiral.png](06_abberior_confocal_3x3_spiral.png)** — SVI 官方 Abberior 共聚焦 3×3 逆时针螺旋双通道（SiR + DAPI）自动拓扑判别与多暗角模型实测对比。
   ![Abberior 3x3 螺旋共聚焦拼接对比](06_abberior_confocal_3x3_spiral.png)

7. **[07_abberior_confocal_seam_zoom.png](07_abberior_confocal_seam_zoom.png)** — Abberior 共聚焦 3×3 拼接接缝区高倍局部放大（验证亚像素配准无重影与平滑跨缝过渡）。
   ![Abberior 接缝高倍放大](07_abberior_confocal_seam_zoom.png)
