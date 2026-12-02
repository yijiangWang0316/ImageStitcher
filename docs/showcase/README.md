# 可视化效果画廊

这里汇总了 `ImageStitcher` 在不同显微镜数据上的 7 张高分辨率对比截图，方便快速查阅每一类场景的实际表现：

### 1. 单图盲去暗角方格与十字黑缝
自动剥掉黑边、检出 `(61.0, 60.3) px` 网格周期，跨缝亮度跳变能量下降 **72.75%**（[原图](01_mosaic_seam_removal.png)）。

![单图盲去暗角与十字接缝](01_mosaic_seam_removal.png)

### 2. 宽场荧光 3×4 五阶段物理拼接基准
在强暗角、±3.6 px 机械抖动和视野曝光跳变同时存在的情况下，重建 PSNR 从 `18.02 dB` 提升到 **`34.69 dB`**，最大位置误差仅 **`0.241 px`**（[原图](02_widefield_5stage_benchmark.png)）。

![宽场荧光 5 阶段基准对比](02_widefield_5stage_benchmark.png)

### 3. 真实无标记 3D PGT 全视野对比总览
2×2 65 层真实三维定量折射率体拼装结果，对比旧系统与新算法在全画幅背景均匀度与十字缝上的差异（[原图](03_label_free_3d_pgt_overview.png)）。

![无标记 3D PGT 全视野对比](03_label_free_3d_pgt_overview.png)

### 4. 无标记 3D PGT：泊松融合 vs 多频段融合（Z=33 与 Z=42 剖面）
重点对比纯水背景主导层（Z=33）与细胞焦面层（Z=42）的跨缝剖面曲线：泊松融合进一步压平了残余宽带斜坡（[原图](04_label_free_poisson_vs_multiband.png)）。

![无标记 3D PGT 泊松与多频段对比](04_label_free_poisson_vs_multiband.png)

### 5. 无标记 3D PGT：150% 高倍放大检验颗粒连续性
专门放大到 150% 观察纯水背景：1-px 噪声断崖下降 **89.1%**，重叠带左/中/右颗粒感一致，且细胞锐度比多频段高 **33.7%**（[原图](05_label_free_150pct_noise_continuity.png)）。

![无标记 3D PGT 150% 噪声连续性对比](05_label_free_150pct_noise_continuity.png)

### 6. SVI 官方 Abberior 3×3 螺旋共聚焦双通道实测
自动认出 `spiral_ccw` 中心外扩逆时针螺旋拓扑，12 条相邻边全部配准，SiR 与 DAPI 双通道精确套合（[原图](06_abberior_confocal_3x3_spiral.png)）。

![Abberior 3x3 螺旋共聚焦拼接对比](06_abberior_confocal_3x3_spiral.png)

### 7. Abberior 共聚焦接缝高倍局部放大
近距离检查红蓝双通道跨缝纤维与细胞核，无重影、无背景发灰（[原图](07_abberior_confocal_seam_zoom.png)）。

![Abberior 接缝高倍放大](07_abberior_confocal_seam_zoom.png)
