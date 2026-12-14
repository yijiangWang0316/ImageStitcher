# ImageStitcher 文档目录

按阅读目的直接选对应的文档即可：

| 文档 | 适合谁看 / 里面写了什么 |
| :--- | :--- |
| **[使用手册（user_guide.md）](user_guide.md)** | **第一次上手必看**。按荧光、共聚焦、3D PGT 无标记、明场给出选参速查表，手把手演示命令行与 Python 调用、报告怎么看、拼歪或有缝怎么排查。 |
| **[系统架构（architecture.md）](architecture.md)** | 想读代码或二次开发看这篇。说明包结构、各文件职责、`modality.py` 模态策略如何贯穿全流程，以及 Z-chunk 显存与内存控制思路。 |
| **[算法原理（algorithm_principles.md）](algorithm_principles.md)** | 关心底层物理和数学细节看这篇。按“实际问题 → 原因 → 解法与公式”的顺序讲清每一步算法，并客观对比商业软件 SVI Huygens。 |
| **[实测报告（benchmark_report.md）](benchmark_report.md)** | 关心速度、显存和量化指标看这篇。记录了 71.41 GB / 208 层 3D DRG 流式 BigTIFF、152 MP 斑马鱼多色转盘共聚焦、Phase 2 低显存基准、65 层 3D PGT、Abberior 3×3 共聚焦与 WDDM 稳定性测试的完整数据。 |
| **[效果画廊（showcase/README.md）](showcase/README.md)** | 集中查看 7 张高分辨率实测对比截图及看图要点。 |
