# ImageStitcher 技术文档索引

本目录收录 ImageStitcher 的完整工程架构、数学原理、实测基准报告与高分辨率视觉对比图集：

| 文档 | 内容摘要 |
| :--- | :--- |
| [architecture.md](architecture.md) | 整体包结构、六阶段拼接与单图去缝的数据流 Mermaid 流程图、契约校验体系与扩展指南 |
| [algorithm_principles.md](algorithm_principles.md) | 多模态平场/偶基底碗面、Immerkaer + Legendre 3D RBNCC、Huber 位姿图、幺正傅里叶能量守恒屏蔽泊松融合的完整数学推导，以及与 SVI Huygens 的逐阶段对比 |
| [benchmark_report.md](benchmark_report.md) | 无标记 3D PGT、SVI 官方 Abberior 3×3 共聚焦、宽场 5 阶段基准、单图盲去缝及 6 项极端压力测试的定量指标与可视化对比 |
| [showcase/README.md](showcase/README.md) | 全部 7 张实测高分辨率对比截图的索引与解读说明 |
