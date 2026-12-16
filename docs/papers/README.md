# 六个 BOLD 生成模型：论文与参数依据

本目录已按用户 **2026-12-16 对候选清单 A、B 的批准**整理入本地仓库，包含六份中文分析和八篇 PDF。材料来自已审阅的 `2026-12-16-neurobold-paper-review`；本次只做文档与文件迁移，没有生成轨迹、运行因果方法或 replay。

这里回答：模型来自什么论文、原文模拟了什么、哪些图值得看、当前仓库借用了哪层机制，以及哪些参数是本 benchmark 自行设定。它不是原论文结果的完整复现证明，也不是六模型优劣排名。

## 从哪里开始

1. 选下面对应模型的分析；每份都给出原文公式、页码和模拟图定位。
2. 看[共用 BOLD 观测说明](SHARED_BOLD_OBSERVATION.md)，区分 PLRNN 的共享 HRF、OU 的区域 FIR 和 TVB 原生 Bold。
3. 看[参数来源](PARAMETER_PROVENANCE.md)与[当前配置](../../configs/models.json)：讨论的是统一仓库的 **60 s burn-in、1200 分析帧**配方，不是历史闭环的旧参数。
4. 用[证据索引](EVIDENCE_INDEX.md)和[来源差异说明](SOURCE_NOTES.md)定位代码、核查结果与尚未确认的边界。
5. 引用使用 [BibTeX](references.bib)；PDF 身份、DOI、来源、页码偏移及许可证据见[书目](bibliography.json)。

## 六模型导航

| 分析 | 主要文献 | 当前实现必须保留的边界 |
|---|---|---|
| [PLRNN–BOLD](analyses/01_PLRNN_BOLD.md) | [Koppe2019 PDF](pdf/Koppe2019.pdf) | 人工已知 W 的前向生成，不是 fMRI 参数学习/EM 全复现 |
| [OU–FIR–BOLD](analyses/02_OU_FIR_BOLD.md) | [Benozzo2024 PDF](pdf/Benozzo2024.pdf) | 作者数据尺度＋人工 A＋重建 FIR 先验，不是被试拟合核重放 |
| [Generic2D–BOLD](analyses/03_TVB_Generic2D_BOLD.md) | [SanzLeon2013 PDF](pdf/SanzLeon2013.pdf) | TVB 平台/模型组合；慢动力学参数 d 与噪声来自本 benchmark |
| [RWW–BOLD](analyses/04_TVB_RWW_BOLD.md) | [Deco2013 PDF](pdf/Deco2013.pdf)；[WongWang2006 PDF](pdf/WongWang2006.pdf) | 单门控约化；原论文的完整血流模型不等于 TVB 原生 Bold |
| [RWW-EI–BOLD](analyses/05_TVB_RWW_EI_BOLD.md) | [Deco2014 PDF](pdf/Deco2014.pdf)；WongWang2006 理论基础 | 仅 S_e 读出；当前没有原文反馈抑制控制 FIC 调节 |
| [Wilson–Cowan–BOLD](analyses/06_TVB_Wilson_Cowan_BOLD.md) | [WilsonCowan1972 PDF](pdf/WilsonCowan1972.pdf) | 原文没有 BOLD；当前 c_ei、P 与原图的工作点不同 |

共享血流背景：[Friston2000 PDF](pdf/Friston2000.pdf)。八篇 PDF 去重保存一次，约 22.6 MB；分析中的页码以各 PDF 的第一页为 1，印刷页换算另列。

## 阅读时需要区分什么

- 原论文的 FC 匹配、决策行为或吸引子恢复，不是当前人工直接边 GT 恢复成绩。
- 相同 1200 帧并不意味着相同名义分析时长：PLRNN 为 3600 s，OU 为 1200 s，四个 TVB 模型为 600 s。
- 当前 TVB Bold 的 4 ms 内部均值、一阶核、偏置和增益，不等于逐步积分完整 Balloon 血流状态。
- 作者没有公开的拟合 FIR/R、尚未核实的原文完整 dt、历史来源中的 TR 证据，不用推测补齐。
- 配置快照对应 `d3ff5831adbaf5994019b6a268b55adc2ebbda74`。以后模型配置改变时，应重新审查参数来源，不能默认为本页结论自动适用。

## 文件与身份

- `analyses/`：六份中文分析，科学内容沿用已审阅版本。
- `pdf/`：批准的八篇 PDF，字节与审阅原件相同。
- `evidence/`：配置快照、169 个参数字段、必要的旧核查摘要，以及三个官方 notebook 的固定 URL/哈希；不收录 notebook 执行输出。
- [PROVENANCE.json](PROVENANCE.json)：原审阅包身份、代码来源哈希、迁移前后文件哈希和转换范围。
- [入库与许可记录](ADMISSION.md)：批准范围、第三方版权边界及可复核检查。

所有阅读链接均使用仓库内相对路径或公开 DOI/固定版本 URL。OCR 全文、原页预览、作者 MAT、历史 artifact、私有环境和下载过程日志未纳入本目录。

## 许可与后续发布

用户已批准 A/B 全部材料（包括 PDF）入库。**这不等于取得权利人的新再分发授权。** Koppe2019、Benozzo2024、SanzLeon2013 有已核查的 CC 许可文字；另外五篇的仓库再分发许可仍未核实，保留原样标记。第三方论文不因放入本仓库而被重新授权为仓库代码的 GPL-3.0。后续远程发布、公开发布或再次分发前，请按[许可记录](ADMISSION.md)逐篇确认。
