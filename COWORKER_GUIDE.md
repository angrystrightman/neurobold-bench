# 给协作者及协作者 Codex 的操作说明

先完整阅读README、configs/models.json和本文件，再决定执行哪个profile。这里是显式说明文件，不依赖助手自动识别特殊文件名。

## 不可省略的顺序

1. 检查Git工作树、可用空间和目标目录，保护用户已有修改。
2. `./bench setup`后`./bench doctor`；版本不符不得fallback或静默升级。
3. `./bench plan --profile smoke`，核对模型、frames、burn-in和名义时长。获得计算预算后再run。
4. 新目录运行；不要复用已存在目录来覆盖结果。
5. `./bench verify RUN`。若失败，先定位文件/协议，不能为通过验证而改GT或放宽容差。
6. `./bench report RUN --out NEW_REPORT`。阅读报告并检查PNG/SVG；脚本成功不等于图片已人工验收。
7. 交付REPORT.md、EVIDENCE.json、CSV、图、来源身份和实际完成数；未运行grid必须明确写NOT RUN。

## 配方边界

- 不因AP低而修改动力学、coupling、HRF、lag或反转score。
- 五方法协议固定。PC只做skeleton，不能加入有向排行榜。CCM与PCMCI+不在本仓库任务集中。
- 观测四档共用父BOLD和标准正态noise base。不要重新抽噪声以改善SNR或分数。
- 60s burn-in并不保证任何图都稳态；质量统计是描述证据。
- PLRNN/OU与TVB不同的步长不是速度优劣的直接证据。不要把三档coupling当作跨模型等强。
- 修改配置是**新实验**：创建新的run/版本并重新确认，不resume旧身份。
- `--resume --budget-hours H`是追加预算；只允许继续未开始的任务。真实失败attempt不自动重试。
- 中断留下staging时先报告其路径、日志与已完成状态，禁止删除或覆盖以便“顺利续跑”。

## 写报告

必须包含参数表（N、内部dt、输出间隔、burn-in、frames、名义时长）、完整计划与实际终态、生成和方法耗时口径、分拓扑分coupling噪声结果、配对差、PC独立解释、失败与研究边界。

数据来自保存分数，不运行新方法来补缺项。AP不是准确率；oracle F1不是held-out F1。单seed smoke不支持鲁棒性结论。不同模型之间不发布无条件总排名。

## 文件与权限

默认light存储。full可能需要数GB，先估算再申请计算/磁盘预算。低于6GiB立即停止新任务，不清理缓存或原数据。不得合并、推送、删除、系统安装或改旧工程；若需要这些操作，先问运行者。

实现层次：config→generation（子环境）→observation→method worker→evaluation→saved-only reporting。新功能先写失败测试，再做最小修改；运行quick回归、锁检查、只读验证。只使用本仓库相对位置，不引用原服务器工程作为runtime入口。
