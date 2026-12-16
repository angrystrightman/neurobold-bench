# 本地交付验收

本文件记录实际验收，不将未运行的完整网格写成完成。

交付状态：**六模型本地仓库、一次smoke、保存结果核查和同机搬迁验收完成**。这是工程交付验收，不是完整网格研究完成。

完整网格：**NOT RUN**。不合并、不推送、不改旧工程、不清理文件。没有创建特殊助手指令文件；协作者入口为README与COWORKER_GUIDE。

## 实际运行与时间

- producer commit：`29babdb07b7d5402f659c519aaa147360223e9aa`。
- run：`runs/smoke-20261216`，约23MiB，gitignored；status=`COMPLETE`。
- 六模型各N20/S2/seed20260625/中档coupling，60秒burn、1200分析帧；6父轨迹和24观测均完成。
- 五方法各一次，120次completed。PC为skeleton；未运行PCMCI+/cCCM；无replay或双跑。
- 闭环墙钟582.1391503512859秒（9.70分钟）；另外五方向fixture9.369237899780273秒；合计591.5083882510662秒（9.86分钟），低于已批准2小时。安装、代码测试和报告整理不混入科学墙钟。
- 生成函数含burn-in累计366.90秒；父worker累计375.28秒；方法wrapper累计301.86秒，方法worker累计411.71秒。方法两个worker并行，累计数不能直接相加当墙钟。逐模型精确值见报告。

结果入口：[中文报告](../reports/smoke-20261216/REPORT.md)、[报告证据](../reports/smoke-20261216/EVIDENCE.json)。报告含6张信号图、6张分层噪声图，均有PNG/SVG及可追溯CSV。

## 验收证据

|检查|结果与证据|
|---|---|
|保存文件/数组/指标|6父、24观测、120score；零错误：[最终只读核查](../verification/smoke-20261216/final-run-verification.json)|
|方向fixture|5个真实backend均通过：[fixture](../verification/smoke-20261216/direction-fixtures.json)|
|数值表/配对|120行指标、90行noisy−clean逐项反查：[图表数据核对](../verification/smoke-20261216/audit.json)|
|环境|四个独立lock，指定CPython与包版本：[doctor](../verification/smoke-20261216/doctor.json)|
|新checkout|实际setup、verify、report、read、25项quick；659artifact文件及5CSV相同：[搬迁记录](../verification/smoke-20261216/relocation.json)|
|快速测试|25项通过，含人工HDF5输入和假worker预算/续跑，不额外模拟：[测试日志](../verification/smoke-20261216/quick-final-candidate.log)|
|构建|wheel/sdist构建成功：[build](../verification/smoke-20261216/build-final.log)；compileall、四份uv lock --check通过|
|源保护|38份冻结副本、156项列明旧输入逐文件哈希不变；不是声称重哈希所有历史artifact：[保护记录](../verification/smoke-20261216/source-protection.json)|
|审阅|实现者自审与视觉检查，不声称独立审稿：[REVIEW](../verification/REVIEW.md)|

## 搬迁与分发边界

- 验收在干净checkout `eea0196282e6850cab7585e056207ed2faa76794` 运行；此后的提交只补充审计脚本、文档和验收记录，运行时核心身份不变。
- 新checkout新建四个venv；通过显式缓存链接复用公开包下载，避免重复下载约GB级依赖。没有从旧科研工程复制venv；公开包缓存不是生成所依赖的科学输入。
- 本次在同一Linux主机验收，不代表全部OS/硬件逐元素一致。跨平台第一次运行仍应doctor与smoke。
- 分发单位是**完整Git checkout**，不是单独wheel。wheel构建检查并不意味着只有wheel就含全部configs、vendor与uv环境；按README运行仓库根目录的bench。
- 原artifact的producer身份不会因交付后修复而重写。续跑锁竞态、短人工HDF5 chunk和报告计时文字修复不改变本次保存结果；详见REVIEW。
- `verification/local/relocated-checkout-20261216`是保留的验收checkout，未做清理；无第二次科学run。
- 60秒burn只是新配方，不证明全图全coupling稳态；light不含TVB全分辨率大数组。不把已通过smoke解释为所有900父轨迹有效。

## 协作者下一步

读取README和COWORKER_GUIDE，安装后先运行自己的新目录smoke，再经明确预算批准决定完整网格。完整计划是900父、3600观测、最多18000次方法运行，不是本轮已完成数。
