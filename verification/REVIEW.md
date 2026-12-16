# 交付自审记录

本轮按用户边界串行实施，没有子代理。这是实现者自审，不声称独立外部审稿。

## 已核对

- 时间：PLRNN20点burn后1200点，OU60点burn后1200点；TVB330000步、1320完整BOLD帧、1200保留帧。初始点和TVB输出时间原点已分别说明。
- 科学设置：冻结local参数、S2真实工厂、共享noise base、GT转置一次；TVB原生Bold并未替换为Raw抽样。
- 方法：每个worker输入独立副本，strict版本，无PCMCI+/cCCM；PC骨架与directed任务的分母不同。Granger仍为1–3阶，不是TE source-lag20新协议。
- 数据：无pickle；输出存在拒绝覆盖；失败、timeout和pending保留真实状态；不可变子任务封存；已完成run拒绝resume。
- 资源：新增任务前检查6GiB；生成串行，最多两个方法条件worker；预算按墙钟，不将并行worker时间相加。
- 所有正式数据检查只读：哈希、分量和、标准化、保存score的指标重算；没有第二次轨迹/replay/方法双跑。

## 检查中修复的问题

1. 续跑预检与取得锁之间，另一个controller可能完成finalization；新增锁内复查，测试先失败再通过。未发生在本次已完成smoke中。
2. full模式HDF5的1000步chunk对人工250步测试过大；chunk取`min(1000,steps)`。未改变正式330000步配置，smoke使用light所以不受影响。
3. 报告原拟称“fit时间”，但wrapper计时含backend导入；改为明确wrapper口径。
4. 报告核对脚本的布尔字段原被当数字；改为独立布尔分支，全部120行原始指标与90行配对差现在逐项精确一致。

科学生产提交是`29babdb07b7d5402f659c519aaa147360223e9aa`，最终交付还含上述防御性修复和文档。原artifact不补写新commit；两种身份分别保留。

## 限制与未声称完成的工作

- 完整900父条件网格未运行；不能从单S2/单seed smoke得出稳定域、鲁棒性或通用算法排名。
- 60秒burn-in不是普适稳态认证；不同输出间隔导致不同名义时长与有效样本量。
- full存储经人工输入I/O测试，未再执行full模式科学轨迹。light不含全TVB状态，不能独立逐步replay。
- resume覆盖了预算边界及假worker中断/恢复；未为了验收强杀一条真实科学轨迹。未封存staging保留并要求人工审计，不自动重算。
- 移植验收在同一Linux主机的新checkout进行，不能替代所有硬件/操作系统的数值一致性测试。
- Precision@|E|分数并列使用稳定排序；PC二值分数的该指标受并列顺序影响，主要看AP与AUROC且不混入有向排名。
- TVB缺少可选geodesic扩展的warning只影响surface功能；本仓库使用region connectivity，没有安装或冒充验证surface路径。

## 视觉核对

检查12张PNG及其SVG源：噪声图178×130mm、信号图178×78mm，240dpi，9pt正文；全页与缩览检查无裁剪、重叠。灰度下仍靠单独panel、轴标签和marker识别，无依赖红绿区分的结论。单seed下灰色配对线与teal中位线重合是预期，不代表多seed不确定性。

CSV全部120行指标和90行配对差反查通过；波形来自各模型第一个预定parent、region0，无按分数选图。信号纵轴独立、幅值未跨模型校准，caption已经说明。
