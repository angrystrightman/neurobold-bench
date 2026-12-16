# 科学配方与历史复现实验的关系

## 这是哪一种“复跑”

本仓库独立生成新数据，并调用冻结版本的五方法。它不是读取既有分数再伪装成新实验，也不复用Phase C作为PLRNN父轨迹。旧实验的源实现与来源身份保留在vendor/provenance；旧实验结果不搬入新run。

统一的是入口、节点数、帧数、拓扑族、seed清单、观测噪声定义、方法接口与评价规则；**没有统一连续时间作用率、HRF、传导机制或有效样本量**。

## 六模型怎么把连接变成BOLD

### PLRNN

`z[t]=0.6*z[t-1]+W@relu(z[t-1])+epsilon[t]`，W[target,source]只有跨节点边；Sigma=0.04I是过程噪声协方差，不是标准差。初始点`mu0+epsilon[0]`计入保存样本。对含burn-in的完整z进行因果HRF卷积，再丢弃前20点；不额外对BOLD驱动做ReLU。空间映射B=I，没有nuisance输入。

1200个分析点×3秒=名义3600秒，保存相对时间0…3597秒。它仍是单速率离散前向模型，3秒步的A/W没有进行连续时间重标定。60秒warm-up不保证所有反馈图已稳态，达到幅值10的停止也不等于数学发散证明。

### OU–FIR

`dx=A x dt + L dW`，`Qc=L L.T=qI`；`A=-lambda*I+lambda*r*W_normalized`。A的非对角支撑才是GT。精确转移`F=exp(A*1s)`通常包含间接路径，不能把F二值化后当第二套直接因果真值。只有严格稳定A才允许稳态初始化。

每区域使用冻结先验采样的18-tap有限脉冲响应（FIR）核；不事后归一。完整1260点先卷积，丢弃60点，保留1200点。保存A/Qc/F/Q_delta/稳态协方差等用于解析核查。核不是被试公开拟合结果，噪声是显式benchmark SNR。本轮没有latent causal baseline。

### TVB四模型

TVB是平台。Generic2D、RWW、RWW-EI、Wilson–Cowan是不同局部方程。每个人工区域使用同类局部模型，通过有向权重和延迟连接。区域数20不是神经元数，也不是传感器数。

- Generic2D保留V/W，BOLD只读取V；d=0.0004为此前确认的慢配方，不是TVB默认d=0.02。
- RWW保留兴奋性突触门控S，BOLD读取S；原生[0,1]状态边界保留。
- RWW-EI保留S_e/S_i，BOLD只读取S_e；不做反馈抑制控制（FIC）。
- Wilson–Cowan保留群体E/I状态，BOLD只读取E；初态为孤立健康参考平衡点复制，不据全网格结果调节。

标准官方Simulator与对应随机积分器积分660000ms；原生Bold每4ms收集内部平均，再通过20s HRF，输出周期500ms。dt=2ms意味着一次4ms内部平均包含两次更新。只配置Bold，不额外运行Raw或TemporalAverage。

模型变量先选为单个驱动，再由monitor读取索引0。RWW-EI和WC不能把“两个内部状态之和”误送到BOLD。过程噪声按固定TVB定义：`sqrt(2*nsig*dt)*xi`，但最终随机Heun状态不是简单的确定性结果加kick；本仓库不重写积分顺序。

保存60s后的0.5…600s共1200帧。60s足以让20s HRF输入窗不再包含初始化的零填充，但不据此证明神经动力学已经稳态。

## 拓扑、seed和观测

五类工厂保持Junjie-derived原始排列、边结构和相对权重。S2是最长5节点的短链族，所以N=20有四条独立5节点链，不是20节点canonical chain。S4互惠边从最终矩阵计算；S5保存真正hub-origin边，不把target-target边混入hub恢复指标。

三个coupling档只缩放同张图，不重抽图。当前每个seed同时改变图与随机实现，不是“在一张固定图上的10次独立噪声重复”。TVB同N/seed跨coupling/topology复用命名的过程随机流，但不同动力学下状态当然不同。OU保留核心自身SeedSequence子流。不能把跨模型seed相同称为严格配对轨迹。

四观测条件共用父BOLD。noisy条件按每区域retained方差派生Gamma，并复用同一标准正态noise base；clean仅表示观测噪声为零。经验SNR超出±0.5dB只标注，不重新抽样，不调振幅以追求通过。

## 评价边界

五方法都只读BOLD标准化输入。结构GT、采样预测影响、HRF后的依赖和方法score不是同一个对象。固定五方法配置方便审计，但不等于每种方法在每模型上都获得最佳适配。

PC任务为skeleton；其余有向。Granger是成对预测，不宣称控制所有区域；TE是pairwise、目标history=1，不是条件多变量TE。模型假设与观测失配可能产生低AP；不自动改lag或转置来提高成绩。

报告分别讨论参数有效域、门控/边界访问、时间平滑、观测部分性与完成率；不将可复跑工程等同于真实脑生理验证。
