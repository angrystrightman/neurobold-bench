# TVB Generic2D–BOLD：平台论文支持什么，当前慢配方改变了什么

主要引用：Sanz Leon et al. (2013), *The Virtual Brain: a simulator of primate brain network dynamics*，Frontiers in Neuroinformatics 7:10。[DOI](https://doi.org/10.3389/fninf.2013.00010)；[PDF](../pdf/SanzLeon2013.pdf)。页码采用 PDF 页，等于文章页脚页码。BOLD 共同依据见 [Friston2000](../pdf/Friston2000.pdf) 与 [观测说明](../SHARED_BOLD_OBSERVATION.md)。

## 1. 不能只用一个“Generic2D+BOLD 原论文”标签概括

TVB（The Virtual Brain）是把连接、局部模型、耦合、积分器、噪声和观测 monitor 组合起来的平台。Generic2dOscillator 是其中一个现象学局部模型，原生 Bold 是另一层观测算子。2013 平台论文给出 Generic2D 方程、模块图和多种模拟示例；当前冻结版本的源码与 notebook 才能确定本项目实际执行的组合。

每个人工区域直接演化两个群体状态 V 和 W，不是先模拟数千个神经元再求平均。“2D”是两个状态维度，不是二维空间；V/W 也没有在本配方中标定成 mV、Hz 放电率或真实脑区生理量。只有 V 驱动 BOLD，W 是没有被直接观测的局部恢复状态。

## 2. 方程与当前慢配方

按固定 `oscillator.py` 的计算式、区域模型无 local surface coupling：

\[
C_i(t)=k\sum_j\widetilde W_{ij}V_j(t-\delta_{ij}),
\]
\[
\dot V_i=d\tau[\alpha W_i-fV_i^3+eV_i^2+gV_i+\gamma I+\gamma C_i],
\quad
\dot W_i=\frac d\tau(a+bV_i+cV_i^2-\beta W_i).
\]

当前代入后为

\[
\dot V_i=0.0004(W_i-V_i^3+3V_i^2+C_i),\qquad
\dot W_i=0.0004(-2-10V_i-W_i).
\]

V 的变化由内部恢复反馈、非线性自作用和延迟网络输入共同决定。一个上游节点影响的是下游导数，不是让下游复制其波形。W 不是长程连接矩阵；本文用 `weights` 或 \(\widetilde W_{ij}\) 区分网络权重与单节点 W 状态。

当前 `d=0.0004`，固定版本 trait 默认是 0.02；其余局部参数为 τ=1、I=0、a=−2、b=−10、c=0、e=3、f=1、g=0、α=β=γ=1。d 变小会放慢两条确定性方程，但过程噪声和传导延迟也有各自时间尺度，不能说它只是“同一信号横轴拉长50倍”。本配方过程噪声为 `nsig=[2e-6,0]`，不是旧 raw benchmark 的 `[1e-4,0]`。这些修改来自此前报告中的 BOLD 配方探索，不是2013论文默认。

## 3. 时间、延迟及 BOLD 的实际链路

当前 HeunStochastic 的 dt=2 ms；60 s burn＋600 s 分析，共330,000积分步。每条非零结构边请求5/10/15 ms延迟，以20/40/60 mm人工长度和4 mm/ms速度实现。固定 TVB 将其离散为4/10/16 ms，必须同时保留请求值和实际值。

只启用原生 Bold：每4 ms收集两次已更新的 V 状态并平均 → 20 s HRF历史 → 每500 ms输出一次 → 去掉前60 s。最后1200个BOLD点不是1200次动力学更新；BOLD内部平均也不是独立并行 `TemporalAverage` monitor。与观测有关的精确核、输出偏置和单位边界见共用观测说明。

初始历史 V∈[−0.25,−0.15]、W∈[−0.15,0.15]，每区域抽取后在延迟历史内保持常数。过程噪声独立注入 V，clean 不将它关闭。当前配方没有额外刺激，不是受刺激官方 notebook 的逐参数复现。

## 4. 原论文及官方示例的可用证据

| 定位 | 原文展示什么 | 可以支持/不能支持什么 |
|---|---|---|
| PDF p.11 Fig.5 | 平台可配置模块 | 支持模块化，不代表每种组合均有生理校准 |
| p.14 Code3 | Generic2D 的两条方程 | 支持模型族；当前延迟和观测仍需查固定实现 |
| p.15 Fig.7 | 74区域、随机Heun；1–64 s与0.015625–0.25 ms成本扫描 | 是旧硬件/配置结果，不能拿来直接推算当前dt=2 ms运行时间 |
| p.16 Fig.8–9 | 特定调参节点约40 Hz，网络及coupling/速度扫描 | 不证明当前默认或慢配方自主40 Hz振荡 |
| p.18 Fig.11、p.19 Fig.12 | 刺激、区域活动及EEG示例 | 不是我们当前600 s静息BOLD波形 |

固定源码的 [BOLD刺激 notebook](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_documentation/demos/simulate_region_bold_stimulus.ipynb) 是组合方法的参考，不足以把我们的人工图、无刺激、d、nsig、burn和时长都称为官方方案。本包保留链接而不复制整个TVB仓库。

本次只读核查该固定notebook：它把局部a设为0.5，使用官方连接文件、76位置的刺激权重、25 s中心/2 s宽度的Gaussian刺激、Linear=.0126、HeunDeterministic(dt=.5 ms)、60 s总时长，并同时输出1 ms TemporalAverage和500 ms Bold。它与我们a=−2、无刺激、随机Heun、人工图及慢d配方差别很大，不能只因都叫Generic2D＋Bold就期待同一波形。源单元文本和完整文件哈希见[notebook核查](../evidence/official_notebooks.json)；没有执行任何单元。

## 5. 我们应该如何解释优势与风险

优势是官方可配置平台、明确的区域动力学、连接延迟、隐藏恢复状态及可拆分的观测层。它适合做“源动力学—采样—BOLD滤波如何改变结构恢复”的可控研究。

但慢BOLD不意味着神经积分可随输出间隔任意放大。dt=2 ms是本配方的成本折中，并非全模型族最大安全步长。共享HRF强烈平滑，源信号是否有足够低频网络调制仍取决于工作点；修改d也改变网络与延迟的相对尺度。没有新的对照时，不能把性能改善唯一归因于“更适合BOLD”。

旧 TVB_REGION_RAW 的90条采样告警和cCCM方向告警属于另一套 dt/monitor/frames/方法配置。本包不把这些计数移植到当前BOLD网格。当前工程可复跑，不等于真实脑生理验证，也不等于所有直接结构边可识别。

引用建议：TVB2013交代平台/模型族，固定TVB代码交代精确方程与Bold实现，Friston2000交代血流动力学背景，仓库参数锁交代慢配方和人工网络。参见 [证据索引 Generic2D](../EVIDENCE_INDEX.md#generic2d)。
