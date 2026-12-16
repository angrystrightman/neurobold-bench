# TVB ReducedWongWang–BOLD：从突触门控到静息网络

主要论文：Deco et al. (2013), *Resting-State Functional Connectivity Emerges from Structurally and Dynamically Shaped Slow Linear Fluctuations*，Journal of Neuroscience **33**(27):11239–11252。[DOI](https://doi.org/10.1523/JNEUROSCI.1091-13.2013)；[PDF](../pdf/Deco2013.pdf)。理论基础：[Wong & Wang 2006](../pdf/WongWang2006.pdf)，DOI [10.1523/JNEUROSCI.3733-05.2006](https://doi.org/10.1523/JNEUROSCI.3733-05.2006)。

## 1. 两篇论文各自承担什么角色

Wong–Wang 2006 从感知决策网络出发，用慢突触和递归反馈解释证据积累。其两个选择性群体不等于当前RWW-EI的兴奋/抑制两状态。Deco2013进一步把局部脉冲网络约化为每区域一个突触门控变量，研究结构网络如何形成静息功能连接及慢波动。

所以 TVB 的 `ReducedWongWang` 应同时交代理论约化来源与全脑单变量实现来源；只引用“Wong-Wang2006”会让读者误以为我们复现了决策任务。

## 2. S 是门控状态，不是原始膜电位

当前每区域仅一个 S，表达平均兴奋性突触门控。网络输入经非线性响应函数改变 S 的开启速率：

\[
C_i=k\sum_j\widetilde W_{ij}S_j(t-\delta_{ij}),\quad
x_i=wJ_NS_i+I_o+J_NC_i,
\]
\[
H(x)=\frac{ax-b}{1-e^{-d(ax-b)}},\qquad
\dot S_i=-S_i/\tau_s+(1-S_i)\gamma H(x_i).
\]

第一项是门控衰减，第二项受可用比例 `1−S` 和输入响应共同控制。RWW 的 d 是响应函数参数，**不是Generic2D的全局动力学速度d**。时间按TVB实现为ms；TVB这一版本将 H 以每ms的速率尺度表达，不能只比原论文的a/b/d数值而忽略单位换算。

## 3. 论文、trait默认、notebook与当前配方

| 设置 | 原文/官方来源 | 当前采用 |
|---|---|---|
| 结构 | Deco2013，66个人类皮层区域 | N=20人工有向S1–S5，不使用被试connectome |
| 响应函数 | 原文p.11242：a=270、b=108、d=0.154 s | a=.270、b=.108、d=154 ms；与速率单位配套 |
| 慢门控 | τs=100 ms；原文γ=.641/1000配Hz | TVBγ=.641配每ms的H |
| 局部w/I_o | 原文w=.9、I_o=.3；当前trait默认w=.6、I_o=.33 | notebook选择w=1、I_o=.3；本配方沿用 |
| 观测 | 原文非线性Balloon–Windkessel | 原生Bold的一阶核，输入S |
| 时间 | 原文模拟FC：20 min、BOLD每2 s | 当前60 s burn＋600 s分析、每0.5 s输出 |
| 积分/噪声 | 官方notebook为EulerStochastic(dt=1 ms)、nsig=1e-5 | 当前统一配方dt=2 ms、nsig=1e-5 |

以上区别都重要：原文20 min/2 s来自PDF p.5/印刷p.11243；不是我们任选参数后再反过来“匹配论文”。论文正文没有在本次核查中给出一个可以直接等同当前TVB dt的完整数值求解器设置，留为未明确核实项，不把notebook的dt倒填为原论文参数。

当前J_N=.2609、coupling k=.1/.3/.6；长程作用还经过J_N和H。官方 [RWW notebook](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_documentation/demos/simulate_reduced_wong_wang.ipynb) 演示的是5 s、TemporalAverage(period=1 ms)、Linear(a=.5/50)，不是本轮完整BOLD闭环。不能据这个notebook声称当前三档k是官方推荐。

原生S边界[0,1]保留；初始历史由官方初始化和独立随机流生成。噪声幅度按TVB `sqrt(2 nsig dt)` 解释，不将论文σ与nsig直接当相同参数。仅S进入BOLD，不存在额外隐藏I状态被我们忘记保存；抑制过程是在约化中被消去的，不等于模型没有抑制的理论来源。

## 4. 去哪里看原论文模拟结果

- **Deco2013 PDF p.4/11242，Eq.6–8**：单变量约化方程与参数，直接对应TVB核心。
- **p.5/11243，Eq.26–30**：原论文完整血流动力学；请与TVB一阶核区分。
- **p.8/11246，Fig.3**：模拟/经验FC的一致性与coupling工作点；这不是直接边AP。
- **p.9/11247，Fig.4**：线性化、稳定特征值、慢频率与血流滤波的关系。
- **p.11/11249，Fig.6**：经验与模型主空间模式。
- **WongWang2006 PDF p.3/1316，Fig.1**：从脉冲网络到低维决策模型；p.5/1318 Fig.3展示任务表现，不是静息BOLD。

## 5. 优势与不能照搬的结论

慢突触门控提供明确的局部时间尺度，单变量网络便于解析近似和成本控制；这比仅凭名字“RNN/oscillator”推断信号性质更具体。但原文的成功依赖结构、工作点、参数以及FC目标。我们的人工正权图、较短记录、观测核和直接边评价均不同，不保证获得相同稳定工作点或结构恢复水平。

原文讨论靠近不稳定边界的慢涨落，并不意味着应按AP把当前coupling调至临界区。边界访问、过强同步、低方差和BOLD平滑都需要看实际run；工程中的[0,1]状态限制也必须纳入解释。RWW–BOLD的正确定位是“有生物物理约化背景的人工区域前向模型”，而不是原文全部connectome与神经元级结果的复现。

参见 [共用观测](../SHARED_BOLD_OBSERVATION.md)、[参数来源](../PARAMETER_PROVENANCE.md)、[证据索引 RWW](../EVIDENCE_INDEX.md#rww)。
