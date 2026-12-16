# TVB RWW-EI–BOLD：保留局部兴奋/抑制，只观察 S_e

主要论文：Deco et al. (2014), *How Local Excitation–Inhibition Ratio Impacts the Whole Brain Dynamics*，Journal of Neuroscience 34(23):7886–7898。[DOI](https://doi.org/10.1523/JNEUROSCI.5068-13.2014)；[PDF](../pdf/Deco2014.pdf)。理论基础与单变量约化比较分别见 [WongWang2006](../pdf/WongWang2006.pdf)、[RWW分析](04_TVB_RWW_BOLD.md)。PDF页1=印刷7886。

## 1. 原方法为什么保留 E/I 两类门控

原文的问题是：跨区域兴奋输入增加后，局部兴奋/抑制平衡如何影响全脑静息相关和刺激响应？重点机制之一是反馈抑制控制（feedback inhibition control，FIC），通过调节每区域的局部抑制强度维持低放电工作点。

当前使用其双群体动力学，但 **FIC=false、J_i=1固定**，没有拟合每区域抑制强度，也没有证明兴奋群体都处于约3 Hz。不能把论文中“FIC改善拟合/信息能力”的结论当作本配方已实现的优势。

## 2. 两个状态怎样相互影响

每区域有兴奋门控 \(S_e\) 和抑制门控 \(S_i\)，不是两个空间节点。20区域仍是20×20结构GT，而非40×40。当前固定实现：

\[
C_i=k\sum_j\widetilde W_{ij}S_{e,j}(t-\delta_{ij}),
\]
\[
I_{e,i}=w_pJ_NS_{e,i}-J_iS_{i,i}+W_eI_o+GJ_NC_i+I_{ext},
\quad I_{i,i}=J_NS_{e,i}-S_{i,i}+W_iI_o+\lambda GJ_NC_i,
\]
\[
H_{e/i}(I)=\frac{a_{e/i}I-b_{e/i}}{1-\exp[-d_{e/i}(a_{e/i}I-b_{e/i})]},
\]
\[
\dot S_e=-S_e/\tau_e+(1-S_e)\gamma_eH_e(I_e),\quad
\dot S_i=-S_i/\tau_i+\gamma_iH_i(I_i).
\]

局部E先影响I，I再负反馈E；远程输入只来自其他区域的S_e。源码名 `lamda=0` 关闭远程输入直达I的支路，却不关闭本地E/I回路。`G=2`仍参与远程作用，不能只报告外部Linear的k而忘记内部G与J_N。

## 3. 参数来源和时间尺度

| 参数组 | 当前数值 | 来源与边界 |
|---|---|---|
| E响应 | a_e=310，b_e=125，d_e=.160 | 原文Table3/固定实现；H为Hz尺度 |
| E门控 | τ_e=100 ms，γ_e=.000641 | 100 ms NMDA相关慢门控；γ含ms换算 |
| I响应 | a_i=615，b_i=177，d_i=.087 | 固定实现/原文Table3 |
| I门控 | τ_i=10 ms，γ_i=.001 | 将Hz响应用于ms时间方程 |
| 局部与背景 | w_p=1.4，J_N=.15，J_i=1，W_e=1，W_i=.7，I_o=.382，I_ext=0 | 固定默认；J_i未进行FIC优化 |
| 远程 | G=2，lamda=0，k=.1/.3/.6 | G/lamda固定实现默认，k与人工图是benchmark设定 |
| 过程/时间 | nsig=[1e-5,1e-5]；EulerStochastic；dt=2 ms | TVB噪声约定；不声称等于原文σ=.01的同一单位参数 |

原文PDF p.4/7889 Eq.5–10与Table3是最直接的方程依据。该页明确忽略长程传导延迟；我们却加入请求5/10/15 ms的人工延迟，dt=2 ms后实际4/10/16 ms。因此“遵循官方机制”不等于“每个假设照搬论文”。原文FIC的10 s是一次调节迭代的模拟时长，不是我们应该采用的总BOLD分析时长。

原文PDF p.2/7887的实测数据是66区域、2 s TR、每次10 min/300有效volumes；这属于经验对照。原文如何获得BOLD在p.4指向Balloon–Windkessel及先前工作，本包不擅自把当前dt=2 ms、60+600 s、500 ms输出写成原论文数值协议。

## 4. 为什么只用 S_e 做 BOLD，保留了什么局限

原文p.4明确用兴奋性突触活动 \(S^{(E)}\) 驱动血流动力学，支持本轮Se-only选择。Si仍在内部演化，但最终方法输入仅为Se经过原生Bold后的单区域通道。当前light存储保留状态快照与统计，full模式才保存全分辨率Si；不能混称。S_e是门控，不是直接的电压或fMRI值；隐藏Si会影响S_e的可见动力学。

当前60 s burn＋600 s分析，330,000积分步；4 ms内部均值每次包含2个状态，20 s核、500 ms输出、1200 retained frames。初始历史采用官方随机初始化；保留原生[0,1]边界。清除HRF启动零填充不保证神经稳态，也不保证Euler的候选dt对所有参数都同样精确。

## 5. 原论文图表阅读路线

- **PDF p.4/7889，Eq.5–10、Table3与FIC小节**：先区分局部门控模型、远程输入和调参算法。
- **p.6/7891，Fig.1**：局部/跨区域连接后有无FIC的活动差异。
- **p.7/7892，Fig.2**：全局coupling、工作点及局部反馈调节。
- **p.8/7893，Fig.3**：不同机制与经验FC的比较。不能将其FC匹配度读成我们直接边AP。
- 后续刺激/任务图属于论文额外实验；当前没有运行，不能借其结果声称当前人工图的信息能力已验证。

## 6. 适合保留的价值与限制

价值是显式E/I反馈和不同突触时间尺度，以及有论文依据的兴奋性读出；可以研究局部隐变量、平衡与长程网络对BOLD恢复的影响。主要限制是没有FIC、没有个体连接/参数拟合、只观察Se、人工正权图、固定HRF和方法设置。不同拓扑的总输入不同，即使非零边均值一致，也不能认为它们有相同工作点。

推荐表述：“使用TVB官方ReducedWongWangExcInh动力学，以Se驱动一阶BOLD观测的无FIC人工拓扑benchmark。”应同时引用Deco2014、TVB固定实现及共用观测依据，不称为“已复现论文FIC结果”。

参见 [实现注释纠正](../SOURCE_NOTES.md)、[证据索引 RWW-EI](../EVIDENCE_INDEX.md#rww-ei)。
