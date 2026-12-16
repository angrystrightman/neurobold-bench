# Wilson–Cowan–BOLD：群体动力学经典，不是1972年的fMRI模型

核心论文：Wilson HR & Cowan JD (1972), *Excitatory and Inhibitory Interactions in Localized Populations of Model Neurons*，Biophysical Journal 12(1):1–24。[DOI](https://doi.org/10.1016/S0006-3495(72)86068-5)；[PDF](../pdf/WilsonCowan1972.pdf)。PDF页码与印刷页码一致。

## 1. 原方法模拟什么

原论文从局部神经元群体出发，以E/I两个连续变量描述兴奋性和抑制性活动，研究稳态、阈值、滞后和极限环。它不是逐神经元脉冲仿真，也没有BOLD或fMRI模块。其定义与推导可看p.3 “The model”、p.7–10的时间粗粒化以及p.10 Eq.11–12。

原文E/I是群体每单位时间活跃比例的描述，并以背景活动为参考；当前TVB数值没有标定成实际Hz、mV或具体细胞数量。不能因为名称中有E/I，就把它与RWW-EI的突触门控Se/Si视为相同状态。

## 2. 当前方程和长程输入位置

固定官方实现中，长程coupling由源区域E进入目标区域E方程；I通过局部回路受到影响。令

\[
C_i(t)=k\sum_j\widetilde W_{ij}E_j(t-\delta_{ij}),\quad
u_{e,i}=12E_i-12I_i+0.5+C_i,\quad u_{i,i}=13E_i-11I_i,
\]
\[
\mathcal S_e(u)=\frac1{1+e^{-1.2(u-2.8)}}-\frac1{1+e^{3.36}},
\quad\mathcal S_i(u)=\frac1{1+e^{-(u-4)}}-\frac1{1+e^4},
\]
\[
\dot E_i=[-E_i+(1-E_i)\mathcal S_e(u_{e,i})]/10,
\quad\dot I_i=[-I_i+(1-I_i)\mathcal S_i(u_{i,i})]/10.
\]

两个sigmoid都向下平移，使零输入对应零响应；不宜把未平移版本当作完全相同方程。衰减、有限可激活比例与反馈非线性共同决定工作点。`I`在这里是抑制群体状态，不能与Generic2D中名为I的外部参数混淆。

原文p.10 Eq.11–12具有相同群体方程结构，但没有我们人工区域连接、延迟、额外随机输入和BOLD观测这些层。

## 3. 当前参数不是照抄论文Fig.4

| 项目 | 论文/官方基线 | 当前配方 |
|---|---|---|
| 局部抑制I→E | 原文p.10 Fig.4 c2=4；真实TVB trait c_ei=4 | c_ei=12，benchmark调整 |
| 背景输入 | 原文该图P=Q=0；TVB默认P=0 | P=.5、Q=0，无额外刺激 |
| 其余主要反馈 | c_ee=12，c_ie=13，c_ii=11 | 保持这些固定trait值 |
| 时间/响应 | 当前trait τ_e=τ_i=10 ms；a_e=1.2,b_e=2.8,a_i=1,b_i=4 | 保留，不声称所有历史图使用完全相同时间常数 |
| 噪声 | 原文机制是确定性群体模型 | nsig=[1e-6,0]，只对E注入独立白噪声 |
| BOLD | 1972原文无BOLD | 只E→原生Bold；I参与内部演化，保存精度取决于light/full模式 |

当前c_ei与P来自此前“持续背景波动”配方决定，不是从图形好看或本轮AP再调出来。固定点初态为孤立节点求根后复制到区域/历史窗口，不是全延迟网络已达到稳态的证明。

完整参数：c_ee/c_ei/c_ie/c_ii=12/12/13/11；τ_e/τ_i=10/10；a_e/b_e/c_e=1.2/2.8/1；a_i/b_i/c_i=1/4/1；θ_e=θ_i=0；r_e=r_i=k_e=k_i=α_e=α_i=1；P=.5、Q=0、shift_sigmoid=True。HeunStochastic，dt=2 ms，60+600 s，BOLD周期500 ms，1200分析点。原生range标签不等于运行期硬裁剪；本配方不增加[0,1] clipping。

## 4. 原论文有哪些真正可看的模拟结果

- **p.10 Fig.3**：原式与时间粗粒化近似的数值响应；说明模型简化有尺度假设。
- **p.10 Fig.4**：E/I相平面、等值线和多个稳态；图注有实际参数，不要用源码旧说明表替代它。
- **p.11 Eq.15**：平移logistic响应函数。
- 原文后续相平面、刺激响应与振荡图用于说明动力学可能性，不构成“当前参数必有自主振荡”的证据。论文没有统一的BOLD TR、frames或60秒burn要求，这些项应记为“不适用”，而不是“漏报”。

官方 [相平面 notebook](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_documentation/demos/remake_figure_WilsonCowan.ipynb) 是局部机制参考，不是当前网络BOLD实验完整配方。当前观测需单独引用 [TVB](../pdf/SanzLeon2013.pdf) 与 [Friston2000](../pdf/Friston2000.pdf) 的背景和实际代码。

## 5. 优势、限制及合理命名

优势是局部负反馈、非线性工作点、激励与抑制作用可直接解释；适合研究局部反馈如何改变网络可见影响。代价是BOLD只读E、I隐藏，长程输入叠加后工作点可能改变；人工图和常数背景不等于个体脑连接与生理驱动；BOLD平滑与有限时长又进一步限制直接边恢复。

原文已经讨论不同输入和参数可产生不同动力学，因此“官方Wilson–Cowan”不是一套唯一波形的名称。当前版本可准确称为“TVB官方Wilson–Cowan机制＋benchmark背景波动参数＋E-only一阶BOLD前向观测”。不能说1972论文验证了我们的BOLD、dt或因果发现成绩。

重要核查：源码类注释有一张历史参数表，与实际trait和原文Fig.4均不完全一致；当前 `_numba_dfun` 的长程项只进E，不按类注释泛称的P/Q入口推断双路输入。详见 [来源纠正](../SOURCE_NOTES.md)、[证据索引 WC](../EVIDENCE_INDEX.md#wilson-cowan)。
