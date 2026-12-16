# dC-Cov OU–FIR–BOLD：解析动力学与论文复现边界

核心论文：Benozzo et al. (2024), *Analyzing asymmetry in brain hierarchies with a linear state-space model of resting-state fMRI data*，Network Neuroscience 8(3):965–988。[DOI](https://doi.org/10.1162/netn_a_00381)；[PDF](../pdf/Benozzo2024.pdf)。PDF 页 1 对应印刷页 965，此后印刷页=PDF 页+964。

## 1. 原文关心什么，dC-Cov 又是什么

原文研究有效连接的非对称性、脑区信息流层级和时间不可逆性。它在稳定线性随机状态空间模型下，把有效连接矩阵分解为与零时滞协方差和差分协方差有关的部分。dC-Cov 是 differential cross-covariance，不是一种新 HRF，也不是我们五种因果发现方法之一。

当前实验把该模型框架改成已知人工拓扑的前向生成器：先指定连续直接作用矩阵，再生成 OU 潜状态，经区域 FIR 得到 BOLD，最后评价其他方法。原论文则从实际 rsfMRI 做参数估计和层级分析。这两个任务相关，但不是同一个任务。

## 2. A：连续直接作用；F：一个采样间隔后的总传播

Ornstein–Uhlenbeck（OU）过程可写成

\[
dx=A x\,dt+L\,dW_t,\quad Q_c=LL^T.
\]

`A[target,source]` 表示 source 对 target 瞬时变化率的作用，单位 s⁻¹。稳定要求所有特征值实部为负；此时存在稳态协方差 \(\Sigma\)，满足

\[
A\Sigma+\Sigma A^T+Q_c=0.
\]

原文 PDF p.16–17/印刷 p.980–981 Eq.1–4 给出模型、稳态和分解：

\[
S=\tfrac12(A\Sigma-\Sigma A^T),\quad A=(-Q_c/2+S)\Sigma^{-1}.
\]

当前采用精确离散化，而不是用一秒 Euler 步长近似积分：

\[
x_{k+1}=Fx_k+\xi_k,\quad F=e^{A\Delta t},\quad
Q_\Delta=\int_0^{\Delta t}e^{Au}Q_ce^{A^Tu}\,du.
\]

`exp` 是矩阵指数。即使 A 只有 0→1→2，F 的 0→2 元素也可能非零，因为一个采样间隔内影响可沿两条边传递。这个间接传播不是增加了 A 的直接边。因果方法最终读到的还不是 x 或 F，而是下述 BOLD。

## 3. FIR 观测：论文依据与重建内容

有限脉冲响应（FIR）把每区域过去的状态加权：

\[
b_i[k]=\sum_{\ell=0}^{17}h_{i,\ell}x_i[k-\ell],\qquad y_i[k]=b_i[k]+\eta_i[k].
\]

原文 PDF p.18–19/印刷 p.982–983 Eq.9 和 “Effective connectivity estimation” 明确：用 Balloon–Windkessel 生成 10,000 个典型响应，构建区域 FIR 先验；18 samples、1 s 间隔；再通过稀疏 DCM 的 EM 做估计。当前先验按冻结 SPM12 r7771 实现重建，区域核确定性抽样，不事后归一化。**这不是作者公开的被试拟合 FIR 或观测 R。**

作者仓库释放了 `data.mat` 中的拟合矩阵及派生统计，足以核查部分原论文分析；没有完整的原始 BOLD、潜状态后验、拟合区域核、观测协方差或完整 sparse-DCM 反演代码。本实验没有用任何“未知作者核”的替代品冒称精确拟合复现。

## 4. 当前参数从哪里来

\[
A=-\lambda I+\lambda r\widetilde W,\quad
\lambda=0.9161179640908408\;\mathrm{s}^{-1},\quad
Q_c=0.0004423915463317282\,I.
\]

λ 与 q 来自作者 mouse `original_fit` 的汇总尺度，**不是论文正文给所有脑网络的通用常数**。把它们变为统一对角衰减、各向同性过程噪声，再组合 Junjie 人工相对边权，是 benchmark 参数化。r=0.1/0.2/0.3 也由我们定义。

当前 N=20、burn=60 s、分析 1200 点、采样 1 s、名义分析 1200 s。初态直接抽自精确稳态高斯分布（前提是 A 稳定）；60 s 在这里主要提供 FIR 历史和一致截取规则，而不是用来弥补任意初态。完整 1260 点含初态，1259 次转移。读取冻结 FIR 资源不等于本轮重新运行 10,000 次血流动力学生成。

| 原论文数据/方法定位 | 原文报告 | 不应混成当前设置 |
|---|---|---|
| PDF p.15/979，mouse | 20 只鼠，TR=1 s，1920 volumes，74 ROI | 当前20指人工区域数，不是动物数 |
| PDF p.15/979，MPI-LMBB | TR=1.4 s，657 volumes | 原始采样间隔不同于统一 FIR 的1 s描述 |
| PDF p.15/979，HCP | TR=0.72 s，1200 frames/run | 不能把当前1200点说成复制HCP协议 |
| PDF p.19/983，FIR | 18 taps，1 s，10,000-response prior | 当前区域 realization 是重建先验抽样，不是作者后验核 |

## 5. 原图阅读入口

- **PDF p.4/968 Fig.1**：dC-Cov 与潜状态功率谱、自相关关系，适合理解“非对称”不只是画一张有向图。
- **PDF p.7/971 Fig.3**：模拟与经验数据的同步/亚稳态指标；它不是直接 A 边恢复 AP。
- **PDF p.8/972 Fig.4**：A、协方差与 dC-Cov 行列强度的关系。
- **PDF p.10/974 Fig.5**：源/汇及网络层级分析；不能作为当前因果方法成绩的代用品。

## 6. 优势和必须写明的局限

优势是稳定性、协方差、连续—离散关系可以解析核查；A/F/QΔ 和随机实现均可保存。其代价是线性高斯机制不表达任意非线性状态切换；区域 FIR 与低采样率又改变可见的依赖。

主 GT 固定是 A 的直接非对角边，不是 F 的非零支撑，也不是 dC-Cov 的符号图。因此“发现一个可达间接预测影响”在直接边任务里仍可能算假阳性。这是评价目标的严格性，不足以证明方法错误或 A 永远不可恢复。当前没有 latent causal baseline，不能把低分唯一归因于 HRF。

另有一个原文措辞注意点：p.17 的 source/sink 行列描述存在容易混淆的句子。本包以 `dx_i/dt=sum_j A_ij x_j`、`S_ij` 定义和代码为轴向依据，不通过一句自然语言替换方程的方向。保持 `A[target,source] → GT[source,target]`，也不宣称 S 等于我们的直接边 GT。

推荐引用方式：Benozzo2024 解释线性状态空间与不对称统计；SPM 来源解释重建核；仓库参数锁解释人工图、尺度、SNR 和采样。名称使用“paper-informed OU–FIR–BOLD forward benchmark”，不写“作者被试级完整生成复现”。

参见 [共用观测](../SHARED_BOLD_OBSERVATION.md)、[证据索引 OU](../EVIDENCE_INDEX.md#ou)、[版本差异](../SOURCE_NOTES.md)。
