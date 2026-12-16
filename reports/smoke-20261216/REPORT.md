# 六模型 BOLD 因果闭环报告

本次 profile：`smoke`；状态：`COMPLETE`。本报告只读取保存的数据，不重新积分、replay 或运行方法。

计划 6 条父轨迹、24 个观测条件。实际方法 attempts 120；每个条件每方法最多一次。
观测状态：`{'COMPLETED': 24}`。科学运行墙钟 9.70 分钟（含进程启动、生成、保存、方法与检查点；两个 worker 不重复相加）。

**如果这是 smoke：它是接口和流程验收，不是完整五拓扑、十 seed 的科学结果。完整 grid 不能由 smoke 推断为已运行。**

## 参数与时间

|模型|N|burn-in/s|frames|输出间隔/s|名义分析时长/s|内部步长/s|
|---|---:|---:|---:|---:|---:|---:|
|plrnn|20|60|1200|3|3600|3|
|ou|20|60|1200|1|1200|1|
|generic2d|20|60|1200|0.5|600|0.002|
|rww|20|60|1200|0.5|600|0.002|
|rww_ei|20|60|1200|0.5|600|0.002|
|wilson_cowan|20|60|1200|0.5|600|0.002|

PLRNN/OU 含 t=0 初始样本，因此末时间戳比“frames×间隔”的名义时长少一个间隔；TVB 首 retained 时间为0.5秒。60秒是固定 warm-up，不证明全网格已稳态。
GT 统一为参数矩阵[target,source]的非对角支撑转置。PLRNN为W；OU为连续A而不是exp(AΔt)；TVB为结构连接而非BOLD预测图。
clean仍有过程噪声；三个noisy条件共用同一标准正态noise base。每个观测按区域标准化，仅方法输入标准化，原始BOLD不改。

## 耗时口径

|模型|生成函数累计/s（含burn-in）|父进程累计/s|方法wrapper累计/s（含导入）|方法进程累计/s|
|---|---:|---:|---:|---:|
|plrnn|0.06|1.07|48.57|66.94|
|ou|0.03|4.31|52.00|71.10|
|generic2d|92.45|93.29|48.78|67.09|
|rww|80.70|81.34|47.53|66.18|
|rww_ei|86.70|87.46|55.30|72.97|
|wilson_cowan|106.96|107.81|49.68|67.42|

累计方法时间是worker时间，不能与并行运行墙钟相加。wrapper计时包含backend导入与拟合/评分，不是纯算法内核计时；方法进程还包含解释器启动、读写与评价。timeout/failed没有有效wrapper计时则留空在逐attempt表；上表加总的是已记录值，不意味着失败不耗时。

## 分模型、拓扑、coupling结果

AP 是 Average Precision，不是判断准确率；AP lift 在每条件用 AP/prevalence 计算。AUROC、oracle Best F1 等完整值在 [metrics.csv](tables/metrics.csv)。oracle F1 阈值使用当前GT，不是held-out结果。PC始终为unordered skeleton。

### plrnn

|topology|coupling|noise|method|status|AP|AUROC|
|---|---:|---|---|---|---:|---:|
|S2_chain_amplify|1.0|clean|pc|completed|0.3959|0.9084|
|S2_chain_amplify|1.0|clean|lingam|completed|0.2303|0.6985|
|S2_chain_amplify|1.0|clean|dagma|completed|0.3213|0.7919|
|S2_chain_amplify|1.0|clean|granger|completed|0.9242|0.9961|
|S2_chain_amplify|1.0|clean|transfer_entropy|completed|0.7927|0.9801|
|S2_chain_amplify|1.0|20db|pc|completed|0.3959|0.9084|
|S2_chain_amplify|1.0|20db|lingam|completed|0.2389|0.6994|
|S2_chain_amplify|1.0|20db|dagma|completed|0.3602|0.7924|
|S2_chain_amplify|1.0|20db|granger|completed|0.9342|0.9967|
|S2_chain_amplify|1.0|20db|transfer_entropy|completed|0.7283|0.9471|
|S2_chain_amplify|1.0|10db|pc|completed|0.4189|0.9142|
|S2_chain_amplify|1.0|10db|lingam|completed|0.2333|0.6957|
|S2_chain_amplify|1.0|10db|dagma|completed|0.4577|0.8419|
|S2_chain_amplify|1.0|10db|granger|completed|0.9851|0.9991|
|S2_chain_amplify|1.0|10db|transfer_entropy|completed|0.3587|0.8496|
|S2_chain_amplify|1.0|5db|pc|completed|0.4740|0.9256|
|S2_chain_amplify|1.0|5db|lingam|completed|0.1566|0.6037|
|S2_chain_amplify|1.0|5db|dagma|completed|0.3827|0.8632|
|S2_chain_amplify|1.0|5db|granger|completed|0.9721|0.9981|
|S2_chain_amplify|1.0|5db|transfer_entropy|completed|0.3271|0.7639|

![noise-plrnn-S2-k1.png](figures/noise-plrnn-S2-k1.png)

![signal-plrnn.png](figures/signal-plrnn.png)

噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。
信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。
真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。

### ou

|topology|coupling|noise|method|status|AP|AUROC|
|---|---:|---|---|---|---:|---:|
|S2_chain_amplify|0.2|clean|pc|completed|0.2657|0.8567|
|S2_chain_amplify|0.2|clean|lingam|completed|0.3141|0.7260|
|S2_chain_amplify|0.2|clean|dagma|completed|0.1493|0.7564|
|S2_chain_amplify|0.2|clean|granger|completed|0.1986|0.7275|
|S2_chain_amplify|0.2|clean|transfer_entropy|completed|0.0932|0.6418|
|S2_chain_amplify|0.2|20db|pc|completed|0.2657|0.8567|
|S2_chain_amplify|0.2|20db|lingam|completed|0.3115|0.7627|
|S2_chain_amplify|0.2|20db|dagma|completed|0.1245|0.7435|
|S2_chain_amplify|0.2|20db|granger|completed|0.2422|0.7594|
|S2_chain_amplify|0.2|20db|transfer_entropy|completed|0.0647|0.6041|
|S2_chain_amplify|0.2|10db|pc|completed|0.2555|0.8341|
|S2_chain_amplify|0.2|10db|lingam|completed|0.2482|0.6711|
|S2_chain_amplify|0.2|10db|dagma|completed|0.1729|0.7830|
|S2_chain_amplify|0.2|10db|granger|completed|0.3782|0.8146|
|S2_chain_amplify|0.2|10db|transfer_entropy|completed|0.0601|0.5342|
|S2_chain_amplify|0.2|5db|pc|completed|0.2712|0.8427|
|S2_chain_amplify|0.2|5db|lingam|completed|0.3287|0.7155|
|S2_chain_amplify|0.2|5db|dagma|completed|0.1259|0.7454|
|S2_chain_amplify|0.2|5db|granger|completed|0.3976|0.8302|
|S2_chain_amplify|0.2|5db|transfer_entropy|completed|0.0559|0.5043|

![noise-ou-S2-k0.2.png](figures/noise-ou-S2-k0.2.png)

![signal-ou.png](figures/signal-ou.png)

噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。
信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。
真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。

### generic2d

|topology|coupling|noise|method|status|AP|AUROC|
|---|---:|---|---|---|---:|---:|
|S2_chain_amplify|0.3|clean|pc|completed|0.1469|0.6749|
|S2_chain_amplify|0.3|clean|lingam|completed|0.1353|0.6131|
|S2_chain_amplify|0.3|clean|dagma|completed|0.0717|0.6051|
|S2_chain_amplify|0.3|clean|granger|completed|0.1363|0.6607|
|S2_chain_amplify|0.3|clean|transfer_entropy|completed|0.1227|0.5829|
|S2_chain_amplify|0.3|20db|pc|completed|0.1546|0.6835|
|S2_chain_amplify|0.3|20db|lingam|completed|0.0792|0.5738|
|S2_chain_amplify|0.3|20db|dagma|completed|0.0702|0.5915|
|S2_chain_amplify|0.3|20db|granger|completed|0.1351|0.6542|
|S2_chain_amplify|0.3|20db|transfer_entropy|completed|0.1151|0.5800|
|S2_chain_amplify|0.3|10db|pc|completed|0.1373|0.6523|
|S2_chain_amplify|0.3|10db|lingam|completed|0.0826|0.5530|
|S2_chain_amplify|0.3|10db|dagma|completed|0.0817|0.6456|
|S2_chain_amplify|0.3|10db|granger|completed|0.1531|0.6909|
|S2_chain_amplify|0.3|10db|transfer_entropy|completed|0.0468|0.5112|
|S2_chain_amplify|0.3|5db|pc|completed|0.1280|0.6297|
|S2_chain_amplify|0.3|5db|lingam|completed|0.1306|0.5381|
|S2_chain_amplify|0.3|5db|dagma|completed|0.0664|0.6564|
|S2_chain_amplify|0.3|5db|granger|completed|0.1201|0.7079|
|S2_chain_amplify|0.3|5db|transfer_entropy|completed|0.1305|0.5859|

![noise-generic2d-S2-k0.3.png](figures/noise-generic2d-S2-k0.3.png)

![signal-generic2d.png](figures/signal-generic2d.png)

噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。
信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。
真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。

### rww

|topology|coupling|noise|method|status|AP|AUROC|
|---|---:|---|---|---|---:|---:|
|S2_chain_amplify|0.3|clean|pc|completed|0.3093|0.8599|
|S2_chain_amplify|0.3|clean|lingam|completed|0.1359|0.6854|
|S2_chain_amplify|0.3|clean|dagma|completed|0.3026|0.8669|
|S2_chain_amplify|0.3|clean|granger|completed|0.1004|0.7124|
|S2_chain_amplify|0.3|clean|transfer_entropy|completed|0.0765|0.6121|
|S2_chain_amplify|0.3|20db|pc|completed|0.2799|0.8287|
|S2_chain_amplify|0.3|20db|lingam|completed|0.1341|0.6846|
|S2_chain_amplify|0.3|20db|dagma|completed|0.3008|0.8372|
|S2_chain_amplify|0.3|20db|granger|completed|0.0946|0.7018|
|S2_chain_amplify|0.3|20db|transfer_entropy|completed|0.0574|0.5472|
|S2_chain_amplify|0.3|10db|pc|completed|0.2579|0.8003|
|S2_chain_amplify|0.3|10db|lingam|completed|0.1508|0.6868|
|S2_chain_amplify|0.3|10db|dagma|completed|0.2735|0.8398|
|S2_chain_amplify|0.3|10db|granger|completed|0.0996|0.7055|
|S2_chain_amplify|0.3|10db|transfer_entropy|completed|0.0411|0.4490|
|S2_chain_amplify|0.3|5db|pc|completed|0.2871|0.7920|
|S2_chain_amplify|0.3|5db|lingam|completed|0.1409|0.6660|
|S2_chain_amplify|0.3|5db|dagma|completed|0.2765|0.8012|
|S2_chain_amplify|0.3|5db|granger|completed|0.1069|0.6748|
|S2_chain_amplify|0.3|5db|transfer_entropy|completed|0.1259|0.6236|

![noise-rww-S2-k0.3.png](figures/noise-rww-S2-k0.3.png)

![signal-rww.png](figures/signal-rww.png)

噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。
信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。
真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。

### rww_ei

|topology|coupling|noise|method|status|AP|AUROC|
|---|---:|---|---|---|---:|---:|
|S2_chain_amplify|0.3|clean|pc|completed|0.7273|0.9828|
|S2_chain_amplify|0.3|clean|lingam|completed|0.3273|0.7637|
|S2_chain_amplify|0.3|clean|dagma|completed|0.4210|0.7536|
|S2_chain_amplify|0.3|clean|granger|completed|0.2638|0.9131|
|S2_chain_amplify|0.3|clean|transfer_entropy|completed|0.2900|0.8223|
|S2_chain_amplify|0.3|20db|pc|completed|0.7273|0.9828|
|S2_chain_amplify|0.3|20db|lingam|completed|0.2131|0.6978|
|S2_chain_amplify|0.3|20db|dagma|completed|0.4185|0.7521|
|S2_chain_amplify|0.3|20db|granger|completed|0.3195|0.9301|
|S2_chain_amplify|0.3|20db|transfer_entropy|completed|0.2573|0.8465|
|S2_chain_amplify|0.3|10db|pc|completed|0.6667|0.9770|
|S2_chain_amplify|0.3|10db|lingam|completed|0.2193|0.7296|
|S2_chain_amplify|0.3|10db|dagma|completed|0.3288|0.7457|
|S2_chain_amplify|0.3|10db|granger|completed|0.5653|0.9706|
|S2_chain_amplify|0.3|10db|transfer_entropy|completed|0.4525|0.9348|
|S2_chain_amplify|0.3|5db|pc|completed|0.5161|0.9569|
|S2_chain_amplify|0.3|5db|lingam|completed|0.1667|0.6550|
|S2_chain_amplify|0.3|5db|dagma|completed|0.1969|0.7115|
|S2_chain_amplify|0.3|5db|granger|completed|0.6016|0.9725|
|S2_chain_amplify|0.3|5db|transfer_entropy|completed|0.5333|0.9447|

![noise-rww_ei-S2-k0.3.png](figures/noise-rww_ei-S2-k0.3.png)

![signal-rww_ei.png](figures/signal-rww_ei.png)

噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。
信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。
真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。

### wilson_cowan

|topology|coupling|noise|method|status|AP|AUROC|
|---|---:|---|---|---|---:|---:|
|S2_chain_amplify|0.3|clean|pc|completed|0.4706|0.9483|
|S2_chain_amplify|0.3|clean|lingam|completed|0.1724|0.6624|
|S2_chain_amplify|0.3|clean|dagma|completed|0.2093|0.7703|
|S2_chain_amplify|0.3|clean|granger|completed|0.1367|0.6255|
|S2_chain_amplify|0.3|clean|transfer_entropy|completed|0.0454|0.5067|
|S2_chain_amplify|0.3|20db|pc|completed|0.5000|0.9540|
|S2_chain_amplify|0.3|20db|lingam|completed|0.1749|0.6602|
|S2_chain_amplify|0.3|20db|dagma|completed|0.2662|0.8000|
|S2_chain_amplify|0.3|20db|granger|completed|0.1558|0.6786|
|S2_chain_amplify|0.3|20db|transfer_entropy|completed|0.1578|0.6755|
|S2_chain_amplify|0.3|10db|pc|completed|0.5517|0.9626|
|S2_chain_amplify|0.3|10db|lingam|completed|0.2452|0.7030|
|S2_chain_amplify|0.3|10db|dagma|completed|0.4156|0.8647|
|S2_chain_amplify|0.3|10db|granger|completed|0.3058|0.8388|
|S2_chain_amplify|0.3|10db|transfer_entropy|completed|0.0892|0.5965|
|S2_chain_amplify|0.3|5db|pc|completed|0.6154|0.9713|
|S2_chain_amplify|0.3|5db|lingam|completed|0.4187|0.7685|
|S2_chain_amplify|0.3|5db|dagma|completed|0.3928|0.8793|
|S2_chain_amplify|0.3|5db|granger|completed|0.3906|0.8910|
|S2_chain_amplify|0.3|5db|transfer_entropy|completed|0.0853|0.5342|

![noise-wilson_cowan-S2-k0.3.png](figures/noise-wilson_cowan-S2-k0.3.png)

![signal-wilson_cowan.png](figures/signal-wilson_cowan.png)

噪声图：每条灰线是同一父轨迹的配对观测，teal为该条件的中位数；不构造置信区间。PC未混入有向曲线。
信号图使用各模型原始幅值，纵轴独立缩放；不同模型的幅值没有跨模型生理标定，不能据图高低比较活动强弱。
真实 noisy−clean 配对差在 [paired_noise.csv](tables/paired_noise.csv)，不是两个总体中位数相减。AP上升不意味着观测噪声促进底层传播。

## 研究与工程边界

- 六种生成机制的coupling、采样间隔、HRF和GT含义不同，不发布跨模型通用排行榜。相同1200帧不等于相同名义时长或有效样本量。
- PLRNN强反馈可能越界；OU必须稳定且A与采样转移不同；TVB BOLD可能平坦、高自相关、同步或饱和。低AP不是代码失败。
- RWW/EI保留官方[0,1]边界，边界访问已记录；并非新增隐式clipping。TVB请求5/10/15ms在dt=2ms下实际为4/10/16ms。
- Granger是pairwise阶数1–3最大F；TE为6bins、k=1；这些统计时间尺度不等于传导delay。LiNGAM/DAGMA同帧假设也不保证适配BOLD。
- light模式保存BOLD、GT、初始历史、HRF、在线统计与全状态/驱动哈希；不保存TVB每步大数组，因此不能凭light artifact执行逐步replay。full存储也未在本次重新replay。
- smoke只有一张S2图、一个seed、中档coupling，无法评估五拓扑鲁棒性、十seed变异或三档coupling趋势。

## 证据与复查

[证据索引](EVIDENCE.json) · [父轨迹](tables/parents.csv) · [所有条件](tables/conditions.csv) · [方法attempt耗时](tables/runtime.csv) · [视觉规格](VISUAL_SPEC.json)
重绘使用仓库 `./bench report RUN --out NEW_REPORT`；默认拒绝覆盖。保存文件核验使用 `./bench verify RUN`。没有调用生成器、因果后端或重新积分。
