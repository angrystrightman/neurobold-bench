# NeuroBOLD Bench：六模型前向因果闭环

一个可搬迁的本地仓库：**人工有向拓扑 → 区域/潜状态 → BOLD → 五种因果发现 → 与直接边 GT 评价 → 中文报告**。

这是统一入口下的新配方，不是六个历史 artifact 的逐元素重放。尤其 PLRNN、OU 和 Generic2D 已按确认改为 **60秒 burn-in、1200分析帧**。原项目、历史报告和 artifact 不被使用或改写。

协作者（包括协作者的 Codex）请先阅读本页，再读 [COWORKER_GUIDE.md](COWORKER_GUIDE.md)。仓库不放 `AGENTS.md`，所以需要显式将这两个文件交给助手阅读。

六模型的论文 PDF、中文机制分析、原文模拟图定位与参数来源见 [论文资料](docs/papers/README.md)。第三方论文保留各自许可状态，不因入库而改用本仓库的代码许可证；详见[入库与许可记录](docs/papers/ADMISSION.md)。

本地已完成一次六模型 smoke：**6条父轨迹、24个观测条件、120次方法运行**，见 [实际结果报告](reports/smoke-20261216/REPORT.md)。完整网格尚未运行；这不是六模型科学优劣的结论。

## 1. 先确认本次实际跑什么

所有模型 N=20；五种拓扑 S1–S5；完整计划为10个 seed、三档模型内 coupling、四档观测（clean/20/10/5 dB）。

|模型|内部更新时间|BOLD输出间隔|burn-in|分析帧|名义分析时长|每父条件完整更新数|
|---|---:|---:|---:|---:|---:|---:|
|PLRNN–BOLD|3 s离散步|3 s|60 s = 20点|1200|3600 s|1219次递推，含初始点共1220点|
|OU–FIR–BOLD|1 s精确离散转移|1 s|60 s = 60点|1200|1200 s|1259次转移，含初始点共1260点|
|TVB Generic2D–BOLD|2 ms|500 ms|60 s = 120输出帧|1200|600 s|330000积分步|
|TVB RWW–BOLD|2 ms|500 ms|60 s = 120输出帧|1200|600 s|330000积分步|
|TVB RWW-EI–BOLD|2 ms|500 ms|60 s = 120输出帧|1200|600 s|330000积分步|
|TVB Wilson–Cowan–BOLD|2 ms|500 ms|60 s = 120输出帧|1200|600 s|330000积分步|

PLRNN/OU 的保存序列包含 t=0，因此末时间戳比 `frames×interval` 的名义长度少一间隔。TVB 的 retained 时间相对分析起点为0.5…600 s；不伪造0 s输出。**1200帧不代表跨模型时长相同、有效样本量相同或任务难度相同。60秒 burn-in 也不是全网格稳态认证。**

|模型|三档coupling|观测/关键参数|
|---|---|---|
|PLRNN|c=0.5/1/1.5|A=0.6I，Sigma=0.04I；W=0.25c×非零均值归一权重；共享SPM-HRF、TR=3s、B=I、J=0|
|OU|r=0.1/0.2/0.3|A=−λI+λr×归一权重；λ=0.9161179640908408 s⁻¹，q=0.0004423915463317282；精确稳态初值；18-tap区域FIR|
|Generic2D|k=0.1/0.3/0.6|慢配方d=0.0004，nsig=[2e−6,0]；Heun；仅V进入BOLD|
|RWW|k=0.1/0.3/0.6|官方门控S；nsig=[1e−5]；Euler；仅S进入BOLD|
|RWW-EI|k=0.1/0.3/0.6|nsig=[1e−5,1e−5]；Euler；仅S_e进入BOLD；不做FIC|
|Wilson–Cowan|k=0.1/0.3/0.6|P=0.5、Q=0；nsig=[1e−6,0]；Heun；仅E进入BOLD|

完整参数（包括所有局部系数、初态规则、HRF）在 [configs/models.json](configs/models.json)，机制与历史实验区别见 [MODEL_NOTES](docs/MODEL_NOTES.md)。TVB 三档是 `Linear(a=k,b=0)`，仍会经过各局部模型自身的系数，不能解释成跨模型等强。TVB使用固定官方提交的原生 `Bold`，不额外跑Raw或TemporalAverage；BOLD内部4ms平均保持原实现。请求5/10/15ms延迟由人工长度20/40/60mm和速度4mm/ms构造；dt=2ms时实际离散为4/10/16ms，均保存。

## 2. 一次安装、先查计划

支持 Linux x86_64；需要 Git、`uv`（本次0.11.15）、可执行的 CPython3.11.15。无需GPU；方法依赖链的DAGMA发行包仍可能安装PyTorch/CUDA库，这不意味着本benchmark在GPU上运行。首次联网安装下载的是公开包，不上传实验材料。

```bash
cd /path/to/neurobold-bench
./bench setup
./bench doctor
./bench plan --profile smoke
./bench plan --profile grid
```

`setup` 使用四个独立 `.venv` 和仓库私有 `.cache/uv`，执行 `uv sync --locked --python 3.11.15`，不更改科研旧环境或全局配置。缺少Python时，uv仅在仓库私有 `.cache/python` 下载指定版本；不要进行系统安装或权限提升。可通过 `UV_PYTHON_INSTALL_DIR` 指定自己的私有Python目录。

四个环境不可合并：PLRNN和方法环境使用锁定的NumPy2.4.6；OU/TVB保持NumPy1.26.4/SciPy1.13.1。TVB固定提交 `fe9e4d4c65b5a5ec85ae802b66e560e808450556`。所有包版本和下载哈希在各环境的 `uv.lock`，来源在 [provenance/sources.json](provenance/sources.json)。

## 3. 一键小型闭环

```bash
./bench run --profile smoke --out runs/my-smoke --workers 2 --budget-hours 2
./bench verify runs/my-smoke
./bench report runs/my-smoke --out reports/my-smoke
```

smoke固定：六模型各一条完整时长的S2、seed20260625、中档coupling；共6父轨迹、24观测条件、最多120次真实方法拟合。**不截短1200帧，也不为验证再次生成。** 结果首先读 `reports/my-smoke/REPORT.md`，随后看 `EVIDENCE.json`、`tables/`、`figures/`。

只选择部分模型也可：

```bash
./bench run --profile smoke --models plrnn ou --out runs/pl-ou-smoke --workers 1 --budget-hours 2
```

已有输出目录拒绝覆盖。只有未完成且身份完全相同的run可显式续跑：

```bash
./bench run --profile smoke --out runs/my-smoke --workers 2 --budget-hours 2 --resume
```

resume中的预算是**追加预算**；必须得到运行者授权。代码、参数、锁、来源或producer commit变化会拒绝续跑。真实failed/timeout为终态，不会自动重试；未封存staging会停下要求人工审计，不删除或覆盖。已finalized的run不能resume。

## 4. 完整网格（本交付不自动运行）

完整计划：6×5×10×3＝900父轨迹；4观测档＝3600条件；每条件5方法各一次＝最多18000fits。失稳/常数父条件保留invalid，子条件跳过；并非保证所有900模型有效。

```bash
# 先批准计算预算和存储，再执行；下面24小时是命令示例，不代表已授权或完成。
./bench run --profile grid --out runs/full-grid --workers 2 --budget-hours 24
./bench verify runs/full-grid
./bench report runs/full-grid --out reports/full-grid
```

优先按模型分别运行便于管理预算：`--models rww` 等。不会自动续算，预算不足以覆盖下一任务上限时不启动；生成上限1800秒、方法600秒；剩余空间低于6GiB停止新任务。并发最多两个**条件worker**，每个条件内部五方法串行；父轨迹生成串行。

默认 `--storage light`：不保存TVB33万步的完整状态/驱动，但保存初态/参数/GT/HRF、BOLD、观测、分数、驱动和状态的流式哈希及质量统计。保存少量状态预览和BOLD时刻状态快照，不能冒充完整轨迹。`--storage full` 可选择HDF5全状态/驱动（压缩和磁盘I/O可能显著变慢，先估算空间）。两种模式均**不自动replay**。

## 5. 五方法与评价

|方法|本仓库实际协议|输出含义|
|---|---|---|
|PC|causal-learn0.1.4.8，Fisher-Z，alpha0.05，stable|对称skeleton，不声称恢复方向|
|DirectLiNGAM|lingam1.12.2，random_state20260625|abs(B[target,source]).T，仅一次转置|
|DAGMA|dagma1.1.1，linear/l2，lambda1=0.05，w_threshold=0|非负绝对分数[source,target]|
|Granger|statsmodels0.14.6，pairwise，模型阶数1–3|max F；保存每阶F及best order|
|TE|pyinform0.2.0，6分位bins，k=1|pairwise transfer entropy；不做source-lag扩展扫描|

不运行PCMCI+或cCCM，也不为它们写占位记录。每次方法得到自己的一份标准化输入副本，避免DAGMA等实现的输入写操作污染后续方法。

GT为模型直接结构边，分数统一`[source,target]`；PC用N(N−1)/2无序pair，其余用N(N−1)有序pair。主指标 **AP=average_precision_score**；历史`auprc`在这里映射为AP，但新表直接命名`ap`。同时保存AUROC、逐条件AP/prevalence、Precision@|E|、oracle Best F1和非互惠方向差。oracle F1使用当前GT选阈值；不能称held-out性能。

Granger的1–3 frames在PLRNN为3–9s，OU为1–3s，TVB为0.5–1.5s；这不是4/10/16ms传导延迟估计。冻结相同设置不等于各模型获得最佳适配，不根据成绩改参数或自动转置。

## 6. 读取数据、汇总与重绘

```bash
./bench read runs/my-smoke
./bench read runs/my-smoke --condition plrnn-N20-S2_chain_amplify-s20260625-c1-clean
```

数据字典见 [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)。所有NPZ无pickle、公共信号轴`(time,node)`；GT/score为`(source,target)`。读取任意结果可以用：

```python
import numpy as np
with np.load("runs/my-smoke/parents/plrnn-N20-S2_chain_amplify-s20260625-c1/observations/clean.npz", allow_pickle=False) as d:
    bold = d["signal"]       # 原始幅值
    x = d["standardized"]    # 方法实际输入
    gt = d["gt"]
```

`report`只读保存数据；噪声按model×topology×coupling分层，保留逐seed点，配对差为同父轨迹noisy−clean，PC单列。不会把失败/缺失填零，也不跨生成机制排统一总冠军。图内使用英文标签避免依赖系统中文字体，报告是中文。重复重绘请使用新目录。

## 7. 验证、移交和限制

```bash
./bench doctor
bash scripts/test_quick.sh
./bench verify runs/my-smoke
uv lock --check --project environments/tvb
```

`verify`核对文件及数组哈希、GT轴、BOLD时间、噪声分解、标准化、保存分数及其指标，不重新拟合或积分。科学方向fixture是额外的5次小型方法检查，入口见 [scripts/direction_fixtures.py](scripts/direction_fixtures.py)，不能将它混入正式attempt数。不要在同一artifact上重复执行。

搬迁：复制/克隆整个tracked仓库，在新位置执行setup；旧原始路径只存在于provenance历史信息，不是运行依赖。需要携带既有结果时，单独搬迁指定run与报告，再verify。`.venv`、缓存、大数组和runs不进Git；不复制历史Phase A–D大数据，不依赖Phase C父目录。

本项目是已知拓扑的合成前向benchmark，不是真实脑连接验证。新缩短burn-in与不同frames意味着不能把旧Phase D或旧网格成绩当作本仓库的成绩。

维护计划：[IMPLEMENTATION_PLAN](docs/IMPLEMENTATION_PLAN.md)；进度：[PROGRESS](docs/PROGRESS.md)；交付验收：[DELIVERY](docs/DELIVERY.md)。源核心保留各自LICENSE与来源，本仓库按GPL-3.0-only发布，不代表拥有第三方库版权。不要运行一次性 `provenance/import_sources.py` 来配置环境；它仅用于维护来源快照。
