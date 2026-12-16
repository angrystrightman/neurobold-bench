# 证据索引：结论 → 原文 → 实现

核查日期：2026-12-16。论文PDF页码均为从1开始；印刷页偏移保存在[bibliography.json](bibliography.json)。短哈希仅便于阅读，完整代码/历史来源身份与迁移记录见[PROVENANCE](PROVENANCE.json)及书目。原审阅包的绝对路径输入锁不复制入库。

证据等级：P=本次读过原论文/原页；C=核对固定实现；A=只读核对已有作者数据；H=历史审计，本轮未重新执行其科学验证。正文不得把H写成新实验结果。

<a id="plrnn"></a>
## PLRNN

| ID | 支持的事实 | 原文/代码定位 | 等级 |
|---|---|---|---|
| PL-01 | 分段线性潜动力学、过程噪声 | Koppe2019 PDF p.4 Eq.1 | P |
| PL-02 | BOLD卷积z、B和nuisance J | p.5 Eq.3；作者 `PLRNN_BOLD.m` 的getHRF/g_mu | P/C |
| PL-03 | 当前canonical核及纯观测算子 | `vendor/plrnn/plrnn_signal/observation.py:40,71` | C |
| PL-04 | 当前人工W、B=I、空J、过程协方差 | `src/neurobold_bench/generation.py:212–229`；配置快照 | C |
| PL-05 | 原论文合成/人类数据不等于当前网格 | p.26–28；历史Phase D设计和DECISIONS | P/H |

作者库：[DurstewitzLab/PLRNN_SSM](https://github.com/DurstewitzLab/PLRNN_SSM)。本地移植与作者代码不是一个版本身份：作者类通过公开接口取得HRF，Python代码是审计后的本地实现。TR=3的历史来源没有被本轮重新解释成原文通用要求。

<a id="ou"></a>
## dC-Cov OU–FIR

| ID | 支持的事实 | 定位 | 等级 |
|---|---|---|---|
| OU-01 | 稳定OU、Lyapunov、反对称S | Benozzo2024 PDF p.16–17/980–981 Eq.1–4 | P |
| OU-02 | FIR先验18 taps、1 s、10,000响应 | p.18–19/982–983 Eq.9与估计段 | P |
| OU-03 | 作者尺度λ/q | `data.mat` mouse original_fit；[计算定义和数值](evidence/source_checks.json) | A |
| OU-04 | 当前精确离散/初始化 | `vendor/ou/dccov_signalgen/dynamics.py`、`simulation.py`；`benchmark_worker.py:130` | C |
| OU-05 | 重建SPM先验，不是作者拟合核 | `hrf.py:177,243,253`；历史HRF_REFERENCE及SOURCE_AUDIT | C/H |
| OU-06 | 人工A和稳定性门禁 | `generation.py:251–270` | C |

作者库：[danilobenozzo/dCCov_rsfMRI](https://github.com/danilobenozzo/dCCov_rsfMRI)，历史固定提交 `a411d3c33bf238b2739ddd5d5b7c19669b970d73`。MAT哈希 `c3fc66ac…2010` 本轮核对一致。SPM12 r7771固定提交 `3085dac00ac804adb190a7e82c6ef11866c8af02`；[spm_fx_fmri](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_fx_fmri.m)、[spm_gx_fmri](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_gx_fmri.m)。本轮不重建HRF先验。

<a id="generic2d"></a>
## TVB Generic2D

| ID | 支持的事实 | 定位 | 等级 |
|---|---|---|---|
| G2-01 | 平台模块、两状态机制 | SanzLeon2013 p.11 Fig.5、p.14 Code3 | P |
| G2-02 | 特定40 Hz例子，不是全部配置 | p.16 Fig.8–9 | P |
| G2-03 | 当前实际方程 | 固定 `oscillator.py:435–455` 的_numba_dfun_g2d | C |
| G2-04 | d=.0004、nsig=2e−6、初始历史 | 配置；`generation.py:56–59,72` | C |
| G2-05 | 请求/实际延迟与Bold配置 | `generation.py:39–49,73–94` | C |

官方[模型源码](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_library/tvb/simulator/models/oscillator.py)和[刺激BOLD示例](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_documentation/demos/simulate_region_bold_stimulus.ipynb)。源码及示例只提供各自范围的依据，不能把本配方称为完整官方示例复现。

<a id="rww"></a>
## RWW

| ID | 支持的事实 | 定位 | 等级 |
|---|---|---|---|
| RW-01 | 决策网络约化基础 | WongWang2006 p.3/1316 Fig.1 | P |
| RW-02 | 全脑单门控S、参数单位 | Deco2013 p.4/11242 Eq.6–8 | P |
| RW-03 | 原论文完整Balloon、20 min/2 s | p.5/11243 Eq.26–30及FC simulation段 | P |
| RW-04 | 当前H速率换算、J_N与远程项 | 固定 `wong_wang.py` `_numba_dfun` | C |
| RW-05 | w=1/I_o=.3来自示例而非trait默认 | [固定notebook](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_documentation/demos/simulate_reduced_wong_wang.ipynb)；配置 | C |

论文以FC和动力学解释为目标，不是直接结构边AP。神经积分dt原文未在本次定位，不用示例dt补填。

<a id="rww-ei"></a>
## RWW-EI

| ID | 支持的事实 | 定位 | 等级 |
|---|---|---|---|
| EI-01 | E/I门控、参数与Se驱动血流 | Deco2014 p.4/7889 Eq.5–10、Table3 | P |
| EI-02 | FIC是额外调节，不是模型名称自动包含 | 同页FIC方法及p.6–8 Fig.1–3 | P |
| EI-03 | 当前G=2、lamda=0、J_i=1 | 固定 `wong_wang_exc_inh.py` 与配置；fic=false | C |
| EI-04 | 只Se作为variables_of_interest | `generation.py:52–53,73–74` | C |

官方[实现](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_library/tvb/simulator/models/wong_wang_exc_inh.py)。不把局部默认J_i等同原文FIC优化结果。

<a id="wilson-cowan"></a>
## Wilson–Cowan

| ID | 支持的事实 | 定位 | 等级 |
|---|---|---|---|
| WC-01 | 群体E/I及粗粒化动力学 | WilsonCowan1972 p.3、p.7–10、Eq.11–12 | P |
| WC-02 | Fig.4参数与sigmoid | p.10 Fig.4、p.11 Eq.15 | P |
| WC-03 | 实际长程仅进E及平移sigmoid | 固定 `wilson_cowan.py` `_numba_dfun` | C |
| WC-04 | 当前c_ei/P改动、平衡点历史 | 配置；`generation.py:60–69` | C |

官方[实现](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_library/tvb/simulator/models/wilson_cowan.py)、[相平面示例](https://github.com/the-virtual-brain/tvb-root/blob/fe9e4d4c65b5a5ec85ae802b66e560e808450556/tvb_documentation/demos/remake_figure_WilsonCowan.ipynb)。1972论文无BOLD；该观测层单独引用。

<a id="bold"></a>
## 共享BOLD与仓库身份

| ID | 支持的事实 | 定位 | 等级 |
|---|---|---|---|
| HB-01 | 完整血流模型与Volterra关系 | Friston2000 p.3/468 Fig.2、p.7/472 Fig.5 | P |
| HB-02 | TVB实际一阶核表达式 | `datatypes/equations.py:481–521` | C |
| HB-03 | 4 ms内部平均、20 s缓冲、−1和增益 | `simulator/monitors.py:909–975` | C |
| HB-04 | 当前未做新replay；light/full含义 | `generation.py:97–209,273–298`；参数快照 | C |
| HB-05 | 六模型当前参数、1200frames与60s | [配置快照](evidence/current_models.json)、[逐字段CSV](evidence/parameter_inventory.csv) | C |

上述代码路径均相对于仓库根目录：例如[生成实现](../../src/neurobold_bench/generation.py)、[PLRNN观测算子](../../vendor/plrnn/plrnn_signal/observation.py)、[OU精确离散](../../vendor/ou/dccov_signalgen/dynamics.py)、[配置](../../configs/models.json)。TVB审阅时读取安装于 `environments/tvb/.venv/lib/python3.11/site-packages/tvb/` 的版本；该环境不随论文材料复制。不用行号替代身份：PROVENANCE保存相对来源身份、字节数、哈希，TVB条目同时提供固定上游URL，换环境后优先按commit核对。原论文PDF身份见书目。

原审阅阶段只读取得三个固定官方notebook：RWW示例、WC相平面和Generic2D刺激BOLD。本目录保留其[URL、完整文件哈希及源单元文本哈希](evidence/official_notebooks.json)；源单元阅读文件仅保留在仓库外原审阅包，未迁入本目录。没有运行单元，也没有把notebook内嵌图复制成我们的结果。

## 核查与保护的范围

原审阅包的输入锁记录163项，覆盖139个仓库tracked文件、所选论文库PDF/OCR、八个TVB源码与历史OU来源审计；补充锁记录六项作者MAT/作者代码/历史依据。入库时重新检查上述受保护来源，仅允许根README新增论文入口，其他旧tracked文件与外部输入保持原字节；原审阅包也保持不变。新论文材料的身份另列PROVENANCE。不遍历整个服务器的全部artifact，因此不将有限保护检查写成全盘字节证明；本次没有重新运行科学验证。
