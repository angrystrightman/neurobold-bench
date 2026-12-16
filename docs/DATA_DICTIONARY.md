# 数据与状态字典

## Run布局

```text
RUN/
  manifest.json       # 身份、累计科学墙钟、worker、状态
  grid.json           # 所有计划项与展开参数
  events.jsonl        # 追加事件
  RUN.lock           # OS排他锁，不删除
  SEAL.json          # finalized后所有文件的SHA-256/字节数
  parents/<id>/
    request.json / result.json / generation.npz / worker.log / SEAL.json
    observations/{clean,20db,10db,5db}.npz
    full_state.h5    # 仅TVB full模式
  conditions/<id>/methods/<method>/
    request.json / result.json / result.npz / worker.log / SEAL.json
  staging/<unique-id>/ # 中断留下时不删、不自动复用
```

## 数组

- `bold_clean`：保留区间1200×N，原始幅值；`bold_full`含burn-in。
- `time_s`：相对分析起点的实际时间；`time_full_s`完整时间。
- `raw_weights`/`weights`：Junjie原始/非零均值归一矩阵，**target,source**。
- `gt`：布尔直接边，**source,target**，零对角。
- `noise_base`：1200×N的固定标准正态观测噪声实现。
- 观测`signal`/`observation_noise`/`standardized`：time,node；原始信号严格等于clean＋noise。
- `Gamma_diagonal`：按clean retained时间方差/SNR派生；不是过程噪声。
- `empirical_snr_db`：按保存noise的均方估计；clean使用NaN，JSON对应null。这一NaN是定义不适用，不是信号无效。
- `centering_anchor`、`centering_delta`、`std`：标准化精确操作为`((signal-anchor)-delta)/std`；`mean=anchor+delta`仅作便捷说明，防止大offset/小波动的消减误差。
- `score`：source,target，有限、零对角；PC对称。
- Granger `lag_statistics`：source,target,order(1–3)；`best_lag`为最佳模型阶数。`best_order_times_sampling_s`仅作时间范围对照，不是传导delay估计。
- PLRNN `core_*`：保留原核心trial,time,node轴及HRF/驱动，见vendored `SimulationResult`。
- OU：A、process_covariance、transition_matrix、discrete_process_covariance、stationary_covariance、latent_state(_full)、process_innovation、hrf_kernel及其他解析指标；原核心部分数组仍为trial,time,node。
- TVB：initial_history(history,state,node,mode)；request/actual delays及步数；HRF；`state_snapshot_at_bold_frames`是瞬时状态快照，**不是**4ms平均源或完整状态。`state_preview_first_250_steps`只含最初250步。
- TVB full HDF5：states和noise_driver(step,state,node)。失败前缀长度看attrs.completed_steps/noise_draws，后面预分配区域无效，不能读作真实零状态。driver是原生noise.generate返回值，尚未乘积分器幅度，也不是最终更新后的状态差。

## 状态

父：completed / invalid / failed / timeout。观测：COMPLETED / SKIPPED_PARENT_INVALID / METHODS_INCOMPLETE / PENDING。

run COMPLETE只表示所有计划项有终态且已运行方法完成，**可以包含invalid父条件**；不能解读为所有动力学都有效。METHODS_INCOMPLETE表示有方法真实失败；PENDING表示预算/空间guard或尚未计算。不得把missing写为0分。已finalized不可续写。

## 时间与复现强度

generation_seconds是生成函数计时；subprocess_wall_seconds含导入、保存和观察派生。方法runtime_seconds为wrapper计时；进程时间包含导入、评价和保存。多个worker的时间和不是墙钟。

默认light保存checksum、在线原生BOLD平均核查，不保存全部TVB驱动。验证是保存数据的完整性和代数核对，**不是generation replay**；本轮每个方法只跑一次。跨平台严格浮点逐元素一致不作保证，已封存文件的哈希则要求完全一致。
