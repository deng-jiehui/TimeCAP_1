# 01. Causal Streaming Distribution Guard：因果在线分布保护

- 优先级：P0；成本：M；状态：提案，未运行
- 依据：TTCA_DIRECTION_DIAGNOSTICS 的 Weather SF full-batch JS cap 诊断和 streaming source-threshold 主表。

## 要解决的问题

Weather SF 的 source-threshold 调用率在 target 上可明显高于名义预算；50% nominal 时 realized call rate 达 0.8963，F1 从 30% 点的 0.6590 降到 0.6099。full-batch JS cap 的离线诊断能缓解 label collapse，但依赖完整 target test 分布，不能部署。目标是把事后全量分布截断改成只看历史前缀的在线保护。

## 核心假设

维护预测分布的因果滑动记忆，并在新切换会导致近期类别分布异常偏移时 abstain，可减少 harmful switches，不需要预读未来样本。

## 方法设计

对每个 target 样本 t：
1. 计算 encoder baseline 类别概率和候选 LLM 类别。
2. 从历史前缀缓存最近 W 个已处理样本的 selected prediction（不存标签）。
3. 计算 selected distribution 的 EMA、class entropy、最大类占比、相对 encoder-only 前缀分布的 JS。
4. 若 proposed switch 超过预先锁定的 drift budget，则拒绝切换；否则接受。
5. 每次只在预测完成后更新 memory，绝不使用当前样本标签。

建议状态：m_t=(1-β)m_(t-1)+β·onehot(yhat_t)，使用 JS(m_t,m_t_encoder) 或最大类占比差作为 guard。W∈{16,32,64}、β∈{0.02,0.05,0.1}、cap∈{0.01,0.02,0.03}。阈值必须在 source/validation 预先选择。

## 代码改动

以 run_ttca_sparse_call_gate.py 为主 runner；新增 streaming_distribution_guard.py，将状态更新写成纯函数，方便单元测试。新增 replay harness，确保逐样本按 timestamp 排序。复用 strict_ttca_protocol.py manifest，不读取 full target arrays 的分布。

## 实验设计

对照当前 source-threshold TTCA、无 guard、full-batch JS cap（仅诊断）、causal EMA-JS、causal class-balance guard。重点报告 Weather SF，同时保留全部七数据集防止单集过拟合。

## 指标与消融

Macro-F1、Accuracy、AUROC、realized call rate、switch rate、correct/harmful switches、最大类占比、prefix-JS、触发次数、p50/p95 latency。消融 EMA vs sliding window、只 class-balance vs JS、是否对 encoder baseline 做同样统计。至少 5 个时间起点/rolling folds；采用时间块 bootstrap。

## 失败判据与风险

若 Weather SF F1 改善但其他数据集明显回退，或 guard 只是把调用率压低而没有提升同预算性能，则不成立。风险是冷启动噪声、短前缀统计不稳、真实类别变化被误判为塌缩。

## 成功标准

不访问未来样本/标签，减少 Weather SF 高预算 harmful switches；七任务平均性能不低于无 guard，且相同 realized call-rate 下 risk-coverage 更好。
