# TTCA 与 Evidence Agent：第二轮实验路线图

> 本路线图直接从 2026-12-11 提交 b14c62b 的代码与实验记录衍生。重点围绕已暴露的失败模式提出可证伪实验。所有新方案尚未运行，不承诺提升。

## 研究基线与证据

主要入口：
- [TTCA_DIRECTION_DIAGNOSTICS.md](../../experiments/time_series_multimodal_tta/TTCA_DIRECTION_DIAGNOSTICS.md)
- [CONFLICT_AWARE_LLM_TTA_PILOT.md](../../experiments/time_series_multimodal_tta/CONFLICT_AWARE_LLM_TTA_PILOT.md)
- [ttca_evidence_ablation/README.md](../../experiments/time_series_multimodal_tta/src/ttca_evidence_ablation/README.md)
- run_ttca_sparse_call_gate.py、run_ttca_expert_selection_suite.py、run_ttca_encoder_critic_harness.py
- timecap_evidence_agent.py、timecap_context_v1.py、timecap_agent_station_*.py

关键事实：
1. TTCA oracle unweighted Macro-F1=0.7867，best-single=0.6581；oracle 使用 target labels，只能作上界。
2. Streaming source-threshold TTCA nominal 25% curve 点 F1=0.6734，捕获约 11.9% oracle gap；nominal 30% 主协议点为 0.6728。不能把 sweep 后最高点包装成预注册主结果。
3. 100% call 低于低/中预算区间；调用和采纳必须分开评价。
4. Weather SF 高调用率下出现单向标签切换/预测分布塌缩；full-batch JS cap 读取完整 target split，只能是 replay diagnostic。
5. Finance 是三分类，两个专家可能同时错到第三类；binary precision threshold 不足以描述 switch utility。
6. 冲突 pilot 仅 14 个样本，初始 LLM accuracy=0.7857、encoder=0.2143；reflection、verifier、vote 多数退化。仅作为失败信号，样本量不足以支持泛化结论。
7. Evidence Agent 站点扩展报告七任务等权 Macro-F1 从 58.43% 到 63.55%，但三城漏报从 20 增至 48；必须同时优化漏报风险。
8. Evidence Agent 强调 point-in-time 外部信息、vintage 和缺失证据回退；后续必须保持时点合法性。

## 13 条实验路径

| ID | 方向 | 主要问题 | 优先级 | 成本 |
|---|---|---|---|---|
| 01 | Causal Streaming Distribution Guard | Weather SF 高调用率塌缩 | P0 | M |
| 02 | Expected Switch Utility Router | 可靠性标量区分能力有限 | P0 | M |
| 03 | Multi-class Pairwise Adoption | Finance 三分类路由弱 | P0 | M |
| 04 | Adaptive Call Budget / Value of Compute | 固定预算不适配数据集 | P1 | M |
| 05 | Target-side Unlabeled Calibration | source-target uncertainty 尺度漂移 | P1 | M |
| 06 | Evidence-State Mediated Collaboration | 直接反思容易改错 | P1 | M-L |
| 07 | Structured Temporal Evidence Packet | 语言摘要缺少可验证时序量 | P1 | S-M |
| 08 | Point-in-Time Evidence Reliability | 外部证据可能过期/缺失/延迟 | P1 | M |
| 09 | Evidence Query Value-of-Information | Agent 不知道何时值得查询 | P1 | M |
| 10 | Asymmetric Precipitation Decision | Macro-F1 上升但漏报增加 | P0 | M |
| 11 | Cross-city Physical Transfer | 单站拟合泛化有限 | P2 | M-L |
| 12 | Lazy Evidence Cascade | 所有样本获取完整证据成本高 | P1 | M |
| 13 | Reliability-conditioned LLM Critic | 冲突不等于需要仲裁 | P2 | M |

## 推荐执行顺序

先稳住 TTCA：01 → 02 → 03；再 04、05。
再提升 Evidence Agent：07 → 08 → 09 → 12；并行 10。
最后做方法闭环：06 → 13；外部泛化做 11。

## 统一协议与红线

- 绝不使用 target test labels 训练、选阈值、选预算、选默认专家或更新记忆。只在最后计算指标。
- 流式方法第 t 个样本只能访问 source/validation、当前样本无标签信息、以及 target 前缀 1..t-1；不得预读完整 target split。
- source test labels 当前用于部分 TTCA calibration，是 released LLM coverage 不足的诊断妥协。严格论文协议必须改用 train/calib/dev 上同覆盖的预测；在此之前标记为 diagnostic。
- Oracle、target top-k、full-batch JS cap 都标记不可部署，不进正式主表。
- 按原始时间顺序进行多个 rolling-origin folds；每个 fold 独立锁定阈值。
- 训练方法至少 5 seeds；报告 Macro-F1、Accuracy、AUROC/AUPRC（适用时）、per-class recall、call rate、switch rate、correct/harmful switches、latency、tokens、外部查询成本。
- 天气预警必须报告漏报、误报、POD/Recall、FAR、CSI，并给定业务代价下的 decision utility，不能只看 Macro-F1。
- 站点/外部数据记录 forecast issue time、valid time、retrieval time、source vintage、缺失/回退原因；任何未来发布的数据均不可用。
- 新实验独立目录与 manifest；不要覆盖历史 artifacts。先做开发/校准，再封存 final_test。

## 论文动机参考

- TimeCAP (AAAI 2025): https://arxiv.org/abs/2502.11418
- SelectiveNet (NeurIPS 2019): https://arxiv.org/abs/1901.09192
- Conformal Risk Control (ICLR 2024): https://arxiv.org/abs/2208.02814
- Test-Time Adaptation survey: https://arxiv.org/abs/2303.15361
- Time-LLM (2023): https://arxiv.org/abs/2310.01728
- MOMENT (2024): https://arxiv.org/abs/2402.03885

文献只提供设计启发；每条实验都必须通过本仓库同口径对照验证。
