# 03. Multi-class Pairwise Adoption：面向三分类的类别对条件采纳

- 优先级：P0；成本：M；状态：提案，未运行
- 依据：TTCA 诊断指出 Finance 三分类中两个专家可能同时错到第三类；Reliability Formula 显示其效用与二分类不等价。

## 问题

Finance SP500/Nikkei 的类别为 decrease/neutral/increase。二分类时专家冲突必有一方正确，采纳阈值可解释为 0.5；三分类时 encoder 与 LLM 可能同时错到第三类，不能仅用 P(LLM correct) 或统一 precision threshold。现有 finance TTCA capture 很低。

## 假设与方法

建立有方向的类别对条件效用表：
U(a→b,z)=P(LLM correct, encoder wrong|a,b,z)-P(LLM wrong, encoder correct|a,b,z)。
a=encoder class、b=LLM class；z 包含两者置信差、encoder entropy、margin、source reliability、窗口收益/波动 regime。

采用 hierarchical estimator：先估计全局 utility，再向 task/domain 与 class-pair 层级收缩，防止稀疏类别对过拟合。对未见类别对默认 abstain。

## 实现

新增 pairwise_adoption.py；从 source OOF predictions 构造类别对表，使用 Beta-Binomial smoothing 或带 L2 的 logistic model。接入 run_ttca_sparse_call_gate.py 的 adoption gate，不改变 call gate。区分 helpful、harmful、both_correct、both_wrong。

## 实验

对照 task-type threshold 0.50:0.55、global source precision 0.55、pairwise table、hierarchical logistic。Finance 为主测试，Weather/Healthcare 保留为负控。固定相同 call gate 与 call rate。

## 指标与消融

Finance Macro-F1、per-class recall、neutral-to-directional 与 directional-to-neutral 转换精度、helpful/harmful/neutral switch、calibration、覆盖率。消融去掉 class pair、去掉 regime、无层级收缩、不同先验强度。

## 失败判据

若小类别对置信区间极宽，或 LODO 不优于固定 0.55，必须默认 abstain；不可用 target test 选择类别对阈值。检查是否只是增加少数类预测而牺牲多数类。

## 成功标准

Finance 两数据集在固定调用率下减少 harmful switches，改善 Macro-F1 或 directional recall，且不显著损害 neutral precision。
