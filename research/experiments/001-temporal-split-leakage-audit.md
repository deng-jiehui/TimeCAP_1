# temporal split leakage audit：时间切分与 raw-window 泄漏审计

- 优先级：P0；工程成本：S
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
README 将样本定义为 data[i:i+window_size] 对应一个标签；encoder/result_utils.py 使用约 60/20/20 顺序切分并对 Weather 做边界调整。滑窗相邻样本天然共享观测值，split 边界是否发生输入窗口交叠尚未被证明或排除。

## 假设与创新
若 train/validation/test 的原始时间窗口交叠，会高估泛化；purged split 可给出更可信的下界。建立 SplitManifest，逐样本记录输入起止时间、标签时间、split 和源数据 hash。

## 实现方案
新增 experiments/001-temporal-split-leakage-audit/ 的审计脚本；复用 encoder/result_utils.py 的样本索引逻辑，避免复制一套不一致逻辑。对任意两 split 计算输入区间交集、标签区间交集和最近时间距离。提供 purge_gap=window_size-1 的严格版本及按事件 horizon 设定的 gap。

## 实验设计
先对七数据集输出 overlap matrix、跨 split 共享原始 timestamp 比例、标签分布和每段时间范围。比较原 split、purged chronological split、rolling-origin split；在同一模型/seed 下报告 macro-F1、per-class F1、样本量变化。

## 消融与统计
purge gap 取 0、window_size/2、window_size-1、业务 horizon；按时间块 bootstrap 比较配对差值。报告置信区间，不将高度重叠窗口视为独立样本。

## 预期收益与风险
不承诺提升 F1；可能使分数下降但更可信。purge 过大可能减少训练样本；必须把数据量损失与指标变化一起报告。

## 成本、优先级与失败判据
成本 S，P0，所有方向前置。若无跨 split 重叠则保留审计报告并将 purge 作为敏感性分析；若重叠显著，冻结新 manifest 并重跑后续对照。

## 下一步
提交审计 JSON/CSV 到 artifacts，不提交原始数据；在 README 记录最终 split 口径和 hash。

## undefined
undefined

## undefined
undefined

## 相关参考
- TimeCAP (AAAI 2025): https://arxiv.org/abs/2502.11418
- PatchTST (ICLR 2023): https://openreview.net/forum?id=Jbdc0vTOcol
- TimesNet (ICLR 2023): https://openreview.net/forum?id=ju_Uqw384Oq
- MOMENT (2024): https://arxiv.org/abs/2402.03885
- UniTS (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/file/fe248e22b241ae5a9adf11493c8c12bc-Paper-Conference.pdf
- In-context Time Series Predictor (ICLR 2025): https://proceedings.iclr.cc/paper_files/paper/2025/hash/c699878945bbc2380ea9f421337bea93-Abstract-Conference.html
- TS-RAG (NeurIPS 2025): https://proceedings.neurips.cc/paper_files/paper/2025/hash/eed25c037bc08afcbefab6f7a6b700e0-Abstract-Conference.html

> 引用论文提供方法动机，不代表其结论可直接迁移到 TimeCAP_1。所有预期收益均为待验证假设。
