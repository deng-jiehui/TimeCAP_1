# retrieval icl example selection：Retrieval-based ICL 示例选择

- 优先级：P1；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
TimeCAP 使用 in-context examples，但固定/random 示例未必与当前 query 的时序形态、领域 regime 或事件标签分布匹配。ICLR 2025 ICTSP、ICML 2025 ICFT 和 NeurIPS 2025 TS-RAG 均支持检索/相关上下文作为有价值的适应机制。

## 假设与创新
相似历史窗口及其已知事件标签能比随机示例提供更有用的上下文。将示例选择改为 query-conditioned retrieval，训练集是唯一可检索池。

## 实现方案
新增 retrieval 模块；对每个样本用标准化 raw window、现有 encoder embedding 或轻量统计向量建索引（FAISS/NumPy exact）。相似度比较 cosine、DTW（小规模）和统计距离；支持 top-k 与 MMR。索引只从 train 构建，query 不得含未来信息。

## 实验设计
对照 random-k、fixed-k、recent-k、similarity top-k、MMR；k∈{2,4,8}。在七数据集分别测；对 Finance 另按 regime/波动率分层。评估 macro-F1、每类召回、LLM tokens/latency。

## 消融与统计
去掉标签示例、仅相似度、相似度+标签多样性、不同 embedding；至少 5 个随机种子或 query 抽样种子，按时间块配对 bootstrap。

## 预期收益与风险
有望提升 ICL 样例相关性，可能降低无关上下文 token；风险是近邻检索复制标签先验、train/test 时段差异、相似度受尺度影响。

## 成本、优先级与失败判据
成本 M，P1，依赖 001。若 top-k 不优于 random 且差异区间覆盖 0，分析距离度量和 regime；不得用 test 标签优化检索。

## 下一步
先做单模态检索作为基线，再进入 004 双模态排序。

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
