# tri modal contrastive alignment：时间-文本-标签三模态对比对齐

- 优先级：P3；工程成本：M-L
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
当前融合主要拼接时间与文本表示；没有显式约束同一样本跨模态一致，也没有强化同类样本的判别结构。005 的摘要质量是该实验前提。

## 假设与创新
跨模态 InfoNCE 与 supervised contrastive objective 可增强语义一致和类别间隔，但摘要错误可能导致错误对齐。

## 实现方案
在分类 CE 外增加 L=CE+λ1·InfoNCE(z_time,z_text)+λ2·SupCon(z_fused,y)。采用 projection head、temperature τ；同一样本为正对，batch 内不同样本为候选负对。对相同标签的跨样本关系单独用 SupCon，避免把同类都当负样本。

## 实验设计
比较 CE、CE+跨模态 InfoNCE、CE+SupCon、三者联合；λ∈{0.01,0.05,0.1}、τ∈{0.05,0.1,0.2}。

## 消融与统计
去掉 noisy summaries、加入 modality dropout、按类别频率采样；报告 macro-F1、embedding retrieval accuracy、类间/类内距离。5 seeds。

## 预期收益与风险
可能改善表示对齐与少数类边界；风险是伪负样本、类别不平衡、错误摘要强化错误语义。

## 成本、优先级与失败判据
成本 M-L，P3，依赖 005、007。若对齐指标变好但 F1 不变/下降，说明表征相似性并非任务充分统计量，不应仅凭可视化宣称成功。

## 下一步
先对 Weather 或 Finance 单域小规模试验，再扩展七数据集。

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
