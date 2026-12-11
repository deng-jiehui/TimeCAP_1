# class imbalance cost sensitive：类别不平衡与 Cost-sensitive Objective

- 优先级：P0；工程成本：S
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
仓库主评测包含 macro-F1；Weather/Healthcare 为二分类、Finance 为三分类，各数据集类别频率可能不均衡。accuracy 或固定阈值可能掩盖少数类召回不足。

## 假设与创新
适度的 class weighting / focal objective 与 validation threshold 能改善 macro-F1，但过度补偿会损害多数类精度。

## 实现方案
统计 train/validation/test class counts；只基于 train 计算权重。比较 weighted CE、effective-number class-balanced CE、focal loss；对二分类另做阈值选择。所有权重配置写入 YAML。

## 实验设计
基线 CE；加权 CE；focal γ∈{1,2}；class-balanced β∈{0.9,0.99,0.999}。固定 split、训练轮次、优化器与早停。

## 消融与统计
报告 macro-F1、per-class precision/recall/F1、balanced accuracy、混淆矩阵；5 seeds。检查 calibration 与阈值是否恶化。

## 预期收益与风险
低成本改善少数类指标的候选方向；风险是小类过拟合、概率失准和训练不稳定。

## 成本、优先级与失败判据
成本 S，P0，依赖 001。若 macro-F1 未稳定改善或多数类性能大幅下降，回退 CE 或降低 class weight。

## 下一步
将最稳健的 loss 作为 003/007/009 的统一训练基线，避免每个方向自行选择 loss。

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
