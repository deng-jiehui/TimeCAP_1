# statistical governance：多种子、Time-block Bootstrap 与实验登记

- 优先级：P0；工程成本：S-M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
仓库已有 reproduction artifacts 和结果后处理脚本，但新实验若缺少统一记录，容易混淆模型版本、split、prompt、API 输出和随机种子。滑窗样本相关性也使普通 IID bootstrap 不可靠。

## 假设与创新
统一 ExperimentManifest 和 block-aware statistics 能减少不可复现与伪提升，降低重复排错成本。

## 实现方案
每个 run 记录 git SHA、config hash、dataset hash、split manifest hash、seed、prompt hash、model/provider/version、temperature、token usage、GPU/CPU、依赖版本、wall-clock、checkpoint path、预测文件 hash。统一输出 JSONL/CSV。

## 实验设计
先对现有一个 baseline 生成 manifest；再对一个模型跑 5 seeds。实现 paired moving-block bootstrap（块长度做敏感性分析）和时间折配对比较。

## 消融与统计
比较普通 IID bootstrap 与 block bootstrap 区间宽度；验证复跑时指标差异是否落在预期随机波动内。

## 预期收益与风险
不直接提分，但让提升可信、减少重复运行和定位成本。风险是元数据采集负担和不同 runner 接口差异。

## 成本、优先级与失败判据
成本 S-M，P0，001 后立即做。若 registry 增加训练侵入性，先用 wrapper/hook 采集，不改模型语义。

## 下一步
将 manifest schema 固化为 experiments 模板，并要求所有后续实验附带 run metadata。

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
