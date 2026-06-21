# TimeCAP 的 TTA/VLM 论文笔记

这份笔记总结已下载的 TTA/VLM 论文，并说明它们如何服务于 TimeCAP 多模态时间序列架构。TDA 只作为 baseline，不作为新方案的融合组件或设计依据。

## 已下载论文

- `batclip_bimodal_online_tta_clip_iccv2025.pdf`
  - BATCLIP 提出面向 CLIP 的双模态在线测试时适应方法。它在调整视觉侧表征的同时，加强由伪标签生成的图像类原型与文本特征之间的对齐。它主要适合作为双模态对齐的参考，但对 TimeCAP 来说不如 DPE 直接。

- `visual_quality_paradox_mllm_arxiv2506.15645.pdf`
  - 这篇论文指出，人类感知上的更高视觉质量并不总能提升 MLLM 表现。其 VQ-TTT 模块通过 LoRA 和可学习频率调制来适配图像输入。对 TimeCAP 可迁移的部分是“自适应频率/质量调制”思想，而不是图像专用流程本身。

- `everything_to_the_synthetic_sda_cvpr2025.pdf`
  - 这篇论文通过扩散模型构建共享 synthetic domain，使源模型和目标数据对齐到同一个合成域。思想上有启发性，但若要安全地用于 TimeCAP，需要先有可信的时间序列或事件生成机制。

- `dual_prototype_evolving_vlm_neurips2024.pdf`
  - DPE 在测试时维护并演化两套模态原型，每个模态一套，并通过可学习残差进行对齐。这很自然地映射到 TimeCAP：一套通用时间序列原型，加一套 evidence/event/summary 原型。

- `lora_ttt_vlm_icml2025.pdf`
  - LoRA-TTT 在测试时只更新低秩 adapter 参数，并使用熵最小化和 masked reconstruction 目标。它是 TimeCAP TTT 最直接的升级路径，因为当前代码已经有轻量 adapter 和 masked reconstruction 风格的自监督信号。

- `noisy_tta_vlm_iclr2025.pdf`
  - 这篇论文研究测试时适应中的 noisy/OOD 样本，并表明未过滤的样本会损害适应过程。它给 TimeCAP 的核心启发是：在任何测试时更新之前都应加入 reliability gate。

- `ttrv_test_time_rl_vlm_arxiv2510.06783.pdf`
  - TTRV 使用测试时无标签数据构造奖励信号，例如频率奖励和多样性控制，从而进行测试时强化学习。它更适合作为长期研究方向，因为相比 adapter/prototype 更新，它更重，也更难稳定复现。

## 最适合 TimeCAP 的三篇

1. **LoRA-TTT**
   - 在 TimeCAP 的时间序列 encoder、evidence encoder、fusion gate 或最终 projection 路径中加入低秩 adapter。
   - 测试时适应阶段冻结 base model，只更新 LoRA 参数。
   - 使用现有无监督信号，例如熵、masked reconstruction 和一致性约束。

2. **Dual Prototype Evolving**
   - 为通用时间序列 embedding 和 evidence/event/summary embedding 分别维护类别级 EMA 原型。
   - 只用高置信且可靠的样本更新原型。
   - 加入跨模态原型一致性，使结构化时间序列分支和证据分支在表征空间中保持一致。

3. **Noisy TTA**
   - 在 LoRA 更新、原型更新或 modality-gate 更新之前加入 reliability gate。
   - 拒绝或降低低置信、跨模态冲突、证据异常或可能 OOD 的样本权重。
   - 这样可以避免在线适应被错误伪标签、噪声证据或不可靠的 LLM/event 信号污染。

## 融合约束

不要在新融合设计中使用 TDA cache、TDA logits、TDA retrieval 或 TDA confidence。TDA 只保留为 baseline。
