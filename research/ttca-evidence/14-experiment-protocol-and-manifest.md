# 14. 实验协议：Point-in-Time、流式无窥视与成本审计

- 优先级：P0；成本：S-M；状态：提案，未运行
- 依据：strict_ttca_protocol.py、TTCA_DIRECTION_DIAGNOSTICS.md 中 A1-A4/B1-B4 已知缺陷。

## 必须先解决的协议缺口

1. source calibration 目前读取 source datasets test labels，是 released LLM predictions coverage 限制下的 diagnostic compromise。
2. strict dev tuner 已存在，但现有 dev LLM predictions coverage 几乎为零，不能据此声称已锁定严格超参数。
3. 旧 target top-k 和 full-batch JS guard 属于 transductive replay，不可部署。
4. station agent 必须保留 issue time / valid time / retrieval time 和数据 vintage。
5. 七任务平均数不能掩盖 Finance、Weather SF 或 Healthcare Mortality 的个别退化。

## 实验要求

新增统一 manifest 字段：
- code_sha、config_sha、data_sha、split_manifest_sha
- dataset、sample_ids、time_order、prediction_origin
- model/provider/version、prompt_sha、seed
- source calibration datasets and split names
- target memory policy、window size、warm-up rule
- external evidence issue/valid/retrieval timestamps
- query count、token usage、latency、fallback reason
- whether target labels used for any selection（正式结果必须 false）
- whether future target rows were read（正式 streaming 结果必须 false）

## 验证脚本

新增 audit_no_peeking.py：
- 拒绝 final_test label 出现在 tuner 输入；
- 拒绝 source test labels 进入严格主协议；
- 拒绝 target top-k/full-batch distribution；
- 检查样本顺序与 memory update 顺序；
- 检查外部证据发布时间；
- 检查所有预测 sample_id 与 manifest 一致。

## 统计设计

至少 5 seeds；时间序列用 block bootstrap 或 rolling-origin paired comparison。主结果报告 per-dataset 和 macro-average，不只 pooled。报告置信区间和失败样本分析。

## 成功标准

所有主结果都能从 manifest 重建；target labels 只用于最后 metrics；point-in-time 违规数为 0。
