# 10. Asymmetric Precipitation Decision：面向降雨预警的非对称决策

- 优先级：P0；成本：M；状态：提案，未运行
- 依据：站点预测报告 Macro-F1 从 58.43% 升至 63.55%，但三城漏报由 20 增至 48。

## 问题

Macro-F1 改善与业务预警质量并不等价。漏报可能比误报成本更高；新站点方案的漏报增加，说明当前分类器或阈值选择没有显式优化预警代价。

## 假设

基于独立 calibration period 估计的非对称损失阈值，配合分时段概率融合，可降低漏报，同时控制误报，而不必追求单一 F1 最大化。

## 方法

定义成本矩阵 C(FN)>C(FP)，在校准集上选取满足 recall/POD 下限的阈值；比较：
1. Macro-F1 optimal threshold
2. Recall-constrained threshold
3. Cost-sensitive logistic objective
4. Day-level / six-hour ensemble with reliability weighting
5. Selective warning：低置信时输出 watch/uncertain 而非强制二分类

业务代价比例先由用户/领域专家确认，不允许从 test 上反推。

## 实现

扩展 timecap_agent_station_fusion.py、timecap_agent_station_experiment.py、timecap_station_agent.py。新增 metrics 输出 POD/Recall、FAR、CSI、Brier、PR-AUC、FN/FP counts 和 cost-weighted utility。按站点分别保存阈值与校准曲线。

## 实验

同一站点、同一时间 split、同一封存预测对照原 v1、当前 station agent、cost-sensitive、recall-constrained、selective warning。保留三城各自结果及七任务合并结果。

## 风险与失败判据

若漏报下降但误报暴涨，报告 Pareto frontier，不宣称全面优越。样本量小的站点阈值不稳定，需 hierarchical shrinkage 或默认回退原 v1。

## 成功标准

在预先确定的业务 recall 下限下减少漏报，且误报/成本仍在可接受范围；Macro-F1 作为辅助指标。
