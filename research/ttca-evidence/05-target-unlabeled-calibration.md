# 05. Target-side Unlabeled Calibration：目标流无标签尺度校准

- 优先级：P1；成本：M；状态：提案，未运行
- 依据：Weather SF 和 Healthcare Mortality 的 realized call rate 远高于 nominal budget；source uncertainty 阈值跨 target 尺度漂移。

## 问题

source calibration 阈值迁移到 target 后，名义预算不再对应实际调用率。直接用 target 全量 quantile/top-k 是 transductive，违反 streaming 约束。需要只依赖历史无标签前缀的在线尺度估计。

## 方法假设

target uncertainty 的局部尺度可由过去样本无标签分布逐渐估计；通过在线分位数或 conformal-style calibration，可让调用率在可控范围内自适应，而不预读未来。

候选：P² online quantile、滑动窗口 quantile、robust median/MAD normalization、source-target EMA scale ratio。第一个阶段只更新 uncertainty score 尺度，不使用预测正确性标签。

## 实现

新增 online_uncertainty_calibrator.py，维护过去 entropy/margin 的 quantile sketch；第 t 个样本使用 t-1 前缀计算阈值。冷启动采用 source threshold，达到最小历史长度后平滑过渡。增加严格时间戳排序测试。

## 实验

对照固定 source threshold、target top-k（仅 replay）、online median/MAD、online quantile、source-target EMA scale adaptation。重点看 Weather SF、Healthcare Mortality，同时报告全部七任务。

## 指标

realized call rate、budget deviation、Macro-F1、correct/harmful switch、阈值轨迹、冷启动性能、漂移恢复时间。按不同前缀长度评估。

## 风险与失败判据

若 target shift 是真实类别/难度变化而非单纯尺度漂移，在线归一化可能错误放大调用；用离线标签只作最终审计。若 call rate 稳定但 harmful adoption 上升，不算成功。

## 成功标准

减少 nominal-realized call rate 差距，同时不增加 harmful adoption；严格不使用未来 target 样本。
