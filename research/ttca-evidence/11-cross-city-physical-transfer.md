# 11. Cross-city Physical Transfer：跨城市物理结构迁移

- 优先级：P2；成本：M-L；状态：提案，未运行
- 依据：architecture_transfer.py、city_transfer_inputs.py、city_transfer_reader.py 与站点预测代码。

## 问题

天气站点样本具有空间差异，逐城独立训练容易受样本量限制。简单共享模型又可能混淆物理变量语义和城市气候差异。现有代码已探索外部城市输入和 wind-conditioned spatial encoder，但仍需更系统的 leave-one-city-out 评估。

## 假设

共享物理表征 + 城市条件适配器 + 少量校准样本，能够比独立站点模型更好地迁移到未见城市。

## 方法

- 统一变量语义、单位、坐标、时区和缺失 mask。
- 用 wind direction/speed、pressure、humidity、temperature 构建物理空间特征。
- 共享 backbone，加入 city embedding 或 low-rank adapter。
- leave-one-city-out：目标城市训练阶段完全不可见；只允许独立 calibration subset 做阈值校准。
- 比较 source-only zero-shot、few-shot calibration、domain adapter、physical graph message passing。

## 实现

扩展 cross_city_event_train.py、architecture_transfer.py、wind_field_reader.py；新增 city split manifest 与 feature schema validator。物理通道角度变量采用 circular encoding，避免 359° 与 1° 被当成远距离。

## 实验

训练城市组合逐一留出；同样本日期与同样 forecast vintage 对齐。外部城市评估必须使用 issue time 合法的预报数据。至少 5 seeds，报告不同城市方差。

## 指标

Macro-F1、POD、FAR、CSI、Brier、城市间最差表现、calibration gap、few-shot sample efficiency。

## 风险

外部城市数据源可能与原城市数据分布或发布时间不同；不能把同一天气系统的相邻站点随机拆分造成泄漏。若只在单城市有效，定位为 local adapter 而非普适 transfer。

## 成功标准

留出城市上优于 source-only baseline，且最差城市表现不因平均分提升而恶化。
