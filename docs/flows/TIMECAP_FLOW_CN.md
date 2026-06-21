# TimeCAP 中文流程图

下面这份文档使用仓库内实际代码路径整理了 `TimeCAP` 的中文流程图，并直接嵌入 PNG 大图，方便在 IDE 中缩放查看。

生成脚本：

- [`render_timecap_flow_png.py`](../../render_timecap_flow_png.py)

输出目录：

- [`artifacts/diagrams/`](../../artifacts/diagrams/)

## 1. 总流程图

![TimeCAP 总流程图](../../artifacts/diagrams/timecap_overview_cn.png)

## 2. TimeCAP 核心检索与预测流程

![TimeCAP 核心检索与预测流程](../../artifacts/diagrams/timecap_core_loop_cn.png)

## 3. 天气任务流程图

![TimeCAP 天气任务流程图](../../artifacts/diagrams/timecap_weather_cn.png)

## 4. 关键说明

- `gpt_predict_text` 对应 README 里的 `TimeCP`，它是“只看 summary 的文本预测”。
- `gpt_predict_in-context` 才对应 README 里的 `TimeCAP`，它会先用 encoder 导出的 embedding 做 top-k 检索，再把参考摘要和结果一起拼进 prompt。
- 天气任务在 in-context notebook 里有一个细节：参考样本 outcome 用的是 `rains[_j+1]`，因为目标是预测下一天是否下雨。
- encoder 在 `TimeCAP` 里的作用不是直接替代 GPT-4 做最终预测，而是提供可检索的样本 embedding。

## 5. 相关代码位置

- `README.md`
- `encoder/data_provider/data_factory.py`
- `encoder/data_provider/data_loader.py`
- `encoder/run.py`
- `encoder/exp.py`
- `dataset/weather/gpt_contextualize.ipynb`
- `dataset/weather/gpt_predict_time.ipynb`
- `dataset/weather/gpt_predict_text.ipynb`
- `dataset/weather/gpt_predict_in-context.ipynb`
