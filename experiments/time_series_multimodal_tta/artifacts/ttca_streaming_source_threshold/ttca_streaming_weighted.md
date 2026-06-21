| method | deployable | target-label-free selection | nominal budget | realized call_rate | switch_rate | F1 | delta vs best single | correct / harmful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Encoder only | true | true |  | 0.0000 | 0.0000 | 0.5838 | -0.0158 |  |
| LLM only replay | false* | true | 1.00 | 1.0000 |  | 0.5753 | -0.0243 |  |
| Best single expert | false | false |  |  |  | 0.5996 | +0.0000 |  |
| Oracle router upper bound | false | false |  |  |  | 0.7581 | +0.1585 |  |
| Streaming TTCA source-threshold 30% | true | true | 0.30 | 0.3345 | 0.0763 | 0.6159 | +0.0163 | 18.33 / 4.89 |
| Streaming TTCA source-threshold 50% | true | true | 0.50 | 0.5107 | 0.1162 | 0.6065 | +0.0069 | 25.97 / 10.70 |
| Streaming TTCA source-threshold 100% | true | true | 1.00 | 0.9860 | 0.1700 | 0.5946 | -0.0050 | 37.76 / 18.29 |
| Ablation: called conflict adopt 30% | true | true | 0.30 | 0.3345 | 0.1324 | 0.6112 | +0.0117 | 26.77 / 11.89 |
| Ablation: called conflict adopt 50% | true | true | 0.50 | 0.5107 | 0.2065 | 0.5952 | -0.0044 | 37.34 / 24.49 |
| Ablation: called conflict adopt 100% | true | true | 1.00 | 0.9860 | 0.3316 | 0.5766 | -0.0230 | 55.72 / 48.40 |
