| method | deployable | target-label-free selection | nominal budget | realized call_rate | switch_rate | F1 | delta vs best single | correct / harmful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Encoder only | true | true |  | 0.0000 | 0.0000 | 0.6217 | -0.0364 |  |
| LLM only replay | false* | true | 1.00 | 1.0000 |  | 0.6345 | -0.0236 |  |
| Best single expert | false | false |  |  |  | 0.6581 | +0.0000 |  |
| Oracle router upper bound | false | false |  |  |  | 0.7867 | +0.1286 |  |
| Streaming TTCA source-threshold 30% | true | true | 0.30 | 0.3469 | 0.0810 | 0.6728 | +0.0147 | 14.71 / 3.71 |
| Streaming TTCA source-threshold 50% | true | true | 0.50 | 0.5272 | 0.1123 | 0.6655 | +0.0074 | 20.43 / 7.86 |
| Streaming TTCA source-threshold 100% | true | true | 1.00 | 0.9845 | 0.1546 | 0.6537 | -0.0044 | 28.57 / 13.43 |
| Ablation: called conflict adopt 30% | true | true | 0.30 | 0.3469 | 0.1303 | 0.6666 | +0.0085 | 22.00 / 9.14 |
| Ablation: called conflict adopt 50% | true | true | 0.50 | 0.5272 | 0.1919 | 0.6537 | -0.0044 | 30.43 / 18.71 |
| Ablation: called conflict adopt 100% | true | true | 1.00 | 0.9845 | 0.2920 | 0.6352 | -0.0229 | 43.57 / 37.00 |
