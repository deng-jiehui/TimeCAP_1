| method | call_rate | switch_rate | f1 | delta_vs_best_single | correct_harmful |
| --- | --- | --- | --- | --- | --- |
| Encoder only | 0.0000 | 0.0000 | 0.5838 | -0.0158 |  |
| LLM only | 1.0000 |  | 0.5753 | -0.0243 |  |
| Best single (oracle-selected expert) |  |  | 0.5996 | 0.0000 |  |
| Oracle router upper bound |  |  | 0.7581 | 0.1585 |  |
| TTCA locked 30% call | 0.3019 | 0.0690 | 0.6080 | 0.0085 | 15.71/4.56 |
| TTCA locked 50% call | 0.5011 | 0.1066 | 0.6184 | 0.0188 | 25.46/7.65 |
| TTCA always-call ablation | 1.0000 | 0.1712 | 0.5940 | -0.0056 | 37.97/18.50 |
