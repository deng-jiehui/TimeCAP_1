| method | call_rate | switch_rate | f1 | delta_vs_best_single | correct_harmful |
| --- | --- | --- | --- | --- | --- |
| Encoder only | 0.0000 | 0.0000 | 0.6217 | -0.0364 |  |
| LLM only | 1.0000 |  | 0.6345 | -0.0236 |  |
| Best single (oracle-selected expert) |  |  | 0.6581 | 0.0000 |  |
| Oracle router upper bound |  |  | 0.7867 | 0.1286 |  |
| TTCA locked 30% call | 0.3031 | 0.0758 | 0.6594 | 0.0013 | 12.71/3.71 |
| TTCA locked 50% call | 0.5024 | 0.1078 | 0.6738 | 0.0157 | 20.14/5.86 |
| TTCA always-call ablation | 1.0000 | 0.1553 | 0.6533 | -0.0048 | 28.71/13.57 |
