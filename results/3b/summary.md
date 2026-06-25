# HyGRAM results — 3B extractor (qwen2.5:3b-instruct)

Public LoCoMo (10 conversations), 30 QA/conversation, 300 questions/condition, single seed.

## Main table
| Condition | Accuracy (%) | ±95% CI | Hallucination (%) | F1 | Latency (ms) |
|---|---|---|---|---|---|
| no_memory | 0 | 0.0 | 0 | 0.020 | 0.0 |
| vector_only | 9.67 | 3.34 | 3.00 | 0.1012 | 8.47 |
| graph_only | 2.33 | 1.71 | 1.67 | 0.0497 | 576.73 |
| hygram | 4.67 | 2.39 | 2.33 | 0.0562 | 570.89 |
| hygram_no_temporal | 4.67 | 2.39 | 2.00 | 0.0555 | 567.79 |

## Per-category accuracy (%)
| Condition | multi_hop | open_domain | single_hop | temporal |
|---|---|---|---|---|
| vector_only | 15.57 | 9.52 | 20.0 | 3.82 |
| graph_only | 3.28 | 4.76 | 20.0 | 0 |
| hygram | 6.56 | 4.76 | 20.0 | 2.29 |
| hygram_no_temporal | 6.56 | 4.76 | 20.0 | 2.29 |

Note: the raw per_question.csv for the 3B run was not retained; the 7B run's per_question.csv is included under results/7b/.
