# HyGRAM results summary

Total scored (condition x question x seed) rows: 250

## Main table (maps to paper Table 4)

| Condition | Accuracy (%) | ±95% CI | Hallucination (%) | F1 | Latency (ms) |
|---|---|---|---|---|---|
| no_memory | 0 | 0.0 | 0 | 0.0033 | 0.0 |
| vector_only | 26.0 | 12.16 | 4.0 | 0.1165 | 8.75 |
| graph_only | 6.0 | 6.58 | 2.0 | 0.0498 | 1037.42 |
| hygram | 8.0 | 7.52 | 2.0 | 0.0937 | 1046.84 |
| hygram_no_temporal | 8.0 | 7.52 | 0 | 0.0938 | 1018.04 |

## Per-category accuracy (%) (maps to Table 4 sub-columns)

| Condition | multi_hop | open_domain | single_hop | temporal |
|---|---|---|---|---|
| no_memory | 0 | 0 | 0 | 0 |
| vector_only | 38.1 | 16.67 | 0 | 19.05 |
| graph_only | 4.76 | 33.33 | 0 | 0 |
| hygram | 9.52 | 0 | 50.0 | 4.76 |
| hygram_no_temporal | 9.52 | 0 | 50.0 | 4.76 |

_Paste these numbers into the paper. Do not edit by hand beyond rounding; report ±95% CI over seeds._