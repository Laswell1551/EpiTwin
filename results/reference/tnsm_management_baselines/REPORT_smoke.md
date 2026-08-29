# TNSM management-baseline experiment

All methods share the same observations, budgets, actions, paired seeds, and world-model equations. Cross-task journal methods are explicit common-task adapters.

## Budget-3 decision regret

| scenario   | method             |     mean |   ci95_low |   ci95_high |
|:-----------|:-------------------|---------:|-----------:|------------:|
| shift      | episync_adaptive   | 1.292342 |   0.995085 |    1.589598 |
| shift      | episync_egate      | 1.307833 |   1.117750 |    1.497915 |
| shift      | episync_voi        | 1.307833 |   1.117750 |    1.497915 |
| shift      | information_gain   | 1.261626 |   1.139701 |    1.383550 |
| shift      | max_twin_deviation | 1.261626 |   1.139701 |    1.383550 |
| shift      | max_uncertainty    | 1.261626 |   1.139701 |    1.383550 |
| shift      | periodic_refresh   | 1.252648 |   1.061019 |    1.444278 |
| shift      | qkl_gate           | 1.307833 |   1.117750 |    1.497915 |
| shift      | round_robin        | 1.266556 |   1.217040 |    1.316071 |
| stationary | episync_adaptive   | 0.982205 |   0.835570 |    1.128839 |
| stationary | episync_egate      | 0.969212 |   0.767355 |    1.171069 |
| stationary | episync_voi        | 0.969212 |   0.767355 |    1.171069 |
| stationary | information_gain   | 1.030719 |   0.925124 |    1.136313 |
| stationary | max_twin_deviation | 1.030719 |   0.925124 |    1.136313 |
| stationary | max_uncertainty    | 1.030719 |   0.925124 |    1.136313 |
| stationary | periodic_refresh   | 0.972238 |   0.766794 |    1.177681 |
| stationary | qkl_gate           | 0.969212 |   0.767355 |    1.171069 |
| stationary | round_robin        | 1.016615 |   0.910362 |    1.122868 |

## QA

```json
{
  "status": "pass",
  "smoke": true,
  "rows": 162,
  "expected_rows": 162,
  "cells": 54,
  "seeds_per_cell": [
    3
  ],
  "nan_primary_metrics": 0,
  "methods": [
    "round_robin",
    "max_twin_deviation",
    "information_gain",
    "max_uncertainty",
    "episync_voi",
    "periodic_refresh",
    "episync_adaptive",
    "qkl_gate",
    "episync_egate"
  ],
  "errors": []
}
```
