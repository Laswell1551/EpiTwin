# TNSM management-baseline experiment

All methods share the same observations, budgets, actions, paired seeds, and world-model equations. Cross-task journal methods are explicit common-task adapters.

## Budget-3 decision regret

| scenario   | method             |     mean |   ci95_low |   ci95_high |
|:-----------|:-------------------|---------:|-----------:|------------:|
| shift      | episync_adaptive   | 1.277810 |   1.245943 |    1.309678 |
| shift      | episync_egate      | 1.241521 |   1.216448 |    1.266594 |
| shift      | episync_voi        | 1.287479 |   1.256095 |    1.318862 |
| shift      | information_gain   | 1.226414 |   1.206265 |    1.246562 |
| shift      | max_twin_deviation | 1.226414 |   1.206265 |    1.246562 |
| shift      | max_uncertainty    | 1.226414 |   1.206265 |    1.246562 |
| shift      | periodic_refresh   | 1.279101 |   1.251107 |    1.307095 |
| shift      | qkl_gate           | 1.287479 |   1.256095 |    1.318862 |
| shift      | round_robin        | 1.219512 |   1.203156 |    1.235868 |
| stationary | episync_adaptive   | 0.987602 |   0.966534 |    1.008670 |
| stationary | episync_egate      | 0.985707 |   0.967623 |    1.003791 |
| stationary | episync_voi        | 0.985707 |   0.967623 |    1.003791 |
| stationary | information_gain   | 1.006297 |   0.987765 |    1.024828 |
| stationary | max_twin_deviation | 1.006297 |   0.987765 |    1.024828 |
| stationary | max_uncertainty    | 1.006297 |   0.987765 |    1.024828 |
| stationary | periodic_refresh   | 0.983352 |   0.965191 |    1.001513 |
| stationary | qkl_gate           | 0.985707 |   0.967623 |    1.003791 |
| stationary | round_robin        | 1.007453 |   0.992930 |    1.021976 |

## QA

```json
{
  "status": "pass",
  "smoke": false,
  "rows": 1080,
  "expected_rows": 1080,
  "cells": 54,
  "seeds_per_cell": [
    20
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
