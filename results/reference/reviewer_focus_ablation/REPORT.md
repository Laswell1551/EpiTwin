# Reviewer-focus ablation

Date: 2026-07-21

This package is a sensitivity and limitation audit. It does not replace the locked confirmatory gate experiment and no variant is promoted based on these results alone.

## Gate sensitivity under controlled shift

| variant                    | scenario   |   budget |   seeds |   decision_regret |   regret_ci95_low |   regret_ci95_high |   alarm_rate |   median_detection_delay |   mean_gate_fraction |
|:---------------------------|:-----------|---------:|--------:|------------------:|------------------:|-------------------:|-------------:|-------------------------:|---------------------:|
| grid_dense                 | shift      |        2 |      20 |          1.679348 |          1.653206 |           1.705490 |     0.550000 |               386.000000 |             0.152056 |
| grid_dense                 | shift      |        3 |      20 |          1.240241 |          1.219592 |           1.260890 |     0.800000 |               291.000000 |             0.248056 |
| grid_dense                 | shift      |        4 |      20 |          0.939682 |          0.925624 |           0.953740 |     0.950000 |               253.000000 |             0.332361 |
| grid_sparse                | shift      |        2 |      20 |          1.683177 |          1.656727 |           1.709627 |     0.550000 |               388.000000 |             0.139167 |
| grid_sparse                | shift      |        3 |      20 |          1.242912 |          1.223362 |           1.262463 |     0.750000 |               275.000000 |             0.229972 |
| grid_sparse                | shift      |        4 |      20 |          0.940596 |          0.925788 |           0.955404 |     0.950000 |               283.000000 |             0.327528 |
| horizon_2x                 | shift      |        2 |      20 |          1.681341 |          1.653987 |           1.708694 |     0.550000 |               395.000000 |             0.132694 |
| horizon_2x                 | shift      |        3 |      20 |          1.239777 |          1.222938 |           1.256616 |     0.750000 |               317.000000 |             0.235056 |
| horizon_2x                 | shift      |        4 |      20 |          0.937975 |          0.923528 |           0.952422 |     0.900000 |               239.000000 |             0.325000 |
| horizon_4x                 | shift      |        2 |      20 |          1.686646 |          1.659654 |           1.713637 |     0.450000 |               425.000000 |             0.105944 |
| horizon_4x                 | shift      |        3 |      20 |          1.238392 |          1.217326 |           1.259458 |     0.750000 |               344.000000 |             0.217250 |
| horizon_4x                 | shift      |        4 |      20 |          0.941813 |          0.925703 |           0.957924 |     0.850000 |               354.000000 |             0.276611 |
| locked                     | shift      |        2 |      20 |          1.677279 |          1.650789 |           1.703769 |     0.550000 |               386.000000 |             0.153472 |
| locked                     | shift      |        3 |      20 |          1.237918 |          1.217566 |           1.258270 |     0.800000 |               255.500000 |             0.259278 |
| locked                     | shift      |        4 |      20 |          0.940769 |          0.925323 |           0.956215 |     0.950000 |               253.000000 |             0.338889 |
| response_inflated_boundary | shift      |        2 |      20 |          1.710713 |          1.679981 |           1.741445 |     0.550000 |               386.000000 |             0.153472 |
| response_inflated_boundary | shift      |        3 |      20 |          1.277967 |          1.252430 |           1.303505 |     0.800000 |               255.500000 |             0.259278 |
| response_inflated_boundary | shift      |        4 |      20 |          0.980576 |          0.961459 |           0.999693 |     0.950000 |               253.000000 |             0.338889 |
| response_information_gain  | shift      |        2 |      20 |          1.677279 |          1.650789 |           1.703769 |     0.550000 |               386.000000 |             0.153472 |
| response_information_gain  | shift      |        3 |      20 |          1.237918 |          1.217566 |           1.258270 |     0.800000 |               255.500000 |             0.259278 |
| response_information_gain  | shift      |        4 |      20 |          0.940769 |          0.925323 |           0.956215 |     0.950000 |               253.000000 |             0.338889 |

## Paired sensitivity against the locked gate

| variant                    | scenario   |   budget |   candidate_minus_locked |   ci95_low |   ci95_high |   p_two_sided |
|:---------------------------|:-----------|---------:|-------------------------:|-----------:|------------:|--------------:|
| grid_sparse                | stationary |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| grid_sparse                | stationary |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| grid_sparse                | stationary |        4 |                 0.001347 |  -0.001472 |    0.004166 |      0.329877 |
| grid_sparse                | shift      |        2 |                 0.005898 |  -0.004799 |    0.016594 |      0.262795 |
| grid_sparse                | shift      |        3 |                 0.004994 |  -0.005566 |    0.015554 |      0.334691 |
| grid_sparse                | shift      |        4 |                -0.000173 |  -0.003755 |    0.003409 |      0.920435 |
| grid_dense                 | stationary |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| grid_dense                 | stationary |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| grid_dense                 | stationary |        4 |                 0.001105 |  -0.001208 |    0.003418 |      0.329877 |
| grid_dense                 | shift      |        2 |                 0.002069 |  -0.003320 |    0.007458 |      0.431625 |
| grid_dense                 | shift      |        3 |                 0.002322 |  -0.004528 |    0.009172 |      0.486584 |
| grid_dense                 | shift      |        4 |                -0.001087 |  -0.006610 |    0.004436 |      0.685009 |
| horizon_2x                 | stationary |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| horizon_2x                 | stationary |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| horizon_2x                 | stationary |        4 |                 0.000898 |  -0.000453 |    0.002249 |      0.180129 |
| horizon_2x                 | shift      |        2 |                 0.004061 |  -0.005444 |    0.013567 |      0.382342 |
| horizon_2x                 | shift      |        3 |                 0.001859 |  -0.007903 |    0.011621 |      0.694697 |
| horizon_2x                 | shift      |        4 |                -0.002794 |  -0.009647 |    0.004058 |      0.403991 |
| horizon_4x                 | stationary |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| horizon_4x                 | stationary |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| horizon_4x                 | stationary |        4 |                -0.000320 |  -0.003906 |    0.003266 |      0.853845 |
| horizon_4x                 | shift      |        2 |                 0.009367 |  -0.002465 |    0.021198 |      0.113937 |
| horizon_4x                 | shift      |        3 |                 0.000473 |  -0.010732 |    0.011679 |      0.930455 |
| horizon_4x                 | shift      |        4 |                 0.001044 |  -0.007099 |    0.009187 |      0.791302 |
| response_information_gain  | stationary |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_information_gain  | stationary |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_information_gain  | stationary |        4 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_information_gain  | shift      |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_information_gain  | shift      |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_information_gain  | shift      |        4 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_inflated_boundary | stationary |        2 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_inflated_boundary | stationary |        3 |                 0.000000 |   0.000000 |    0.000000 |    nan        |
| response_inflated_boundary | stationary |        4 |                 0.003064 |  -0.001779 |    0.007906 |      0.201198 |
| response_inflated_boundary | shift      |        2 |                 0.033434 |   0.015941 |    0.050927 |      0.000766 |
| response_inflated_boundary | shift      |        3 |                 0.040049 |   0.018130 |    0.061968 |      0.001145 |
| response_inflated_boundary | shift      |        4 |                 0.039807 |   0.024066 |    0.055547 |      0.000041 |

## Diagonal closed form versus correlated KG

|   correlation |   instances |   query_agreement |   absolute_kg_gap |   absolute_gap_ci95_low |   absolute_gap_ci95_high |   relative_kg_gap |   relative_gap_ci95_low |   relative_gap_ci95_high |   max_identity_error |
|--------------:|------------:|------------------:|------------------:|------------------------:|-------------------------:|------------------:|------------------------:|-------------------------:|---------------------:|
|      0.000000 |  800.000000 |          1.000000 |          0.000000 |                0.000000 |                 0.000000 |          0.000000 |                0.000000 |                 0.000000 |             0.000000 |
|      0.300000 |  800.000000 |          0.922500 |          0.000731 |                0.000501 |                 0.000960 |          0.005882 |                0.003944 |                 0.007820 |           nan        |
|      0.600000 |  800.000000 |          0.841250 |          0.002711 |                0.002057 |                 0.003365 |          0.015752 |                0.012237 |                 0.019268 |           nan        |

## Runtime

|   entities | method                   |   repeats |   mean_ms |    p95_ms |
|-----------:|:-------------------------|----------:|----------:|----------:|
|         12 | closed_form_diagonal     |        30 |  0.104940 |  0.118500 |
|         12 | quadrature_correlated_kg |        30 |  0.300620 |  0.507730 |
|         48 | closed_form_diagonal     |        30 |  0.206337 |  0.341040 |
|         48 | quadrature_correlated_kg |        30 |  1.176237 |  1.715235 |
|         96 | closed_form_diagonal     |        30 |  0.446207 |  0.702640 |
|         96 | quadrature_correlated_kg |        30 |  3.962850 |  6.455000 |
|        192 | closed_form_diagonal     |        12 |  0.953375 |  1.355445 |
|        192 | quadrature_correlated_kg |        12 | 12.246408 | 13.192380 |

## Null robustness of the Gaussian e-process

| scenario                      |   replicates |   alarms |   complete_run_alarm_rate |   binomial_ci95_low |   binomial_ci95_high |   median_alarm_observation |   nominal_union_bound |
|:------------------------------|-------------:|---------:|--------------------------:|--------------------:|---------------------:|---------------------------:|----------------------:|
| iid_gaussian                  |         2000 |        2 |                  0.001000 |            0.000121 |             0.003608 |                 501.500000 |              0.050000 |
| correlated_full_whitening     |         2000 |        5 |                  0.002500 |            0.000812 |             0.005824 |                 319.000000 |              0.050000 |
| correlated_diagonal_whitening |         2000 |      122 |                  0.061000 |            0.050911 |             0.072398 |                 305.500000 |              0.050000 |
| student_t5                    |         2000 |     1074 |                  0.537000 |            0.514856 |             0.559035 |                 246.000000 |              0.050000 |
| one_percent_bursts            |         2000 |     1672 |                  0.836000 |            0.819032 |             0.851976 |                 182.500000 |              0.050000 |
| ar1_time_correlation          |         2000 |      144 |                  0.072000 |            0.061055 |             0.084218 |                 317.000000 |              0.050000 |

## QA

```json
{
  "status": "pass",
  "gate_rows": 840,
  "expected_gate_rows": 840,
  "gate_cells": 42,
  "seeds_per_gate_cell": [
    20
  ],
  "kg_instances": 2400,
  "rho_zero_max_identity_error": 0.0,
  "null_replicates_per_scenario": 2000,
  "nan_gate_regret": 0,
  "errors": []
}
```
