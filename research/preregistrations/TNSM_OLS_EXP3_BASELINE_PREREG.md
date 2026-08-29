# TNSM OLS/EXP3 common-task baseline preregistration

Date locked: 2026-07-25 (before implementation results)  
Source: Helmy et al., “Slicing for AI: An Online Learning Framework for Network Slicing Supporting AI Services,” IEEE TNSM, 2025, DOI 10.1109/TNSM.2025.3603391.  
Evidence boundary: objective-level common-task adapter, not reproduction of the paper's AI-service model or full decision-space reduction variants.

## Purpose

Add a recent 2025 journal baseline that learns resource allocations online under nonstationary service feedback. The adapter tests whether a generic adversarial online allocator can replace model-based forecasting in the existing four-slice TNSM benchmark.

## Locked adapter

- Method label: `ols_exp3`.
- Allocation action set: every vector `MIN_UNITS + 4*k`, where `k` is a nonnegative four-vector whose entries sum to 19. Thus every action uses exactly the 100-unit capacity and the set has 1540 actions.
- Learner: standard EXP3 over the fixed action set. Initial weights are uniform.
- Exploration rate: `gamma = min(1, sqrt(K*log(K)/((e-1)*H)))`, with `K=1540` and `H` equal to the configured simulation horizon. No tuning by scenario or budget.
- Random stream: NumPy generator seeded with `seed + 99_173`, independent of the paired environment stream.
- Per-slot observable feedback loss, clipped to `[0,1]`:
  `0.55 * weighted_normalized_backlog + 0.30 * weighted_SLA_violation + 0.15 * resource_waste`.
  Backlog is normalized by each slice buffer limit; slice weights are the benchmark's locked SLA weights. Reward is `1-loss` and the selected arm receives the standard importance-weighted EXP3 update.
- EXP3 updates during burn-in and measurement; only post-burn-in metrics enter reported results.

## Telemetry fairness

OLS requires aggregate performance feedback. One 64-byte aggregate feedback bundle is charged every slot. The remaining slice-KPM budget is `max(budget-1,0)` and is spent by round-robin selection, although OLS does not use those KPMs for its allocation. Therefore total charged reports equal the locked budget in every measured slot; no free reward side channel is allowed.

## Locked evaluation

- Same two scenarios, budgets 1 and 2, 20 paired seeds, 1600 slots, 200-slot burn-in, trace drivers, capacity, metrics, and seed base as the completed slice-service benchmark.
- Existing 11 methods remain unchanged; OLS adds 80 runs, making 960 total runs and 48 scenario/budget/method cells.
- Recompute all summaries, Pareto flags, and the full Holm family with OLS included. Do not append isolated p-values to the previous family.
- QA gates: exactly 960 rows; 20 unique paired seeds per cell; finite primary metrics; valid allocations; OLS charged telemetry exactly equals each cell's budget; no existing method changes its deterministic output hash when rerun from the same code except for summary/test files whose comparison family grows.

## Interpretation

A favorable OLS result supports online allocation under nonstationarity, not telemetry-selection superiority. An unfavorable result remains in the table. The name must always be accompanied by “OLS/EXP3 common-task adapter” in prose or caption.