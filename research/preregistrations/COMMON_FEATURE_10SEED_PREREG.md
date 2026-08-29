# Ten-Seed Common-Feature Extension Pre-registration

Date locked: 2026-07-20  
Target: IEEE INFOCOM  
Status: locked before extension results  
Parent evidence: `baseline_runs/common_feature_comparison/`

## Purpose

The existing learned common-task comparison has five paired training/evaluation
seeds. This extension narrows its confidence intervals and adds byte-matched
comparisons. It does not select a new model, change any hyperparameter, or
create a native-task claim.

## Methods

1. EpiSync-feature: the frozen Ledoit-Wolf Gaussian common-task adapter.
2. SEFA-C1: official ICML 2025 C1 architecture and acquisition rule with the
   already disclosed resource-adapted Monte Carlo counts.
3. SEFA-C9: the stronger official ICML 2025 C9 architecture under the same
   disclosed adaptation.
4. XAI-Rank-GxI: the official ICML 2025 reward-conditioned decision
   Transformer with the frozen WorldSync masked predictor and
   gradient-times-input teacher.

No implementation, training epoch, early-stopping rule, model width, learning
rate, teacher, acquisition budget, or evaluation rule may change in response
to the extension results.

## Seeds and sample sizes

Existing paired seeds:

`8789, 17195, 25601, 34007, 42413`

Fresh extension seeds:

`50819, 59225, 67631, 76037, 84443`

Every completed family must contain exactly these ten seeds. Each run evaluates
a seed-determined, scenario-stratified subset of 256 held-out rows. Training,
validation, and test partitions remain unchanged.

## Fixed endpoints

Feature-count curves use acquired-feature budgets:

`0, 1, 2, 3, 4, 6, 8, 12`.

The primary feature-count endpoint is overall decision regret at 12 acquired
features. Exact action accuracy, action overlap, and transmitted bytes are
secondary endpoints.

Byte-matched regret is obtained within each method/seed/scenario by piecewise
linear interpolation of the observed regret-versus-mean-bytes curve, without
extrapolation. The locked byte targets are:

`128, 256, 320 bytes`.

The primary byte-matched endpoint is overall decision regret at 256 bytes.
The other targets and stationary/shift strata are secondary.

## Statistics

- Pair EpiSync-feature and each learned baseline by seed.
- Report paired baseline-minus-EpiSync mean effects and two-sided 95%
  Student-t confidence intervals.
- Report two-sided paired t-test p-values.
- Apply Holm correction across the three byte targets within each
  baseline/scenario family.
- Retain feature-count analyses for continuity; do not choose a budget after
  inspecting significance.

No SOTA claim follows from this controlled synthetic common task.

## Integrity gates

The extension is reportable only if:

1. all four method families contain exactly the ten registered seeds;
2. every run contains all 24 scenario/budget rows;
3. every run records the frozen decision weights `[1.0, 0.75, 1.3]`;
4. all paired seeds use the same deterministic evaluation-subset rule;
5. no byte target requires extrapolation;
6. all stderr logs are empty or contain only non-fatal environment messages.

If a run fails, rerun only that same seed/configuration. All outcomes are
retained, whether favorable or adverse.

