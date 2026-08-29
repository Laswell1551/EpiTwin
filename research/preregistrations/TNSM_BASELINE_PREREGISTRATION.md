# TNSM Management-Baseline Preregistration

Date locked: 2026-07-24
Stage: first comparison tranche

## Purpose

Test whether fixed periodic refresh, one-step drift triggering, or anytime evidence gating changes decision synchronization regret under the existing locked controlled task. This tranche validates baseline integration; it does not promote a new journal method.

## Methods

- round_robin
- max_twin_deviation
- information_gain
- max_uncertainty
- episync_voi
- periodic_refresh: every 60 slots after the calibration prefix, reserve one max-uncertainty query; otherwise pure VoI
- episync_adaptive: one-step innovation trigger
- qkl_gate: existing common-task Quantile+KL adapter
- episync_egate: locked anytime gate

`periodic_refresh` is inspired by the update interval in AIDITA Algorithm 1. It is not a reproduction of AIDITA's GenAI augmentation, incremental model learning, or O-RAN testbed.

## Locked protocol

- Scenarios: stationary, shift.
- Budgets: 2, 3, 4 bundles/slot.
- Horizon: 1,800 slots; burn-in: 200.
- Seeds: 12,400,000--12,400,019, paired across all methods.
- Primary target: EpiSync-E.
- Primary metrics: mean decision regret; post-shift regret.
- Secondary metrics: state MSE, score MSE, exact action agreement, gate/refresh fraction.
- Statistics: paired 95% t intervals and two-sided paired t-tests; Holm correction over the full reported test family.

## Integrity gates

1. Exactly 1,080 rows: 2 scenarios x 3 budgets x 20 seeds x 9 methods.
2. Every method/scenario/budget cell contains all 20 paired seeds.
3. No NaN primary metrics.
4. Same simulator, observations, actions, budgets, and seeds for every method.
5. Adapter labels retained in reports and manuscript.

## Interpretation gates

- No claim from the 3-seed smoke test.
- Periodic refresh is competitive only if its paired CI against pure VoI or EpiSync-E excludes zero on a declared primary metric after multiplicity control.
- A stationary improvement accompanied by a shift loss, or vice versa, is reported as a trade-off.
- Failure of EpiSync-E to beat periodic refresh motivates the journal actionability mechanism; it must not be hidden.
- This tranche cannot support an O-RAN performance claim.