# TNSM Multi-Slice Service-Assurance Preregistration

Date locked: 2026-07-24  
Stage: third comparison tranche

## Research question

Can decision-aware telemetry acquisition improve multi-slice SLA assurance and
resource efficiency when every telemetry-limited method uses the same resource
action space and the same physical-capacity constraint?

This is a trace-driven counterfactual emulator. PCLANSA and PRORL names denote
objective-level common-task adapters. The experiment is not a native
reproduction of either paper and is not an O-RAN deployment.

## Workload

- Four slices: eMBB, uRLLC, mMTC, and VoIP-like stable traffic.
- Public 6G-PATH measurements drive common arrival and radio-efficiency
  factors.
- Controller actions allocate integer resource units to the four slices under
  a shared capacity of 100 units.
- Queue/backlog dynamics are endogenous: current allocation changes later
  backlog and SLA outcomes.
- Scenarios: nominal and joint load/radio shift.
- Telemetry budgets: one and two slice-KPM bundles per slot.
- Horizon: 1,600 slots; burn-in: 200 slots.

## Locked methods

Sanity and diagnostic controls:

- `equal_quota`: fixed 25-unit allocation per slice, no runtime telemetry;
- `static_peak`: fixed configured peak allocation, no runtime telemetry;
- `full_state_oracle`: all four current KPM bundles and true-state allocation;
  diagnostic only.

Recent TNSM management adapters:

- `reactive_kpi_full`: all four current KPM bundles, KPI-triggered resource
  scaling without a forecast;
- `pclansa_full`: all four KPM bundles, per-slice one-step forecast, KPI
  violation check, utilization threshold, spare-resource factor, and shared
  capacity validation;
- `pclansa_budgeted`: the same action logic, but only the budgeted slices with
  highest predicted KPI-violation risk are refreshed;
- `prorl_mpc`: one-step, prediction-driven multi-objective allocation that
  trades SLA shortfall, allocated resources, and action changes.

Telemetry-selection policies using the common forecast allocator:

- `round_robin`;
- `max_uncertainty`;
- `voi_only`;
- `episync_egate`.

## Fairness boundary

- All non-static, non-oracle methods use the same physical capacity, resource
  granularity, observation noise, slice state, and action timing.
- `round_robin`, `max_uncertainty`, `voi_only`, `pclansa_budgeted`,
  `prorl_mpc`, and `episync_egate` use the declared telemetry budget.
- Full-KPM methods use four reports per slot and are not described as
  byte-matched.
- Static methods use zero runtime reports and remain visible on the
  utility-overhead frontier.
- The common bundle accounting is 64 bytes per slice-KPM report. It is not an
  E2 wire capture.

## Paired execution

- Nominal seeds: `12,600,000--12,600,019`.
- Shift seeds: `12,610,000--12,610,019`.
- Expected rows: 2 scenarios × 2 budget labels × 11 methods × 20 seeds = 880.
- Static/full/oracle methods are repeated under both budget labels to preserve
  pairing, but duplicate operating points must be collapsed in Pareto figures.

## Primary endpoints

- SLA-weighted decision regret relative to the full-state oracle action;
- aggregate SLA-violation fraction;
- per-slice SLA-violation fraction for eMBB, uRLLC, mMTC, and VoIP;
- aggregate and per-slice resource waste fraction;
- aggregate and per-slice dropped-work fraction;
- mean allocated resource units;
- resource-scaling actions per slot;
- telemetry reports and accounted bytes per slot.

Secondary endpoints:

- mean backlog;
- served-work fraction;
- E-gate alarm time and active-response fraction.

## Statistics

- Report seed-level values and means with paired 95% Student-t intervals.
- Pair each method with `episync_egate` within scenario and budget.
- Apply Holm correction over the complete declared primary test family.
- Report empirical Pareto efficiency jointly over SLA-weighted regret,
  resource waste, and telemetry reports; do not interpolate the primary
  frontier.

## Integrity gates

1. Exactly 880 rows, 44 method/scenario/budget cells, and 20 seeds per cell.
2. No missing or non-finite primary endpoint.
3. Allocations are non-negative integers and never exceed 100 total units.
4. Paired methods receive identical exogenous arrivals, efficiencies, and
   observation-noise arrays for a given seed/scenario.
5. Runtime report counts match the declared zero, budgeted, or full-KPM
   boundary.
6. Per-slice violation totals reconcile with the aggregate weighted endpoint;
   buffer overflow is itself an SLA violation even when dropped work reduces
   the subsequent backlog.
7. Adapter and non-deployment labels remain in reports, figures, and tables.

## Interpretation gates

- EpiSync-E is not claimed superior unless it improves a declared SLA or
  regret endpoint without using more reports than its comparator.
- If PCLANSA-full wins with four reports but the budgeted adapter loses, the
  result is reported as an observability cost, not hidden.
- If RR or uncertainty matches/beats EpiSync-E, the simple-baseline failure is
  retained and the journal method must be revised.
- A reduction in resource waste accompanied by more SLA violations is a
  trade-off, not an improvement.
- No emulator result can satisfy the native O-RAN gates in
  `research/ORAN_XAPP_PREREG.md`.
