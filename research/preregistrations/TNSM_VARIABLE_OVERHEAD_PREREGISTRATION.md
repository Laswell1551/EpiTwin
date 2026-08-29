# TNSM Variable-Overhead Telemetry Preregistration

Date locked: 2026-07-24  
Stage: second comparison tranche

## Question

Under a trace-driven packet-queue management task, how do deterministic time-threshold and periodic telemetry policies trade management quality for reporting overhead relative to full-budget acquisition policies?

This experiment tests objective-level common-task adapters. It does not claim to reproduce TT-INT, AIDITA, their complete protocols, learning stacks, or testbeds.

## Workload

- Public 6G-PATH RAN trace drives exogenous arrival and radio-service opportunities.
- Counterfactual queue dynamics make scheduling actions affect later queues and delay.
- Scenarios: `nominal` and `load_interference_shift`.
- Four UEs; two scheduled UEs per slot; maximum two telemetry bundles per slot.
- Horizon: 2,000 slots; burn-in: 200 slots.

## Locked methods

Full-capacity common-task policies:

- `round_robin`: oldest active telemetry bundle first;
- `max_uncertainty`;
- `efe_proxy`;
- `voi_only`;
- `episync_egate`.

TT-INT-style deterministic time-threshold adapters:

- `ttint_tau2`, `ttint_tau4`, `ttint_tau8`, `ttint_tau12`;
- an active UE becomes report-eligible when its report age reaches the named threshold;
- at most two eligible UEs report in a slot, with oldest-first tie breaking.

AIDITA-style fixed update-timing adapters:

- `periodic_2`, `periodic_4`, `periodic_8`, `periodic_16`, `periodic_32`;
- at each named interval, at most two active UEs report, oldest first;
- no report is sent between refresh slots.

## Seeds and execution

- Paired seeds: `12,500,000--12,500,019` for `nominal`.
- Paired seeds: `12,510,000--12,510,019` for `load_interference_shift`.
- Expected full rows: 2 scenarios × 14 methods × 20 seeds = 560.
- Smoke results are diagnostic only and are not used for claims.

## Metrics

Primary management metrics:

- decision regret;
- mean and p95 packet delay;
- head-delay SLA-violation fraction;
- drop rate.

Primary overhead metrics:

- telemetry reports per measured slot;
- telemetry bytes per measured slot.

The byte metric uses a locked common accounting value of 64 bytes per telemetry bundle. It is a protocol-neutral payload-accounting assumption, not a wire capture or an O-RAN E2 byte measurement.

Secondary metrics: exact scheduling-action agreement, mean queued packets, and goodput.

## Statistics and Pareto analysis

- Report seed-level means and paired 95% Student-t intervals.
- Compare each baseline against `episync_egate` with two-sided paired t-tests.
- Apply Holm correction over the complete declared test family.
- Mark an operating point Pareto-efficient only if no other observed method has both no higher report rate and no higher decision regret, with at least one strict inequality.
- Do not interpolate operating points in the primary report.

## Integrity gates

1. Exactly 560 full-run rows and 28 method/scenario cells.
2. Each cell contains the same 20 paired seeds.
3. No missing or non-finite primary management or overhead metric.
4. TT-INT and periodic adapters may send fewer than two reports per slot; fixed-capacity policies must send two whenever two active UEs exist.
5. Report counts are accumulated only after burn-in.
6. Adapter labels and the 64-byte accounting boundary remain visible in all reports, tables, figures, and manuscript text.

## Interpretation gates

- A lower-report method is not declared better from regret alone; management and overhead must be read jointly.
- A full-capacity method is not declared efficient if another observed point weakly improves both report rate and regret.
- Queue or SLA degradation at aggressive thresholds is reported as a failure boundary, not hidden as an uninteresting parameter setting.
- This experiment supports emulator-level management evidence only. It cannot support a native TT-INT, AIDITA, E2-wire-overhead, or O-RAN deployment claim.