# Structural-routing extension protocol

Date fixed: 2026-09-01, before the reference runs described below.

This protocol adds two direct EpiTwin-SR evaluations requested during the
manuscript's internal review.  It does not alter the frozen acquisition,
detector, or 1,200-run structural-confirmation studies.

## Stochastic mixed-component workload

The workload is a two-service queue driven by common-random-number Poisson
arrivals.  A fixed shift occurs after 20 of 120 slots.  The three-component
candidate response contains:

- `A1`: increase service capacity for queue 1; its registered path reaches the
  weighted queue-loss node;
- `A2`: emit a read-only diagnostic; it has no registered state-to-loss path;
- `A3`: increase service capacity for queue 2; its registered path reaches the
  weighted queue-loss node.

The four fixed routes are the active baseline, alarm-only execution
`(1,1,1)`, decomposable EpiTwin-SR, and atomic EpiTwin-SR.  The alarm becomes
active at the fixed shift time.  We run 200 paired seeds beginning at
26090100.  The primary checks are:

1. decomposable and atomic masks are `(1,0,1)` and `(0,0,0)`;
2. decomposable EpiTwin-SR is pathwise identical in downstream loss to the
   alarm-only route because `A2` has no state/loss effect;
3. atomic EpiTwin-SR is pathwise identical to the baseline;
4. decomposable routing executes no unsupported `A2` operation, whereas the
   alarm-only route executes one in every post-shift slot; and
5. the paired post-shift loss difference between the baseline and
   decomposable route is reported with a Student-t 95% confidence interval.

This is a mechanism/capability experiment.  It is not used to claim that the
candidate response is generally optimal.

### Graph-declaration diagnostic extension

After the base routing QA passed, and before executing these diagnostic
variants, we fixed two graph perturbations without changing any workload,
seed, action, or metric.  `missing_A3` deletes the declared edge from `A3` to
queue 2 even though the simulator retains the operation's physical effect;
the router should therefore false-abstain on `A3`.  `spurious_A2` adds a
declared path from `A2` to loss even though the simulator retains `A2` as a
read-only diagnostic; the router should therefore admit an unsupported
operation.  These variants quantify the two contract-governance failure modes
and are reported as diagnostics, not as confirmatory performance tests.

## Contract-registration and routing microbenchmark

Typed chain-and-fanout graphs contain 1,000, 5,000, 10,000, or 25,000 nodes
and 1, 8, or 32 affected action components.  Every component has a typed path.
For each cell, graph construction is excluded; five cold contract
registrations and 5,000 cached runtime routes are timed.  A separate registry
contains 32 responses, each with eight components, on a 10,000-node graph;
three complete registrations and 5,000 cached routes are timed.

The output reports graph nodes/edges, component count, registration median and
95th percentile, and cached-route median and 95th percentile.  Timing is a
single-workstation microbenchmark and supports only an implementation-overhead
claim.  Correct masks and complete cell coverage are mandatory QA conditions;
no latency threshold is a pass/fail criterion.
