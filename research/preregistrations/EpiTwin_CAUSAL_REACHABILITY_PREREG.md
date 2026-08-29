# EpiTwin-CR Structural Causal-Reachability Development Protocol

Date locked: 2026-07-26

## Status

This is a new seed-disjoint development route. It is motivated by, but does
not tune, the stopped EpiTwin-SB switchback route. EpiTwin-SB showed that an
online response audit can cause material harm before conservative evidence is
available.

Novelty remains `needs-search`. The present protocol tests whether structural
causal eligibility is a necessary and useful selector component.

## Locked question

Can a digital twin prevent unsafe alarm responses by enabling exploration only
when the management action affected by telemetry has a causal edge to a future
managed state or service outcome?

## Core insight

Mismatch detectability is observational. Response actionability additionally
requires **actuation reachability**:

`telemetry -> belief -> management action -> future managed state -> loss`.

If the final action-to-state edge is absent, experimenting with a different
telemetry policy cannot reveal a closed-loop treatment effect; it can only
change estimation behavior on an exogenous trajectory. Such tasks must
structurally abstain before any risky audit.

## Locked selector

The unchanged mismatch e-process first decides whether the observation model
is inconsistent. The structural twin graph then supplies an auditable Boolean
witness:

- controlled service task: reachable, because the selected service action
  enters next-state dynamics through two state components;
- packet queue: reachable, because the scheduling action removes packets and
  changes subsequent queue state and delay;
- read-only RAN replay: unreachable, because recorded future KPMs are
  exogenous to the replayed selection action.

After a mismatch alarm:

- reachable graph: use the existing reserve-one EpiSync-E response;
- unreachable graph: retain pure decision VoI.

No empirical threshold, online trial, task-name lookup, latent state, future
outcome, or post-result parameter is used. The witness is derived from the
declared transition graph before the run.

This first implementation tests the necessary structural gate. It does not
claim that reachability alone is sufficient for optimal response selection.

## Fixed seeds and tasks

### Controlled task

- stationary and shift;
- budgets 2, 3, and 4;
- horizon 1,800; burn-in 200;
- seeds 13,200,000--13,200,004.

### RAN replay

- throughput opportunity and service urgency;
- seed bases 13,300,000 and 13,310,000, five seeds each;
- common per-UE/per-slot observation noise across methods.

### Packet queue

- nominal and load/interference shift;
- seed bases 13,400,000 and 13,410,000, five seeds each;
- existing trace, horizon, budget, and queue dynamics frozen.

## Baselines

- pure VoI;
- unchanged mismatch-gated EpiSync-E;
- permanent reserve-one exploration;
- expected-free-energy proxy;
- round robin;
- EpiTwin-CR.

## Primary and diagnostic metrics

- decision regret and post-shift regret where available;
- action agreement, state/score error, delay, goodput, and drop rate;
- mismatch alarm diagnostics;
- declared causal-edge count;
- response-enabled and structural-abstention flags;
- exact identity checks against EpiSync-E in reachable tasks and pure VoI in
  unreachable tasks.

Five-seed intervals and tests are developmental and descriptive.

## Locked gates

1. **G1 integrity:** all planned rows exist once; primary metrics are finite;
   inputs, budgets, horizons, and paired seeds reconcile.
2. **G2 no-alarm identity:** controlled cells with no mismatch alarm are
   bitwise identical to pure VoI.
3. **G3 unreachable abstention:** on both RAN objectives, EpiTwin-CR is bitwise
   identical to pure VoI for all primary outcomes and enables no response.
4. **G4 useful reachable response:** relative to pure VoI, EpiTwin-CR lowers
   mean regret by at least 2% in controlled shift budget 4 and shifted packet.
5. **G5 reachable implementation identity:** in controlled and packet tasks,
   EpiTwin-CR is bitwise identical to unchanged EpiSync-E for primary outcomes.
6. **G6 cross-task safety:** no displayed task has mean regret more than 2%
   above pure VoI.
7. **G7 witness consistency:** every response-enabled run has at least one
   declared action-to-state edge; every zero-edge run abstains; zero witness
   violations occur.

Promotion requires all seven gates. No edge declaration, seed, workload,
threshold, or gate may change after results are opened.

## Execution order

1. witness and routing unit tests;
2. one-seed smoke run;
3. full five-seed development run only if smoke has no implementation or
   structural-safety failure;
4. immutable manifest and findings report;
5. fresh final seeds only after a full development pass.

