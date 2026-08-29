# O-RAN E2/xApp validation preregistration

Date locked: 2026-07-21  
Target: IEEE INFOCOM 2027  
Status: protocol locked before O-RAN campaign results

## System boundary

The target stack is an Ubuntu 22.04 host running srsRAN Project gNB, Open5GS,
the O-RAN SC Near-RT RIC, and a Python EpiSync xApp. Stage 1 uses the official
ZeroMQ RF path; Stage 2, if hardware is available, repeats the smallest locked
cell with an SDR/UE. Stage 1 may be called software-in-the-loop O-RAN, not an
over-the-air deployment.

Every observation and action used for the primary result must traverse E2:

- KPM arrives in `RIC_INDICATION` messages;
- subscription changes use the RIC subscription interface;
- slice quota actions use E2SM-RC Control Style 2;
- successful actions receive `RIC_CONTROL_ACK`;
- E2AP/SCTP PCAP and xApp logs are retained.

No controller side channel may supply fresh KPM to EpiSync. Hidden state is
permitted only after the action for instrumentation-only regret.

## Native task mapping

- Entities: network slices or UE groups, not 20-ms synthetic task grants.
- Observation epoch: 1 s, matching the supported KPM period.
- Telemetry bundle: a declared set of per-UE or per-slice throughput, packet
  drop/success, and transmitted-volume KPMs.
- Action: select the top-m slices for high PRB quota and send the quota vector
  through E2SM-RC.
- Primary loss: SLA-weighted utility gap relative to the full-KPM oracle.
- Budget: actual E2 bytes from subscription, indication, and control messages.

## Workloads

The locked workload family contains eMBB, URLLC-like burst traffic, and sparse
mMTC-style traffic. Each paired seed fixes arrivals and RF conditions across
methods. Shift cells vary both the affected slice and intensity; no single
hand-selected favorable trace is a primary endpoint.

## Baselines

- full-KPM oracle (upper bound, not byte matched);
- equal PRB quota / default control;
- round-robin KPM subscriptions;
- age/staleness priority;
- maximum predictive uncertainty;
- pure decision VoI;
- fixed one-bundle exploration;
- EFE proxy;
- EpiSync-E and, only if promoted, EpiSync-Q.

## Primary metrics

- SLA-weighted decision regret (lower is better);
- deadline-miss rate and fifth-percentile throughput;
- goodput and PRB efficiency;
- E2 bytes/s and RIC Indication/Control counts;
- action latency and alarm-to-beneficial-control delay.

## Promotion gates

- O1 protocol integrity: every primary KPM and action is traceable in E2 PCAP;
  all accepted actions have acknowledgments and packet/accounting checks pass.
- O2 budget fairness: actual E2 bytes differ by at most 2% between byte-matched
  methods in every primary cell.
- O3 sample integrity: at least 20 paired seeds per retained primary cell.
- O4 stationary safety: EpiSync is not significantly worse than pure VoI on
  primary regret or SLA endpoints after Holm correction.
- O5 shifted benefit: EpiSync has lower paired decision regret than pure VoI,
  round robin, and equal quota in at least two independently shifted workload
  families, with 95% CIs excluding zero after Holm correction.
- O6 operational value: at least one native QoS endpoint improves without an
  increase in actual E2 bytes.
- O7 breadth: the conclusion survives at least three shift intensities and two
  affected slices; a single favorable operating point cannot promote.

If O1 or O2 fails, the experiment is not described as O-RAN evidence. If O5
or O6 fails, the negative result is retained and no positive deployment claim
is made.

## Environment dependency

The current Windows host has no active WSL distribution or Docker engine.
Actual RIC/gNB execution therefore requires an Ubuntu host or an explicitly
authorized WSL2/Docker installation. Code scaffolding, trace schemas, policy
logic, and offline tests can proceed before that dependency is resolved.

