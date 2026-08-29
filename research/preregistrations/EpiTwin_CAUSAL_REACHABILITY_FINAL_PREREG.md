# EpiTwin-CR Structural Causal-Reachability Confirmatory Protocol

Date locked: 2026-07-26

## Status

This protocol was written after the five-seed development route passed all
seven locked gates and before opening any final seed. The selector, graph
edges, workloads, baselines, metrics, and thresholds are frozen.

## Final seeds

- controlled: 14,200,000--14,200,019;
- RAN throughput opportunity: 14,300,000--14,300,019;
- RAN service urgency: 14,310,000--14,310,019;
- packet nominal: 14,400,000--14,400,019;
- packet load/interference shift: 14,410,000--14,410,019.

No development, switchback, calibrated-critic, actionability, or previous
confirmatory seed is reused.

## Frozen selector and structural witness

- controlled action-to-state edges: 2; route to unchanged EpiSync-E after the
  unchanged mismatch e-process alarms;
- packet action-to-state edges: 1; route to unchanged EpiSync-E after alarm;
- read-only RAN replay action-to-state edges: 0; always retain pure VoI.

The selector reads only the declared transition graph and mismatch state. No
online A/B trial, fitted threshold, latent state, task-result lookup, or future
outcome is used.

## Methods and tasks

Six methods are run under paired inputs: pure VoI, unchanged EpiSync-E,
permanent reserve-one exploration, EFE proxy, round robin, and EpiTwin-CR.

- controlled: stationary/shift x budgets 2/3/4 x 20 seeds;
- RAN: two score definitions x 20 seeds;
- packet: nominal/shift x 20 seeds.

Expected rows: 720 controlled, 240 RAN, and 240 packet (1,200 total).

## Co-primary tests

1. controlled shift, budget 4: pure VoI minus EpiTwin-CR decision regret;
2. packet load/interference shift: pure VoI minus EpiTwin-CR decision regret.

For each co-primary task:

- mean paired relative gain must be at least 2%;
- the paired 95% confidence interval for the absolute regret difference must
  have a strictly positive lower bound;
- the two-sided paired-test p-value must remain below 0.05 after Holm
  correction over the two co-primary tests.

## Confirmatory gates

1. **F1 integrity:** all 1,200 rows exist once; primary metrics are finite;
   paired seeds, budgets, horizons, inputs, and source hashes reconcile.
2. **F2 no-alarm identity:** every controlled EpiTwin-CR run without a mismatch
   alarm is bitwise identical to the same-seed pure-VoI run.
3. **F3 unreachable abstention:** on both RAN objectives, EpiTwin-CR is bitwise
   identical to pure VoI for decision regret, agreement, score MSE, and query
   rate, with no response enabled.
4. **F4 co-primary efficacy:** both co-primary tests satisfy all three locked
   mean, confidence-interval, and Holm requirements.
5. **F5 reachable implementation identity:** controlled and packet EpiTwin-CR
   primary outcomes are bitwise identical to unchanged EpiSync-E.
6. **F6 cross-task safety:** no displayed task has mean regret more than 2%
   above pure VoI; no paired 95% interval is strictly adverse.
7. **F7 witness consistency:** every response-enabled run has a positive
   declared edge count, every zero-edge run abstains, and no violation occurs.

Final promotion requires all seven gates. A failure is reported without
changing seeds, graph edges, response mapping, effect threshold, test family,
or metric.

## Evidence boundary

Even a final pass would establish structural eligibility across the retained
controlled, packet, and exogenous-replay tasks. It would not establish that
reachability is sufficient, that every closed-loop response is beneficial, or
that native multi-UE O-RAN performance improves.

