# Baseline and adapter boundaries

The repository distinguishes three evidence levels.

## Same-task acquisition policies

Round robin/AoI, maximum uncertainty, information gain, pure expected value of
information, EpiSync-E, top-m knowledge gradient, and related controls share
the same simulator state, observation, action, budget, and paired seeds.

## Objective-level common-task adapters

Periodic refresh, TT-INT-style thresholds, PCLANSA-style service assurance,
PRORL-style predictive allocation, OLS/EXP3, EFE, GO-RA, Quantile+KL, and
several recent synchronization methods are mapped onto the common task. These
experiments test an objective or decision rule under matched conditions.
They are not full reproductions of each paper's training stack, protocol, or
testbed.

## Native or source-faithful integrations

5G-LENA, O-RAN, and explicitly identified upstream ports are kept separate
from common-task adapters. Native feasibility evidence must not be merged
with controlled superiority claims.

Every new baseline should document:

- publication and code source;
- native action and observation spaces;
- exact common-task mapping;
- omitted components;
- telemetry accounting;
- training and evaluation seed separation;
- whether the result is native, source-faithful, adapted, or positioning-only.
