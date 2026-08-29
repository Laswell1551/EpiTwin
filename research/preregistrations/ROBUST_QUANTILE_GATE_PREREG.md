# EpiSync-Q robust quantile-gate preregistration

Date locked: 2026-07-21  
Target: IEEE INFOCOM 2027  
Status: locked before opening EpiSync-Q stress-test results

## Question

Can the Gaussian NIS likelihood-ratio gate be replaced by an anytime-valid
gate whose formal null permits heavy-tailed and temporally dependent telemetry,
without hiding the conditional-calibration assumption or sacrificing all
change-detection power?

## Locked method

For a predictably selected bundle and a pre-observation anomaly score `D_n`,
the null supplies thresholds `q_{n,j}` satisfying

`P(D_n > q_{n,j} | F_{n-1}, I_n) <= p_j`.

The locked tail grid is `p = (0.20, 0.10, 0.05, 0.02)`. For each feasible
`theta = multiplier * p < 1`, the multiplier grid is `(1.5, 2.0, 4.0)` and the
one-step e-factor is the Bernoulli likelihood ratio between `theta` and `p`.
The process mixes equally over tail levels, alternatives, and all change
points in the declared monitoring horizon. The alarm is absorbing.

No Gaussian likelihood ratio is mixed into EpiSync-Q: doing so would destroy
the robust-null guarantee when that component is misspecified.

## Locked stress protocol

- Prefix observations: 200.
- Monitoring observations: 600.
- Bundle dimension: 3.
- Complete null runs: 2,000 per scenario.
- Shift runs: 500 per scenario.
- Shift time: monitoring observation 300.
- Shift: multiply the null innovation scale by 1.5 after the change.
- Alarm level: `alpha = 0.05` for EpiSync-Q and the Gaussian comparator.
- Seeds begin at 12,100,000 and are disjoint across cells.

Correctly specified conditional-threshold scenarios:

1. IID Gaussian;
2. correlated Gaussian with full whitening;
3. standardized Student-t5;
4. standardized Student-t3;
5. centered standardized log-normal;
6. one-percent common variance bursts;
7. AR(1), coefficient 0.55, using the conditional innovation;
8. GARCH(1,1), using the conditional scale.

Declared misspecification controls:

- AR(1) residuals without conditioning on the previous observation;
- Student-t5 residuals evaluated with Gaussian thresholds.

These controls delimit the theorem and are not counted as robust-null cells.

## Promotion gates

- G1 integrity: all declared cells, repetitions, and observations are present;
  no NaN/negative e-values and the Bernoulli e-factor expectation identity is
  verified numerically.
- G2 robust null: in every correctly specified EpiSync-Q null cell, the upper
  95% binomial confidence endpoint is at most 5%.
- G3 repair: under Student-t5, Student-t3, bursts, AR(1)-conditioned, and GARCH,
  EpiSync-Q must reduce complete-run false alarms by at least 80% relative to
  the existing Gaussian gate in at least four of five cells.
- G4 power: under the locked 1.5x post-change scale, EpiSync-Q must alarm in at
  least 60% of runs in at least six of eight correctly specified scenarios.
- G5 delay: among cells satisfying G4, median post-change delay must be at most
  200 observations in at least five cells.
- G6 controlled-regret integration: a later paired controlled-loop experiment
  must show that EpiSync-Q is not worse than pure VoI under stationarity and
  improves it under at least two shifted budgets. This gate is not evaluated
  by the present stress package.

Failure of G2 blocks every robustness claim. Passing G1--G5 alone does not
promote EpiSync-Q into the manuscript; G6 is mandatory.

## Reporting rule

All negative and misspecified-null results are retained. Thresholds, grids,
seeds, and promotion rules are not changed after results are opened.

