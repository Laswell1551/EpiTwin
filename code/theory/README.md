# Theory workstream

The main technical note is `decision_centric_sync_theory.tex`.
It compiles to an eight-page PDF with no undefined references or overfull
boxes.

Proved in the current draft:

- an exact support-function certificate for any finite action set;
- a necessary-and-sufficient top-\(m\) decision-equivalence condition;
- an exact closed-form worst-case regret for top-\(m\) under a score box;
- a radius-only regret bound;
- an exact correlated ellipsoidal certificate;
- high-probability and expected-regret consequences of calibrated coverage;
- nonnegative Bayesian telemetry value;
- a total-variation model-mismatch penalty.

`verify_theory.py` exhaustively/numerically checks the closed forms on random
small instances. The current verification run passed 1,000 box-certificate
trials, 500 ellipsoid support-function trials, and 1,000 discrete Bayesian-VoI
trials. These checks detect implementation and algebra errors; they do not
replace the analytic proofs.

Explicitly open:

- an adaptive-greedy approximation ratio;
- a multi-step bound for action-conditioned dynamics;
- a cumulative-regret bound coupling change-detection delay to exploratory
  telemetry.

## Prior-art boundary

The targeted literature audit in
`../research/literature-search-20260718-theory-certificate/` shows that
support-function reformulations, box/ellipsoid robust regret, and
coverage-to-risk arguments are established tools. They must be presented as
foundational lemmas, not as the paper's headline novelty. Decision-aware
prediction sets are also an active 2025--2026 area. The strongest available
theory opportunity is therefore a dynamic result that jointly accounts for
action-conditioned state evolution, change-detection delay, exploratory
telemetry expenditure, and cumulative downstream decision regret.

The file is a self-contained internal theory module, not yet the final
INFOCOM-formatted manuscript section. The final paper should move proof detail
to the appendix and retain the support-function theorem, the relevant
top-\(m\)/ellipsoidal corollary, and the shift-risk decomposition in the main
body.

## Calibrated terminal critic module

`calibrated_terminal_critic.tex` is a separate three-page note for the
CalEpi-R follow-up. It proves:

- a deterministic \(2\gamma\varepsilon\) transfer from uniform critic error to
  one-step acquisition suboptimality;
- a nonuniform upper-cost acquisition bound;
- snapshot-level one-sided split-conformal coverage over the complete
  candidate set;
- a high-probability selected relative-cost certificate; and
- a certified safe-switch condition relative to an arbitrary fallback query.

`verify_calibrated_critic.py` checked the deterministic and safe-switch
inequalities on 100,000 random finite candidate problems. The confirmatory
experiment did not show a performance gain over EpiSync, so this module is
retained as a diagnostic/theory result rather than presented as evidence of
closed-loop SOTA.
