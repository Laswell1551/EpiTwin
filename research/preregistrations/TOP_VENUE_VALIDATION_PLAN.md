# Top-venue validation plan

Plan date: 2026-07-19  
Target: evidence sufficient for an IEEE INFOCOM claim, without inventing or
mislabeling native reproductions.

## Claim-to-evidence matrix

| ID | Candidate claim | Required evidence | Mandatory baselines | Failure rule |
| --- | --- | --- | --- | --- |
| C1 | Shared-budget acquisition improves downstream control per byte | matched multi-source finite-state and continuous control tasks | JSAC pull/pragmatic policy, GoT, push--pull/GoE, UoI, AoI/AoII, oracle | reject if EpiSync is Pareto-dominated in reward/regret versus transmissions |
| C2 | Expected loss magnitude matters beyond decision-change probability | paired flip-only and expected-loss policies across margins/costs | decision flip, GoT/UoI objective controls | reject if advantage disappears after cost and margin matching |
| C3 | Exploration is useful only under mismatch | stationary, abrupt, gradual, recurring, and wrong-uncertainty shifts | pure VoI, fixed reserve, validated sequential detector | remove exploration contribution if held-out shifts do not support it |
| C4 | The method remains useful with network impairments | packet loss, 0/1/2/4-slot delay, compression, burst budget, correlated sources | push--pull/GoE, UoI-erasure, AoI/AoII | restrict claim if mean or tail latency is worse at matched utility |
| C5 | Online overhead is practical | runtime/memory scaling and radio-stack or xApp evidence | all runnable policies | no deployment claim without radio-stack/HIL evidence |

## Evidence suite

### P0: native-task reproduction

1. Run the official Age-Aware Remote MDP FPBI and Bisec-MRVI implementation.
2. Reproduce the paper's ordering among optimal, AoI-optimal, and zero-wait
   policies over random-delay probability.
3. Port only if MATLAB/Octave is unavailable; validate the port against every
   intermediate transition/value function on small states.
4. Report native cost and average age. This is a reproduction check, not an
   EpiSync win.

### P1: finite-state pragmatic-control benchmark

Information structure follows the recent JSAC/TCOM papers:

- a finite-state controlled Markov process;
- a controller with a belief from the last received state and action history;
- a costly pull before each control action;
- zero-delay/lossless as the base condition, then loss and delay;
- single-process mode for prior-art alignment;
- multi-source mode with one shared query budget for the EpiSync gap.

Methods:

| Method | Label | Required implementation check |
| --- | --- | --- |
| JSAC pull MPI | faithful reimplementation | Bellman/policy equations and published reward-channel-use frontier |
| GoT JESP or exact brute force on small state spaces | faithful reimplementation | exact enumeration on the smallest published setting |
| push--pull effect-aware CMDP | faithful reimplementation | threshold/lookup policy and native qualitative ordering |
| UoI policy | faithful objective/task reimplementation | threshold monotonicity and limiting cases |
| EpiSync | proposed | same transition/reward model and communication opportunities |
| AoI, AoII, zero-wait, random, no-update, full-observation | anchors | analytic limiting cases |

Primary metrics: discounted control cost, control regret, channel use,
reward-per-transmission, and Pareto hypervolume. Secondary metrics: action
agreement, belief error, mean/95th-percentile age, selection runtime.

### P2: multi-entity continuous benchmark

- \(K\in\{12,24,48,96\}\), \(m/K\in\{0.1,0.25,0.5\}\).
- Budgets \(B\in\{0,1,2,4,8\}\).
- Equal and log-normal byte/energy costs.
- Independent and block-correlated beliefs.
- Stationary, abrupt, gradual, recurring, and action-dependent shift.
- Delay \(0/1/2/4\), loss \(0/0.1/0.2/0.3\), compression at 1/2/4 bits.
- At least 20 paired test seeds after validation choices are frozen.

Methods must include objective-level GoT, GoE, UoI, AoII, EFE, twin-deviation,
information gain, pure VoI, EpiSync, random, and oracle. Results must clearly
mark that GoT/GoE/UoI are adaptations on this task.

### P3: systems validation

Minimum acceptable package:

- public real-RAN trace replay;
- counterfactual trace-driven packet queues;
- ns-3/5G-LENA or an O-RAN xApp/HIL loop;
- end-to-end telemetry bytes, control utility, mean and p95/p99 delay, packet
  loss, goodput, CPU time, and memory.

The current first two items are complete; radio-stack/HIL remains open.

## Statistical protocol

- Freeze train/validation/test splits and all hyperparameter ranges first.
- Equal validation budgets for learned methods.
- Twenty or more paired test seeds for stochastic comparisons.
- Paired bootstrap 95% CIs and paired permutation/Wilcoxon tests.
- Holm correction within each predeclared claim family.
- Report effect sizes and Pareto frontiers, not only p-values.
- Include negative results and baseline failures.

## Immediate implementation order

1. Native Age-Aware Remote MDP reproduction/port.
2. JSAC pull-MPI finite-state implementation and paper-frontier check.
3. Multi-source shared-budget extension with EpiSync.
4. GoT and UoI task-level implementations.
5. Push--pull/GoE and loss/delay robustness.
6. Integrate verified results into the manuscript.

## Acceptance gate

“Latest-baseline complete” requires:

- at least one native reproduction;
- at least two faithful network-side reimplementations from 2024--2025
  JSAC/TCOM/ITW work;
- all public-code AFA baselines that can be configured fairly;
- a direct multi-source shared-budget comparison;
- a network-impairment suite and a radio-stack/HIL result;
- no unqualified SOTA claim while any required row is missing.
