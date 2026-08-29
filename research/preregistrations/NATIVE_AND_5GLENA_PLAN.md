# Locked Native-Baseline and 5G-LENA Evidence Plan

Date locked: 2026-07-20  
Target: IEEE INFOCOM  
Status: native reproduction PASS; 5G-LENA pilot execution/integrity PASS;
superiority gate FAIL; final seeds unopened

## Claims under test

1. A recent, official goal-oriented communication/control baseline can be
   reproduced on its native task before any EpiSync adaptation is reported.
2. EpiSync-E's telemetry decisions remain useful when query, response,
   actuation, and task packets traverse a standard 5G NR protocol stack.
3. Any gain is measured jointly in task utility, network delay/loss, telemetry
   cost, and controller runtime; a detector alarm alone is not a success.

## Native baseline: Age-Aware Remote MDP

### Source lock

- Paper: *Sampling to Achieve the Goal: An Age-Aware Remote Markov Decision
  Process*, IEEE ITW 2024.
- Official repository:
  `https://github.com/AiminLi-Hi/Age-Aware-Remote-MDP`
- Locked revision: `5ac287edfd7c755948fcae7f4b7cf45cb6460d3d`
- Native entry point: unmodified `FPBI/FPBI_Main.m`.
- Runtime: GNU Octave 11.3.0, used as a MATLAB-compatible executor.

### Reproduction gate

- Match the official default instance at \(p=0.5\).
- Compare FPBI average cost for optimal, AoI-optimal, and zero-wait policies.
- Compare exported action and waiting policies.
- Compare analytic and policy-implied AoI.
- Numeric cost tolerance: \(10^{-8}\).
- Policy tolerance: exact.
- Any upstream indexing inconsistency must be isolated and disclosed rather
  than silently “fixed” in the native column.

### Common-task rule

Native numbers remain in a separate table.  Any multi-source EpiSync adapter
is labeled **Age-Aware objective adaptation**, receives the same observations,
telemetry bytes, and delay process as other methods, and is not called an
official FPBI reproduction.

## Standard network stack

### Version lock

- ns-3: 3.48, revision `d2add90b452d600cfb4859baed8e9ea633519447`
- 5G-LENA NR: 5.0, revision `47a3adc263f773556eaadac5a5341458dbc61c47`
- Build: CMake through MSYS2/MinGW64 on Windows.
- This release is selected because NR 5.0 explicitly adds Windows builds and
  is the official 5G-LENA release paired with ns-3.48.

### Closed-loop task

- One gNB, 12 UEs, one remote controller, EPC, and end-to-end IPv4/UDP.
- 3GPP UMi channel; TDD NR; 4 GHz carrier; 20 MHz bandwidth.
- Each UE receives Markov-modulated tasks with a finite deadline and maintains
  a local queue.
- A controller epoch is 20 ms.  Query requests travel downlink; KPM-like
  queue/deadline reports travel uplink; grants travel downlink; admitted task
  packets travel uplink through the NR stack.
- A grant changes the UE queue and therefore future state.  Packet delivery,
  delay, and loss are recorded from the actual simulated protocol path.
- Telemetry payload accounts for request, report, and representation bytes.

### Methods

1. EpiSync-E (anytime-gated analytic decision value).
2. Pure analytic decision VoI.
3. Permanent reserve-one EpiSync.
4. Round robin.
5. AoI/freshness.
6. Maximum uncertainty.
7. EFE proxy.
8. Full-state oracle (upper reference; not included in multiplicity family).

An Age-Aware freshness/control adaptation may be added only after the native
FPBI reproduction passes and must be labeled non-native on this task.

### Workloads

| Workload | Arrival process | Channel/control change | Purpose |
| --- | --- | --- | --- |
| nominal | stationary Markov-modulated | stationary | stationary cost and false exploration |
| load shift | arrival intensity +35% halfway | none | actionable queue mismatch |
| radio shift | unchanged arrivals | selected UEs move to weaker geometry halfway | telemetry/radio mismatch |
| mixed shift | load +35% and weaker radio | halfway | hardest closed-loop condition |

Development starts with nominal and mixed shift.  The other two workloads are
opened only after the implementation and metric gates pass.

### Budgets and seeds

- Query budgets: \(B\in\{2,3,4\}\); action capacity: top two grants per epoch.
- Development/smoke seeds: 10,100,000--10,100,019.
- Pilot seeds: 10,150,000--10,150,004.
- Final seeds: 10,200,000--10,200,019.
- Final seeds remain unopened until topology, payload sizes, workload
  constants, metrics, and statistical families are frozen.

### Endpoints

Primary:

- deadline-weighted task regret relative to a full-state oracle;
- deadline-miss rate;
- completed task goodput.

Network and cost:

- mean and p95 query RTT;
- mean and p95 grant-to-task completion latency;
- packet loss;
- telemetry bytes and task bytes;
- controller selection latency.

Mechanism:

- detector alarm rate/time;
- post-alarm exploration fraction;
- action agreement with the full-state oracle;
- query overlap with oracle-valued telemetry.

### Statistics

- Twenty paired final seeds per declared condition.
- Two-sided paired 95% confidence intervals.
- Holm correction over non-oracle baselines within each workload/budget
  family.
- Positive results require a task endpoint and may not be inferred from
  telemetry MSE or detector alarms alone.

### Execution gates

1. Official `cttc-nr-demo` builds and runs.
2. Custom application exchanges query/report/grant/task packets end to end.
3. Full-state oracle has zero acquisition uncertainty and no worse task regret
   than an information-limited policy on the deterministic smoke fixture.
4. Equal seeds produce equal exogenous arrivals, mobility, and channel
   streams across methods.
5. Byte accounting reconciles application records with FlowMonitor.
6. A five-seed pilot runs without missing rows before final seeds are opened.

### Stop and honesty conditions

- If 5G-LENA cannot be built on the current platform, report the exact
  toolchain blocker and do not relabel the Python packet emulator as ns-3.
- If EpiSync-E loses the preregistered primary endpoint, retain the result and
  narrow the claim.
- No workload constant, threshold, or final statistical family is changed
  after final seeds are opened.

## Execution record (2026-07-20)

- Official native FPBI cross-execution: **PASS**.
- Official `cttc-nr-demo` build/run: **PASS**.
- Custom query/report/grant/task closed loop: **PASS**.
- FlowMonitor/application packet reconciliation: **PASS**.
- Five-seed, 80-run corrected pilot: **PASS** for execution and integrity.
- EpiSync-E favorable Holm-significant task comparison: **none**.
- Gate alarms in corrected pilot: `0/10` EpiSync runs.
- Confirmatory/final seeds: **not opened**.

See `research/NATIVE_AND_5GLENA_FINDINGS.md`.
