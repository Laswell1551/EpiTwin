# EpiTwin 5G-LENA closed loop

This directory contains the system-level evidence path locked in
research/preregistrations/NATIVE_AND_5GLENA_PLAN.md.

The executable uses ns-3.48 and 5G-LENA 5.0. A remote controller exchanges
query, report, and grant UDP packets with UEs through the simulated gNB/EPC
path. Granted UEs then transmit deadline-constrained task packets over the
same path. Hidden queue state is read only after each decision to calculate
instrumentation-only full-state oracle regret.

The implementation includes:

- EpiTwin, value-of-information, reserve, freshness, uncertainty, EFE,
  round-robin, and instrumentation-only oracle policies;
- nominal, load-shift, radio-shift, and mixed workloads;
- 20 ms controller epochs, configurable report budget, and two grants;
- task delivery, deadline, RTT, loss, overhead, regret, gate, timeout, and
  reserve metrics;
- an epoch trace exposing every query and grant decision for audit.

## Build and smoke test

Supply local paths explicitly; no developer path is embedded in the release.

    .\code\network_stack\build_5glena.ps1 \
      -Ns3Root C:\path\to\ns-3.48 \
      -ToolchainBin C:\path\to\toolchain\bin

    .\code\network_stack\run_5glena_smoke.ps1 \
      -Ns3Root C:\path\to\ns-3.48 \
      -ToolchainBin C:\path\to\toolchain\bin

The equivalent Python campaign launcher accepts --ns3-root, --ns3-python,
--toolchain-bin, and --out-root. Environment alternatives are
EPITWIN_NS3_ROOT, EPITWIN_NS3_PYTHON, and EPITWIN_TOOLCHAIN_BIN.

The build script copies the experiment into the ns-3 scratch directory and
records exact repository commits. Generated artifacts live under
results/generated/5glena_closed_loop by default and are not hand edited.

## Evidence status

Passing a smoke test establishes executable path integrity only. It is not a
state-of-the-art claim. The queue-only five-seed pilot showed no alarms or
advantage. The later joint-observability development route did not pass its
locked task endpoint gate; unopened confirmatory seeds must remain unopened.
