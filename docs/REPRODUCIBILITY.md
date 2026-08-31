# Reproducibility guide

The artifact separates fast integrity checks from computational experiments
and native network integrations. Run commands from the repository root.

## Tier 0: environment

Create an isolated Python 3.10+ environment:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements-dev.txt
    python -m pip install --no-deps -e .

Install `requirements-ml.txt` only for the learned SAC, SEFA, AACO, XAI-Rank,
or calibrated-critic routes. On Linux/macOS, use
`source .venv/bin/activate`.

The exact interpreter, platform, and installed package versions can be
recorded with:

    python scripts/collect_environment.py

## Tier 1: deterministic integrity checks

    python scripts/run_smoke.py --tests-only

The paper's direct contract-conformance audit can also be run independently:

    python -m experiments.run_contract_conformance

It writes nine case records plus a manifest to
`results/reference/contract_conformance` by default. Use `--out` for a scratch
rerun when the reference tree should remain untouched.

The direct stochastic mixed-component audit and portable overhead
microbenchmark are:

    python -m experiments.run_mixed_component_workload
    python -m experiments.run_structural_scaling

They write to `results/generated` by default. The first command reproduces
component-wise and atomic identities over 200 paired seeds and includes fixed
missing-edge and spurious-edge diagnostics. The second excludes graph
construction, times cold witness registration and cached decision routing, and
records the interpreter/platform in its manifest. Timing values are
workstation-specific; output masks and cell coverage are the portable QA
conditions.

This command performs:

- byte-code compilation of the public package, tests, scripts, and experiments;
- public-API and frozen-implementation compatibility tests;
- four experiment unit-test modules;
- the O-RAN offline unit-test suite;
- the analytic theory verification; and
- the calibrated-critic numerical verification.

No external dataset, GPU, ns-3 installation, Docker daemon, or network access
is needed. A JSON record is written to
`artifacts/smoke/smoke-report.json`.

## Tier 2: controlled smoke experiment

    python experiments/run_tnsm_management_baselines.py \
      --smoke --seeds 2 --workers 1 \
      --out artifacts/smoke/management

Expected integrity conditions are stored in
`artifacts/smoke/management/qa_smoke.json`: complete paired cells, no missing
primary metrics, and the expected row count.

The one-command equivalent is:

    python scripts/run_smoke.py

## Tier 3: paper-scale Python evidence

The frozen runs use deterministic seed schedules embedded in each runner.
The most important commands are:

    python experiments/run_tnsm_management_baselines.py \
      --seeds 20 --workers 8 \
      --out results/generated/tnsm_management_baselines

    python experiments/run_tnsm_variable_overhead.py \
      --seeds 20 --workers 8 \
      --out results/generated/tnsm_variable_overhead

    python experiments/run_tnsm_slice_service.py \
      --seeds 20 --workers 8 \
      --out results/generated/tnsm_slice_service

    python experiments/run_top_venue_objective_benchmark.py \
      --out results/generated/top_venue_objective_benchmark

    python experiments/run_causal_reachability_confirmatory.py

    python -m experiments.run_mixed_component_workload \
      --out results/generated/mixed_component_workload

    python -m experiments.run_structural_scaling \
      --out results/generated/structural_scaling

The fresh-seed structural-routing runner writes to its frozen default output path
because its preregistered seeds and manifest are part of the test. It requires
the documented RAN inputs for every domain; do not silently drop unavailable
task cells.

Every runner emits raw rows, summaries, confidence intervals or paired tests,
a source/seed manifest, and a machine-readable QA record when implemented by
the original experiment. Generated runs belong under `results/generated`;
`results/reference` is read-only evidence retained from the manuscript build.

## Tier 4: figures

Regenerate and mechanically audit all nine main-paper figures with:

    python scripts/reproduce_figures.py

Use `--out-root` to select a different artifact directory. Add `--skip-qa`
only when Poppler utilities are unavailable; rendering itself still runs.

The Transactions figure scripts are:

- `experiments/render_tnsm_transactions_v5.py`
- `experiments/render_tnsm_fig23_transactions_v5.py`
- `experiments/render_tnsm_variable_overhead_v4.py`
- `experiments/render_tnsm_slice_service_v4.py`
- `experiments/render_tnsm_actionability_structural_v4.py`
- `experiments/render_tnsm_robustness_5glena_v4.py`
- `experiments/qa_tnsm_figures_v5.py`

Use each script's `--help` option before rendering because output-root options
differ. Publication QA requires Pillow and a local PDF rasterizer supplied by
Poppler (`pdftoppm` or `pdftocairo`). Editable PDF and SVG remain the
authoritative outputs; PNG files are previews only.

## Tier 5: 5G-LENA

Requirements: ns-3.48, 5G-LENA 5.0, CMake, Ninja, and a compatible C++
compiler. Paths are not hard-coded in the public release.

Python campaign example:

    python code/network_stack/run_5glena_campaign.py \
      --phase pilot_v2 \
      --ns3-root /path/to/ns-3.48 \
      --ns3-python /path/to/python

PowerShell build and smoke:

    code/network_stack/build_5glena.ps1 \
      -Ns3Root C:\path\to\ns-3.48 \
      -ToolchainBin C:\path\to\msys64\mingw64\bin

    code/network_stack/run_5glena_smoke.ps1 \
      -Ns3Root C:\path\to\ns-3.48 \
      -ToolchainBin C:\path\to\msys64\mingw64\bin

The 12-UE pilot is descriptive over five paired seeds; it is not a
confirmatory native-performance claim.

## Tier 6: O-RAN

The platform-independent policy and reconciliation tests run in Tier 1.
Protocol execution additionally requires Ubuntu 22.04, Docker Compose, SCTP,
srsRAN, Open5GS, tshark, and the locked O-RAN SC RIC revision. Follow
`code/oran_xapp/README.md` and
`research/preregistrations/ORAN_XAPP_PREREG.md`.

Raw PCAP and node logs are intentionally excluded. A run cannot be used as
paper evidence until decoded E2AP fields, xApp events, acknowledgements, and
wire-byte accounting reconcile.

The sanitized phase-0 integrity summary used by Fig. 9(c) is retained at
`results/reference/oran_phase0_integrity/summary.json`. The Transactions-v5
renderer validates its frozen status, single-UE scope, active-window counts,
control-failure count, and termination-window frames before rendering the
deployment-integrity ledger.

## Statistical interpretation

- Reported intervals are those generated by the runners; do not infer values
  from rendered figures.
- Paired tests require identical seed sets and common random numbers.
- Adapter labels describe common-task objectives, not native reproductions.
- Declared reachability is a contract-conditional screening condition, not
  causal discovery or a benefit certificate.
- Operation fingerprints bind canonical descriptors; they do not establish
  semantic equivalence or replace trusted-registry governance.
- Negative and identity results are part of the evidence and must be retained.
