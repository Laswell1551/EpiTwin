# EpiTwin

[![CI](https://github.com/Laswell1551/EpiTwin/actions/workflows/ci.yml/badge.svg)](https://github.com/Laswell1551/EpiTwin/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

EpiTwin-SR is a research artifact for structural response eligibility in
closed-loop network management. Given an upstream alarm and a candidate
response, it first binds the runtime response ID, schema/graph versions,
component set, operation fingerprints, and active-baseline fingerprint to a
registered contract. It then applies component-wise or atomic masks over
operator-declared paths from response-affected upstream nodes to action,
future managed state, and loss. A nonconforming proposal or unsupported path
retains the active baseline.

The repository also preserves the fixed acquisition and mismatch-detection
implementations used as upstream experimental inputs. Their valuation and
detection constructions are not part of the EpiTwin-SR authorization API.

This repository is the cleaned public-release tree for the companion IEEE
Transactions on Network and Service Management manuscript. It includes the
controlled simulator, experiment runners, statistical checks, figure
renderers, theory verification, and first-party 5G-LENA and O-RAN integration
code. Common-task adapters are not presented as native reproductions of the
systems that inspired them.

## Release status

Version 0.1.0 is the initial public research release. EpiTwin is licensed
under the Apache License 2.0; see `LICENSE` and `NOTICE`. The canonical source
repository is https://github.com/Laswell1551/EpiTwin.

No third-party source tree is bundled. Only provenance records and first-party
compatibility patches are included; raw PCAPs, local build trees, model
weights, and downloaded datasets are excluded.

## Quick start

Python 3.10 or newer is required. The artifact was validated with Python 3.12.

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements-dev.txt
    python -m pip install --no-deps -e .
    python scripts/run_smoke.py --tests-only

On Linux or macOS, activate with `source .venv/bin/activate`.

The editable install exposes the small, stable `epitwin` API. A registered
vector response can mix telemetry- and controller-originated paths:

```python
from epitwin import (
    ResponseProposal,
    TypedManagementGraph,
    operation_fingerprint,
    register_response_contract,
    route_response_contract,
)

ops = {
    "A1": operation_fingerprint("reserve-query", {"slice": 1}),
    "A2": operation_fingerprint("reserve-query", {"slice": 2}),
    "A3": operation_fingerprint("switch-controller", {"profile": "safe"}),
}
fallback = operation_fingerprint("baseline", {"revision": 7})
graph = TypedManagementGraph(
    version="graph-11",
    node_types={
        "telemetry:kpm": "telemetry", "belief:twin": "belief",
        "controller:mode": "configuration",
        "A1": "action", "A2": "action", "A3": "action",
        "state:q": "state", "state:load": "state",
        "loss:delay": "loss", "loss:sla": "loss",
    },
    edges={
        "telemetry:kpm": ("belief:twin",), "belief:twin": ("A1",),
        "A1": ("state:q",), "state:q": ("loss:delay",),
        "controller:mode": ("A3",), "A3": ("state:load",),
        "state:load": ("loss:sla",),
    },
)
contract = register_response_contract(
    response_id="vector-response",
    schema_version="schema-7",
    graph=graph,
    affected_sources=("telemetry:kpm", "controller:mode"),
    affected_components=("A1", "A2", "A3"),
    operation_fingerprints=ops,
    fallback_fingerprint=fallback,
    atomic=False,
)
proposal = ResponseProposal(
    response_id=contract.response_id,
    schema_version=contract.schema_version,
    graph_version=contract.graph_version,
    affected_components=contract.affected_components,
    operation_fingerprints=ops,
    baseline_fingerprint=fallback,
)
decision = route_response_contract(
    {contract.response_id: contract}, proposal, alarm_active=True
)
assert tuple(decision.component_masks.values()) == (1, 0, 1)
```

Reproduce the nine-case deterministic conformance audit:

    python -m experiments.run_contract_conformance

Reproduce the 200-seed stochastic mixed-component and graph-declaration audit:

    python -m experiments.run_mixed_component_workload

Measure cold registration and cached routing on typed graphs from 1,000 to
25,000 nodes, including a 32-response registry:

    python -m experiments.run_structural_scaling

Both commands write new runs under `results/generated` by default. The frozen
reference outputs used by the manuscript remain under `results/reference`.

Run a small paired management experiment:

    python experiments/run_tnsm_management_baselines.py \
      --smoke --seeds 2 --workers 1 \
      --out artifacts/smoke/management

The command writes raw paired rows, summaries, tests, a manifest, and QA
results. It uses fixed smoke seeds and never overwrites the frozen reference
results under `results/reference`.

## Repository and package boundary

The Git repository is the complete research artifact. A source distribution
contains the auditable scripts, tests, documentation, and small frozen inputs;
the wheel contains only the reusable `src/epitwin` Python package. Run paper
experiments and figure reproduction from a repository checkout rather than
from an installed wheel.

The distribution name is `epitwin-research`, while the import name is
`epitwin`.

## Repository map

- `src/epitwin/`: tested reusable contract and structural-routing API.
- `experiments/`: controlled, packet, slice, RAN, robustness, and figure
  scripts.
- `code/theory/`: executable numerical checks and theorem source.
- `code/network_stack/`: first-party ns-3/5G-LENA scenarios and integration
  launchers.
- `code/oran_xapp/`: offline-tested O-RAN policy core and protocol adapter.
- `code/adapters/`: explicitly scoped common-task adapters.
- `research/preregistrations/`: frozen protocols needed to interpret runs.
- `results/reference/`: small machine-readable outputs retained for audit.
- `data/frozen/`: redistributable frozen inputs used by the released figures.
- `scripts/`: release, reproduction, and smoke-test orchestration.
- `docs/`: data, baseline, artifact, packaging, and reproducibility boundaries.

See `docs/REPRODUCIBILITY.md` for the evidence tiers and exact commands, and
`docs/ARTIFACT_MAP.md` for the claim-to-code-to-result mapping.

## Reproducibility boundary

The controlled smoke suite is platform independent. Native integration has
additional requirements:

- 5G-LENA: ns-3.48, 5G-LENA 5.0, a supported C++ toolchain, and a local ns-3
  checkout supplied through command-line options or environment variables.
- O-RAN: Ubuntu 22.04, Docker Engine with Compose, SCTP, Open5GS, srsRAN, and
  the locked O-RAN SC RIC revision recorded in `code/oran_xapp/UPSTREAM.lock`.
- Learned adapters: optional ML requirements and separately downloaded
  upstream repositories.

Raw network captures and external datasets are deliberately excluded. Their
DOIs, licenses, expected paths, and transformation boundaries are documented
in `docs/DATA.md` and `docs/THIRD_PARTY.md`.

## Citation

Use `CITATION.cff` for software citation metadata. The associated manuscript
is:

J. Lin, S. Yan, and M. Peng, "EpiTwin-SR: Structural Response Eligibility for
Closed-Loop Network Digital Twin Management," manuscript prepared for IEEE
Transactions on Network and Service Management, 2026.

## Contact

- Jiaqi Lin: 2024010132@bupt.cn
- Shi Yan (corresponding author): yanshi01@bupt.edu.cn
- Mugen Peng: pmg@bupt.edu.cn

Please report code issues through the
[public issue tracker](https://github.com/Laswell1551/EpiTwin/issues).
Security-sensitive reports should follow `SECURITY.md`.
