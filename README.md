# EpiTwin

[![CI](https://github.com/Laswell1551/EpiTwin/actions/workflows/ci.yml/badge.svg)](https://github.com/Laswell1551/EpiTwin/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

EpiTwin is a research artifact for decision-centric synchronization in
closed-loop network management. It separates three decisions that are often
conflated:

1. EpiSync ranks telemetry by expected preventable downstream decision loss.
2. EpiSync-E detects persistent model mismatch with an anytime-valid
   innovation e-process.
3. EpiTwin-SR permits the response only when an operator-declared
   telemetry-to-belief-to-action-to-state-to-loss path exists.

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

The editable install exposes the small, stable `epitwin` API. For example:

```python
from epitwin import MixtureEGate, is_structurally_eligible

gate = MixtureEGate(max_observations=100, alpha=0.05)
assert is_structurally_eligible("controlled")
```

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

- `src/epitwin/`: tested reusable gate and structural-routing API.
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

J. Lin, S. Yan, and M. Peng, "EpiTwin: Structurally Eligible Decision-Centric
Synchronization for Closed-Loop Network Management," manuscript prepared for
IEEE Transactions on Network and Service Management, 2026.

## Contact

- Jiaqi Lin: 2024010132@bupt.cn
- Shi Yan (corresponding author): yanshi01@bupt.edu.cn
- Mugen Peng: pmg@bupt.edu.cn

Please report code issues through the
[public issue tracker](https://github.com/Laswell1551/EpiTwin/issues).
Security-sensitive reports should follow `SECURITY.md`.
