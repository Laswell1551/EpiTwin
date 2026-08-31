# Changelog

## Unreleased

- Added a typed management-graph registrar that caches
  upstream--action--state--loss witnesses.
- Bound runtime identifiers, schema/graph versions, component sets, operation
  fingerprints, and active-baseline fingerprints to registered contracts.
- Added component-wise and atomic routing with fail-closed reason codes.
- Added a reproducible nine-case contract-conformance and mixed-component audit.
- Added a 200-seed stochastic mixed-component workload with missing- and
  spurious-edge diagnostics.
- Added cold-registration and cached-routing measurements through 25,000 graph
  nodes, 32 action components, and a 32-response registry.

## 0.1.0 — 2026-08-29

- Created a clean release tree separate from the manuscript working directory.
- Added dependency tiers, CI, release audit, citation metadata, and
  reproducibility documentation.
- Retained executable source while excluding caches, generated LaTeX files,
  raw logs, PCAPs, model checkpoints, nested repositories, and external data.
- Made 5G-LENA paths configurable and corrected project-root discovery in
  integration and adapter scripts.
- Released the project under Apache-2.0 and added canonical GitHub metadata.
- Added the sanitized O-RAN phase-0 integrity summary and integrated its
  protocol-only checks into the reproducible Fig. 9(c) deployment ledger.
