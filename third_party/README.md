# Third-party source boundary

This directory records the exact upstream inputs used during EpiTwin's
research evaluation. It does **not** contain third-party source code, nested
Git repositories, environment files, datasets, model weights, or build
products.

`registry.yaml` is the human-readable provenance record. `revisions.lock` is
the compact lock file checked by `scripts/check_release.py`. Every component
has `vendor: false` (rendered as `vendor=no` in the lock file), so an upstream
checkout must be obtained independently.

## Reconstructing an optional baseline environment

For a component needed by an adapter:

1. Clone the URL recorded in `revisions.lock` into an external work directory.
2. Check out the recorded 40-character revision in detached-HEAD mode.
3. Review the upstream license and dependency instructions at that revision.
4. Apply the corresponding file under `patches/`, if one is listed in
   `registry.yaml`.
5. Point the EpiTwin adapter at that external checkout. Do not copy the
   checkout into this public source tree.

Repositories marked `NOASSERTION` had no LICENSE, LICENCE, COPYING, NOTICE, or
explicit README/package license declaration in the locally audited checkout.
`NOASSERTION` is not a license grant. Users must obtain suitable permission or
clarification before copying, redistributing, or relying on those sources.

## First-party compatibility patches

- `SEFA-pytorch-reshape.patch` is the preserved research-worktree note for a
  mechanical `Tensor.view()` to `Tensor.reshape()` compatibility change at the
  locked SEFA revision. It changes no objective, architecture, dataset,
  acquisition policy, or hyperparameter.
- `oran-sc-ric-epitwin-compat.patch` is a Git-format patch against the locked
  O-RAN checkout. It contains exactly two EpiTwin interoperability changes:
  configurable PLMN/SST/SD fields for RC Style-2 Action-6, and optional RIC
  Control ACK/FAILURE callbacks.

The patches contain only first-party changes. Applying a patch does not
relicense the upstream project; the upstream license terms still govern the
resulting worktree.
